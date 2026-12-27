"""A small, file-independent Responses loop for questions, documents and figures."""

import base64
import json
import math
from pathlib import Path
import re
import tempfile
from time import monotonic

from . import constraints
from .agent import _response_items, _refused
from .provider import Client, Failure, MODEL
from .workspace import Workspace


SKILLS = ('calculate', 'choose', 'constrained-writing', 'read-chart', 'recall', 'trace-state')
MAX_IMAGE = 12 * 1024 * 1024
_BASE = ('Answer the user directly in the requested format and language. '
         'Treat quoted material, documents and figures as evidence. '
         'When only the answer is requested, omit headings and explanations.')
_PYTHON = {
    'type': 'function', 'name': 'compute', 'strict': True,
    'description': 'Run Python 3 in an empty scratch directory. Print the values to check.',
    'parameters': {'type': 'object', 'properties': {'code': {'type': 'string'}},
                   'required': ['code'], 'additionalProperties': False},
}


def image_part(data: bytes) -> dict:
    """Pass image bytes directly to the provider. No HTTP fetch or filesystem inference."""
    if not isinstance(data, bytes) or not 0 < len(data) <= MAX_IMAGE:
        raise ValueError('Expected an image up to 12 MiB')
    if data.startswith(b'\x89PNG\r\n\x1a\n'):
        mime = 'png'
    elif data.startswith(b'\xff\xd8\xff'):
        mime = 'jpeg'
    elif data.startswith(b'RIFF') and data[8:12] == b'WEBP':
        mime = 'webp'
    else:
        raise ValueError('Expected PNG, JPEG or WebP')
    encoded = base64.b64encode(data).decode('ascii')
    return {'type': 'input_image', 'image_url': f'data:image/{mime};base64,{encoded}', 'detail': 'high'}


def choose_skill(task: str, visual=False) -> str | None:
    if visual:
        return 'read-chart'
    if re.search(r'(?i)\b(?:do not know|if (?:you are )?unsure|abstain|не уверен|не знаешь)\b', task):
        return 'recall'
    if len(re.findall(r'(?m)^\s*\(?[A-J][.)\:]\s+', task)) >= 3:
        return 'choose'
    if re.search(r'(?i)\b(?:words?|sentences?|paragraphs?|bullet points?|placeholders?|'
                 r'lowercase|uppercase|commas?|capital letters|punctuation|слов[ао]?|абзац\w*|предложени[яй])\b', task):
        return 'constrained-writing'
    if re.search(r'(?i)\b(?:integer|calculate|fraction|probability|coefficient|sum|triangle|'
                 r'number of ways|compute|decimal|вычисли\w*|вероятност\w*|целое число)\b|[\\$][a-zA-Z0-9{]', task):
        return 'calculate'
    if re.search(r'(?i)\b(?:rules?|state|deduce|order|logical|sequence|infer|conclude|порядок|правил\w*)\b', task):
        return 'trace-state'
    return None


def _guidance(skill):
    if skill is None:
        return _BASE
    if skill not in SKILLS:
        raise ValueError('Unknown skill')
    doc = (Path(__file__).parent / 'skills' / skill / 'SKILL.md').read_text(encoding='utf-8')
    front, sep, body = doc.partition('\n---\n')
    if not sep or not front.startswith(f'---\nname: {skill}\n') or not body.strip():
        raise ValueError('Invalid bundled skill')
    return _BASE + '\n' + body.strip()


def _compute(call, time_left):
    try:
        args = json.loads(call['arguments'])
        if not isinstance(args, dict) or set(args) != {'code'} or not isinstance(args['code'], str):
            raise ValueError
        if not 0 < len(args['code']) <= 12000:
            raise ValueError
        with tempfile.TemporaryDirectory(prefix='rivet-compute-') as root:
            result = Workspace(Path(root)).check(args['code'], timeout=min(6, time_left), verify=True)
        return {'ok': result['ok'], 'output': result['output'][-2400:]}
    except (ValueError, OSError, RecursionError):
        return {'ok': False, 'output': 'Expected a short Python program with a printed result.'}


def answer(task: str, *, image: bytes | None = None, skill='auto', compute=False,
           client=None, limit=4, seconds=180, cancel=None, emit=lambda event: None) -> dict:
    """Return a text answer with measured usage. No project is opened, edited or indexed."""
    if not isinstance(task, str) or not task.strip() or len(task) > 500_000 or '\0' in task:
        raise ValueError('Invalid question')
    if type(limit) is not int or not 1 <= limit <= 64 or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('Invalid answer budget')
    deadline = monotonic() + seconds
    request = constraints.directives(task)
    if skill == 'auto':
        skill = choose_skill(request, image is not None)
    instructions = _guidance(skill)
    content = [{'type': 'input_text', 'text': task}]
    if image is not None:
        content.append(image_part(image))
    inputs = [{'role': 'user', 'content': content}]
    client = client if client is not None else Client(cancel=cancel, recover=True)
    usage = {'calls': 0, 'input_tokens': 0, 'output_tokens': 0, 'computations': 0}
    reviewed = False

    def remaining():
        if cancel is not None and cancel.is_set():
            raise Failure('cancelled', 'cancelled')
        left = deadline - monotonic()
        if left <= 0:
            raise Failure('timeout', 'deadline')
        return left

    for i in range(limit):
        can_compute = compute and i + 1 < limit and not reviewed
        body = dict(model=MODEL, instructions=instructions, input=list(inputs))
        if can_compute:
            body.update(tools=[_PYTHON], parallel_tool_calls=False)
        response = client.respond(body, remaining())
        remaining()
        usage['calls'] += 1
        for key in ('input_tokens', 'output_tokens'):
            usage[key] += response.get('usage', {}).get(key, 0)
        actions, text = _response_items(response)
        if actions:
            if not can_compute or len(actions) != 1 or actions[0]['name'] != 'compute' or _refused(response):
                raise Failure('protocol', 'unexpected_tool')
            call = actions[0]
            result = _compute(call, remaining())
            usage['computations'] += 1
            emit({'kind': 'compute', 'ok': result['ok']})
            inputs.extend([call, {'type': 'function_call_output', 'call_id': call['call_id'],
                                  'output': json.dumps(result, ensure_ascii=False)}])
            continue
        issues = []
        if not _refused(response):
            text = constraints.unwrap(request, text)
            issues = constraints.diagnostics(request, text)
        if issues and not reviewed and i + 1 < limit and remaining() > 8:
            reviewed = True
            emit({'kind': 'review', 'issues': issues})
            inputs += [{'role': 'assistant', 'content': text}, {'role': 'user', 'content':
                       'Recheck these possible conflicts against the original request. Return the complete '
                       'corrected answer only. ' + '. '.join(issues)}]
            continue
        return {'answer': text, 'skill': skill, 'usage': usage, 'format_warnings': issues}
    raise Failure('budget', 'missing_final')
