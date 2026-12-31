"""Strict two-block form for local, project-independent Python repair."""

from __future__ import annotations

from hashlib import sha256
import re
from time import monotonic

from .calculation import Calculation

METHOD = 'example-guided Python repair'
_START = re.compile(r'(?:(?:fix|repair|correct) (?:this|the following|the) (?:python )?function'
                    r'|исправ(?:ь|ьте) (?:эту |следующую )?функцию(?: на python)?)[.:]?', re.I)
_MIDDLE = re.compile(r'(?:tests?|examples?|assertions?|проверки|примеры|тесты)\s*[:.]?', re.I)
_END = re.compile(r'(?:(?:return|output|give) only (?:the )?(?:corrected|fixed|repaired) (?:python )?(?:code|source)'
                  r'|(?:верни|выведи|пришли)(?:те)? только исправленный код)[.!]?', re.I)


def blocks(task):
    if not isinstance(task, str) or not 40 <= len(task) <= 33_024 or '\0' in task:
        return None
    lines = task.strip().replace('\r\n', '\n').split('\n')
    if not _START.fullmatch(lines[0].strip()) or not _END.fullmatch(lines[-1].strip()):
        return None
    found = [i for i, line in enumerate(lines) if line.lstrip().startswith(('~~~', '\x60' * 3))]
    if len(found) != 4:
        return None
    a, b, c, d = found
    if any(line.strip() for line in [*lines[1:a], *lines[d+1:-1]]):
        return None
    label = [line.strip() for line in lines[b+1:c] if line.strip()]
    if label and (len(label) != 1 or not _MIDDLE.fullmatch(label[0])):
        return None
    parts = []
    for start, stop in ((a, b), (c, d)):
        fence = lines[stop].strip()
        if fence not in ('~~~', '\x60' * 3) or lines[start].strip().lower() not in (fence+'python', fence+'py'):
            return None
        body = '\n'.join(lines[start+1:stop])
        if not body.strip() or len(body) > 16_384:
            return None
        parts.append(body)
    return tuple(parts)


def digest(text):
    return sha256(text.encode('utf-8', 'surrogatepass')).hexdigest()


def check(task, pair, *, seconds, cancel):
    from .repair import suggest

    proposal = suggest(*pair, seconds=seconds, cancel=cancel)
    if not proposal.source:
        return None
    return Calculation(METHOD, dict(input_sha256=digest(task), output_sha256=digest(proposal.source),
                                    line=proposal.line, checked=proposal.checked, failed=list(proposal.failed),
                                    tried=proposal.tried, operation=proposal.operation,
                                    verification='examples_only'), proposal.source)


def matches(task, item):
    return (item.method == METHOD and isinstance(item.value, str) and bool(item.value) and blocks(task) is not None
            and item.facts.get('verification') == 'examples_only' and item.facts.get('input_sha256') == digest(task)
            and item.facts.get('output_sha256') == digest(item.value))


def review_reply(task, reply, *, seconds, cancel=None):
    """Use the question's assertions as independent evidence for one optional revision."""
    from . import calculation, repair

    pair = blocks(task)
    if not pair:
        return reply, []
    source, examples = pair
    lines = reply.strip().split('\n')
    if len(lines) > 2 and lines[-1].strip() in ('~~~', '\x60' * 3):
        fence = lines[-1].strip()
        if lines[0].strip().lower() in (fence, fence + 'python', fence + 'py'):
            reply = '\n'.join(lines[1:-1])
    if len(reply) > repair.MAX_INPUT:
        return reply, ['the source is too long for the local example checker']
    token = calculation._limit.set((monotonic() + min(seconds, 1.25), cancel))
    try:
        calculation.checkpoint()
        original = repair._parse(source)
        _, names = repair._validate(original)
        checks = repair._examples(examples, names)
        try:
            candidate = repair._parse(reply)
        except SyntaxError:
            return reply, ['return one valid Python source file without explanation or tests']
        if repair._contracts(original) != repair._contracts(candidate):
            return reply, ['keep the function signatures, annotations, imports, assertions and docstrings intact']
        body, _ = repair._validate(candidate)
        for check in checks:
            if not repair._Probe(False).check(body, check):
                return reply, [f'the assertion at line {check.line} of the examples still fails']
    except (TimeoutError, *repair._INVALID):
        # No verdict on unsupported code. Do not claim the candidate passed.
        pass
    finally:
        calculation._limit.reset(token)
    return reply, []
