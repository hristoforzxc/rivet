"""One-shot adapters for the eight-suite study. No real credentials in child processes."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys
import time

from rivet import __version__
from rivet.answer import answer, image_part
from rivet.provider import Client, Failure, MODEL
from . import native
from .gateway import Gateway


PRODUCTS = ('rivet', 'freehand', 'opencode', 'pi', 'deepseek')
_SHELLS = {'compute', 'bash', 'shell', 'pwsh'}
_FILES = {'files', 'read', 'search', 'edit', 'check', 'observe', 'examples', 'glob', 'grep',
          'write', 'patch', 'working_directory', 'todo_write', 'job_output', 'job_list', 'job_kill',
          'choose_rule', 'transform', 'revise_transform', 'generate', 'generate_all'}
_NODE = native._installation('RIVET_NODE_EXE', native._TOOLS / 'node/node.exe')
_PI = native._installation('RIVET_PI_ROOT', native._HOME / '.pi/agent/install/releases/1.9.1'
                           '/node_modules/@earendil-works/pi-coding-agent')
_DSH = native._installation('RIVET_DSH_ROOT', native._TOOLS / 'deepseek-harness/app/node_modules/@deepseek-ai/dsh')
_DSH_NODE = native._installation('RIVET_DSH_NODE', native._TOOLS / 'deepseek-harness/runtime'
                                '/node-v24.22.3-win-x64/node.exe')
_JS = {'pi': (_NODE, _PI, 'dist/bundle/cli.js', '1.9.1'),
       'deepseek': (_DSH_NODE, _DSH, 'lib/bin.js', '0.2.2-rc.5')}
_BOOT = ('import sys; sys.path.insert(0,sys.argv[1]); from bench.panel_clients import respond; '
         'respond(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), sys.argv[5])')
_PROJECT = ('import sys; sys.path.insert(0,sys.argv[1]); from bench.driver import main; '
            'main(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), save_draft=sys.argv[5])')


def identity():
    """Portable version and content hashes. No home folder paths in the public plan."""
    result = {'rivet': {'version': __version__}}
    for name, fields in native.identity().items():
        result[name] = {k: v for k, v in fields.items() if k != 'path'}
    for product, (node, root, script, version) in _JS.items():
        if json.loads((root / 'package.json').read_bytes())['version'] != version:
            raise ValueError('Unexpected ' + product + ' version')
        result[product] = {'version': version, 'runtime_sha256': native._sha(node),
                           'entry_sha256': native._sha(root / script)}
        base = root / 'dist/bundle' if product == 'pi' else root / 'lib'
        result[product]['bundle_sha256'] = native._source_sha(base)
    return result


class PanelGateway(Gateway):
    """Apply the task's tool policy and attach the identical image to each Responses request."""

    def __init__(self, *args, mode, image=None, **kwargs):
        super().__init__(*args, **kwargs)
        if mode not in ('closed', 'compute', 'project') or image is not None and mode != 'closed':
            raise ValueError('Unknown trial mode or image policy')
        self.mode = mode
        self.visual = image_part(image) if image is not None else None
        self.attached = 0

    def adapt(self, body):
        if self.mode == 'closed':
            for name in ('tools', 'tool_choice', 'parallel_tool_calls', 'allowed_tools'):
                body.pop(name, None)
        elif 'tools' in body:
            allowed = _SHELLS if self.mode == 'compute' else _SHELLS | _FILES
            tools = body['tools']
            if not isinstance(tools, list):
                raise Failure('protocol', 'invalid_tools')
            body['tools'] = [t for t in tools if isinstance(t, dict) and t.get('type') == 'function'
                             and t.get('name') in allowed]
        if not self.visual:
            return
        items = body.get('input')
        if isinstance(items, str):
            items = body['input'] = [{'role': 'user', 'content': items}]
        if not isinstance(items, list):
            raise Failure('protocol', 'missing_image_message')
        for item in items:
            if not isinstance(item, dict) or item.get('role') != 'user':
                continue
            content = item.get('content')
            if isinstance(content, str):
                content = item['content'] = [{'type': 'input_text', 'text': content}]
            if not isinstance(content, list):
                continue
            images = [part for part in content if isinstance(part, dict) and part.get('type') == 'input_image']
            if not images:
                content.append(self.visual)
            elif images != [self.visual]:
                raise Failure('protocol', 'image_mismatch')
            self.attached += 1
            return
        raise Failure('protocol', 'missing_image_message')

    def _dispatch(self, body):
        self.adapt(body)
        return super()._dispatch(body)


def respond(base, deadline, calls, mode):
    """Answer in a child process with no project, controller state, dataset or provider key."""
    prompt = sys.stdin.buffer.read().decode('utf-8')
    try:
        result = answer(prompt, client=Client(base=base), compute=mode in ('compute', 'local-first'),
                        local_first=mode == 'local-first', limit=calls,
                        skill='read-chart' if mode == 'chart' else 'auto', seconds=deadline - time.perf_counter())
        print(json.dumps({'text': result['answer'], 'skill': result['skill']}))
    except Failure as exc:
        print(json.dumps({'error': exc.kind}))


def configure(product, env, base, deadline, calls, mode, visual=False):
    native._check_gateway(base)
    if product not in PRODUCTS or mode not in ('project', 'closed', 'compute', 'local-first'):
        raise ValueError('Unknown participant or mode')
    if mode == 'local-first' and (product != 'rivet' or visual):
        raise ValueError('Invalid local routing adapter')
    # Provide the same local shell to all products, including headless pwsh clients.
    shell = shutil.which('pwsh')
    if shell:
        env['PATH'] += os.pathsep + str(Path(shell).resolve().parent)
    home = Path(env['HOME'])
    if product == 'rivet':
        boot = _PROJECT if mode == 'project' else _BOOT
        option = str(home.parent.parent / 'rivet.draft') if mode == 'project' else 'chart' if visual else mode
        return [sys.executable, '-I', '-S', '-B', '-X', 'utf8', '-c', boot,
                str(Path(__file__).resolve().parents[1]), base, str(deadline), str(calls), option]
    if product in ('opencode', 'freehand'):
        return native._configure(product, home, base)
    node, root, script, _ = _JS[product]
    cmd = [str(node), str(root / script)]
    if product == 'pi':
        folder = home / 'pi'
        folder.mkdir()
        env.update(PI_CODING_AGENT_DIR=str(folder), PI_OFFLINE='1')
        shell_config = {'shellPath': str(native._GIT / 'usr/bin/sh.exe')}
        (folder / 'settings.json').write_text(json.dumps(shell_config), encoding='utf-8')
        model = {'id': MODEL, 'name': MODEL, 'reasoning': True, 'input': ['text', 'image'],
                 'contextWindow': 128000, 'maxTokens': 8192}
        route = {'api': 'openai-responses', 'baseUrl': base, 'apiKey': 'local-loopback', 'models': [model]}
        (folder / 'models.json').write_text(json.dumps({'providers': {'local': route}}), encoding='utf-8')
        return [*cmd, '--provider', 'local', '--model', MODEL, '--mode', 'json', '--no-session',
                '--no-extensions', '--no-mcp', '--no-skills', '--no-context-files', '--no-approve',
                *(['--no-tools'] if mode == 'closed' else [])]
    folder = home / 'dsh'
    folder.mkdir()
    env.update(DSH_HOME=str(folder), RIVET_LOOPBACK='local-loopback')
    patches = [dict(id='session-title-llm', disabled=True),
               dict(id='agent-default-model', config={'provider': 'local', 'model': MODEL}),
               dict(id='llm-pi-ai', config={'providers': {'local': {
                   'apiKeyEnv': 'RIVET_LOOPBACK', 'api': 'openai-responses', 'baseURL': base,
                   'models': [{'id': MODEL, 'name': MODEL, 'contextWindow': 128000}],
                   'retryPolicy': {'mode': 'normal', 'maxRetries': 0}}}})]
    (folder / 'cordis.patch.yml').write_text(json.dumps(patches), encoding='utf-8')
    return [*cmd, '--profile', 'headless', '--permission-mode', 'workspace-write', '--approval-policy', 'never', '-']


def _events(output):
    for line in output.splitlines():
        try:
            event = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if isinstance(event, dict):
            yield event


def outcome(product, code, timeout, output, mode):
    if product == 'rivet' and mode == 'project':
        return native._outcome(product, code, timeout, output), ''
    client = dict(code=code, timeout=timeout, final=False, detail='')
    if timeout or code:
        client['detail'] = 'deadline' if timeout else f'exit_{code}'
        return client, ''
    text = ''
    if product in ('opencode', 'freehand'):
        client = native._outcome(product, code, timeout, output)
        fragments = []
        for event in _events(output):
            kind = event.get('type')
            if product == 'freehand' and kind == 'result':
                text = event.get('summary')
            if product == 'opencode':
                part = event.get('part')
                if kind == 'step_start':
                    fragments.clear()
                elif kind == 'text' and isinstance(part, dict) and isinstance(part.get('text'), str):
                    fragments.append((part.get('messageID'), part['text']))
                elif kind == 'step_finish' and isinstance(part, dict):
                    text = ''.join(value for key, value in fragments if key == part.get('messageID'))
        if not client['final']:
            return client, ''
    elif product == 'rivet':
        rows = list(_events(output))
        if len(rows) == 1:
            text = rows[0].get('text')
            if rows[0].get('error') in native._DRIVER_FAILURES:
                client['detail'] = rows[0]['error']
    elif product == 'pi':
        for event in _events(output):
            if event.get('type') == 'agent_end':
                messages = event.get('messages')
                last = messages[-1] if isinstance(messages, list) and messages else None
                if (isinstance(last, dict) and last.get('role') == 'assistant' and last.get('model') == MODEL
                        and last.get('stopReason') == 'stop' and isinstance(last.get('content'), list)):
                    text = ''.join(p['text'] for p in last['content'] if isinstance(p, dict)
                                   and p.get('type') == 'text' and isinstance(p.get('text'), str))
                else:
                    text = ''
            elif event.get('type') in ('agent_start', 'error'):
                text = ''
    elif product == 'deepseek':
        try:
            text = output.decode('utf-8').removesuffix('\n').removesuffix('\r')
        except UnicodeError:
            client['detail'] = 'invalid_output'
    else:
        raise ValueError('Unknown participant')
    if not isinstance(text, str) or not text.strip() or len(text) > 250000:
        client.update(final=False, detail=client['detail'] or 'missing_final')
        return client, ''
    client['final'] = True
    return client, text if mode != 'project' else ''


def measured(product, work, env, base, prompt, calls, seconds, mode, visual=False):
    start = time.perf_counter()
    deadline = start + seconds
    stopped = []
    try:
        cmd = configure(product, env, base, deadline, calls, mode, visual)
        code, timeout, output = native._invoke(cmd, work, env, prompt, deadline, stopped.append)
    except OSError as exc:
        return native._os_error(exc), '', min(time.perf_counter() - start, seconds)
    elapsed = seconds if timeout else max(0., stopped[0] - start)
    client, text = outcome(product, code, timeout, output, mode)
    return client, text, elapsed
