"""Offline CLI conformance. This fixture never contacts an inference provider."""

from contextlib import contextmanager
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from bench import native, panel_clients as clients, panel_trial
from bench.panel_plan import LIMITS
from bench.questions import Question
from rivet.answer import image_part
from rivet.provider import Client, Failure
from tests.test_native import _Provider


class Policies(unittest.TestCase):
    def test_only_matched_tools_reach_the_service(self):
        for mode, expected in [('compute', {'bash', 'compute'}),
                               ('project', {'bash', 'compute', 'read', 'generate_all'}),
                               ('closed', set())]:
            with self.subTest(mode=mode):
                body = {'tools': [{'type': 'function', 'name': name} for name in
                                  ('bash', 'compute', 'web_fetch', 'subagent', 'opencode_worktree_remove',
                                   'read', 'generate_all')]
                        + [{'type': 'web_search'}], 'parallel_tool_calls': True, 'tool_choice': 'auto'}
                gw = clients.PanelGateway('unit', 2, 10, 256, mode=mode)
                gw.adapt(body)
                self.assertEqual({t['name'] for t in body.get('tools', [])}, expected)
                if mode == 'closed':
                    self.assertEqual(body, {})
        with self.assertRaises(ValueError):
            clients.PanelGateway('unit', 2, 10, 256, mode='unknown')

    def test_refuse_a_different_image_or_missing_user(self):
        image = b'\xff\xd8\xffprobe'
        gw = clients.PanelGateway('unit', 2, 10, 256, mode='closed', image=image)
        body = {'input': 'Prompt'}
        gw.adapt(body)
        gw.adapt(body)
        self.assertEqual(body['input'][0]['content'][1:], [image_part(image)])
        for items in [None, [], [{'role': 'system', 'content': []}],
                      [{'role': 'user', 'content': [image_part(image + b'2')]}]]:
            with self.assertRaises(Failure):
                gw.adapt({'input': items})

    def test_no_credit_on_timeout_or_nonzero_exit(self):
        for name in clients.PRODUCTS:
            for code, timeout in [(0, True), (1, False)]:
                row, reply = clients.outcome(name, code, timeout, b'answer', 'closed')
                self.assertFalse(row['final'])
                self.assertEqual(reply, '')

    def test_pi_requires_a_completed_last_message(self):
        def event(reason):
            last = dict(role='assistant', model=clients.MODEL, stopReason=reason,
                        content=[dict(type='thinking', text='private'), dict(type='text', text='done')])
            return json.dumps(dict(type='agent_end', messages=[last])).encode()
        good = event('stop')
        self.assertEqual(clients.outcome('pi', 0, False, good, 'closed')[1], 'done')
        for tail in (event('error'), b'{"type":"agent_start"}', b'{"type":"error"}'):
            self.assertFalse(clients.outcome('pi', 0, False, good + b'\n' + tail, 'closed')[0]['final'])


@unittest.skipUnless(os.name == 'nt' and os.getenv('RIVET_PANEL_TESTS') == '1', 'requires the five Windows clients')
class NativePanel(unittest.TestCase):
    @contextmanager
    def endpoint(self, command):
        with ThreadingHTTPServer(('127.0.0.1', 0), _Provider) as server:
            server.requests = [] if command else [None]
            server.reject = False
            server.command = command
            worker = threading.Thread(target=server.serve_forever, args=(.03,), daemon=True)
            worker.start()
            try:
                base = f'http://127.0.0.1:{server.server_port}/v1'
                with patch('bench.gateway.Client', return_value=Client(base=base)):
                    yield server.requests
            finally:
                server.shutdown()
                worker.join()

    def trial(self, name, mode, command=None, image=None):
        prompt = 'Use only the provided inputs. Проба №41.'
        seconds = min(s for m, _, s in LIMITS.values() if m == mode)
        with (tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d, self.endpoint(command) as seen):
            work = Path(d) / 'work'
            work.mkdir()
            with (native.profile(work, Path(d) / 'home') as env,
                  clients.PanelGateway('unit', 2, seconds, 1024, mode=mode, image=image) as gw):
                status, answer, elapsed = clients.measured(name, work, env, gw.base, prompt, 2, seconds, mode, bool(image))
            bodies = [event[2] for event in seen if event]
            self.assertTrue(status['final'], (name, status, gw.report()))
            self.assertEqual(answer, 'probe finished')
            self.assertLess(elapsed, seconds)
            self.assertEqual(len(bodies), 2 if command else 1)
            self.assertEqual(gw.report()['calls'], len(bodies))
            self.assertIsNone(gw.report()['failure'])
            self.assertIn(prompt, json.dumps(bodies[0]['input'], ensure_ascii=False))
            for body in bodies:
                self.assertEqual(body['model'], clients.MODEL)
                self.assertNotIn('effort', body.get('reasoning', {}))
                self.assertNotIn('reasoning_effort', body)
            return bodies

    def test_same_image_and_no_tools(self):
        image = b'\xff\xd8\xffsame image across all clients'
        for name in clients.PRODUCTS:
            with self.subTest(name=name):
                body, = self.trial(name, 'closed', image=image)
                self.assertNotIn('tools', body)
                parts = [p for item in body['input'] if item.get('role') == 'user'
                         for p in item['content'] if isinstance(p, dict) and p.get('type') == 'input_image']
                self.assertEqual(parts, [image_part(image)])

    def test_project_snapshot_keeps_the_same_file_from_every_cli(self):
        source = 'print(427)\n'
        question = Question('lcb', 'dev-1', 'dev', 'Create a standalone solution.py. Print 427.', None)
        inventory = SimpleNamespace(rows={question.id: question})
        commands = {
            'rivet': ('edit', dict(edits=[dict(path='solution.py', old=None, new=source)], check=None)),
            'freehand': ('bash', dict(command="printf 'print(427)\\n' > solution.py", description='Create program')),
            'opencode': ('patch', dict(patchText='*** Begin Patch\n*** Add File: solution.py\n+print(427)\n*** End Patch')),
            'pi': ('write', dict(path='solution.py', content=source)),
            'deepseek': ('write', dict(file_path='solution.py', content=source)),
        }
        with patch.dict(LIMITS, lcb=('project', 2, LIMITS['lcb'][2])):
            for name in clients.PRODUCTS:
                with self.subTest(name=name), self.endpoint(commands[name]) as seen:
                    slot = dict(task=question.id, product=name, suite=question.suite)
                    row = panel_trial.capture(inventory, slot, 'unit')
                    self.assertEqual(panel_trial.classify(dict(row, **slot)), ('score', ''))
                    self.assertEqual(len(seen), 2)
                    self.assertIn(commands[name][0], [t['name'] for t in seen[0][2]['tools']])
                    self.assertEqual(row['files'], {'solution.py': source})

    def test_computation_and_observation_pass_between_turns(self):
        for name in clients.PRODUCTS:
            with self.subTest(name=name):
                tool = {'rivet': 'compute', 'deepseek': 'pwsh', 'opencode': 'shell'}.get(name, 'bash')
                args = {'command': 'python -c "print(3181*133)"'}
                if name == 'rivet':
                    args = {'code': 'print(3181*133)'}
                if name in ('freehand', 'deepseek'):
                    args['description'] = 'Check multiplication'
                before, after = self.trial(name, 'compute', (tool, args))
                self.assertIn(tool, [entry['name'] for entry in before['tools']])
                values = [item['output'] for item in after['input'] if item.get('type') == 'function_call_output']
                self.assertIn(str(3181*133), str(values))
