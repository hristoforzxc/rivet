import gzip
import hashlib
import io
import json
import os
import subprocess
import tarfile
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tools import swe_verified as swe


class Script:
    """Offline Responses client. The real Rivet loop must complete the tool round trip."""

    def __init__(self):
        self.requests = []

    def respond(self, body, timeout):
        self.requests.append(body)
        if len(self.requests) == 1:
            edits = [{'path': 'calc.py', 'old': 'a - b', 'new': 'a + b'},
                     {'path': 'extra.py', 'old': None, 'new': '# пример'}]
            item = dict(type='function_call', name='edit', call_id='one',
                        arguments=json.dumps(dict(edits=edits)))
        else:
            item = dict(type='message', content=[dict(type='output_text', text='PRIVATE_ANSWER')])
        return dict(output=[item], model='gpt-6.2-sol', reasoning={'effort': 'medium'},
                    usage={'input_tokens': 17, 'output_tokens': 3, 'other': 'UNSAFE_METADATA'})


class VerifiedTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1])
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.repo = self.home / 'repo with spaces'
        self.repo.mkdir()
        self.git('init', '-q', '--template=')
        (self.repo / 'calc.py').write_bytes(b'def add(a, b):\n    return a - b\n')
        (self.repo / '.gitignore').write_bytes(b'extra.py\n')
        (self.repo / 'setup.py').write_bytes(b'raise AssertionError("do not import me")\n')
        self.git('add', '.')
        self.git('update-index', '--chmod=+x', 'calc.py')
        self.git('commit', '-qm', 'base')
        statement = 'Fix addition.\n'
        self.case = swe.Case('example__math-1', 'example/math', 7,
                             self.git('rev-parse', 'HEAD').strip().decode(),
                             self.git('rev-parse', 'HEAD^{tree}').strip().decode(),
                             hashlib.sha256(statement.encode()).hexdigest())
        self.row = dict(instance_id=self.case.instance_id, repo=self.case.repo,
                        base_commit=self.case.base_commit, problem_statement=statement)
        self.issue = self.home / 'public.json'
        self.issue.write_text(json.dumps(self.row), encoding='utf-8')
        self.out = self.home / 'result'
        self.enterContext(patch.dict(swe.CASES, {self.case.instance_id: self.case}))
        self.enterContext(patch.object(swe, '_download', side_effect=AssertionError('network disabled')))
        # Keep Client, the actual serializer and the response validator in the default path.
        self.enterContext(patch.object(swe.provider, 'os', SimpleNamespace(environ={
            'HOLLOW_API_KEY': 'synthetic-fixture', 'HOLLOW_BASE_URL': 'https://hollow.invalid/v1',
        })))
        self.enterContext(patch.object(swe.provider, 'Path', side_effect=AssertionError('config disabled')))
        self.enterContext(patch('http.client.HTTPSConnection', side_effect=AssertionError('network disabled')))
        self.enterContext(patch.object(swe.provider.Client, '_post', side_effect=AssertionError('unexpected POST')))
        self.client = Script()

    def git(self, *args, data=b'', **extra):
        env = {k: os.environ[k] for k in ('PATH', 'SystemRoot') if k in os.environ}
        env.update(GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL=os.devnull, GIT_ATTR_NOSYSTEM='1',
                   HOME=str(self.home), GIT_ALLOW_PROTOCOL='', **extra)
        return subprocess.run(['git', '-c', 'core.autocrlf=false', '-c', 'user.name=Fixture',
                               '-c', 'user.email=test@example.invalid', *args],
                              cwd=self.repo, env=env, input=data, capture_output=True, check=True).stdout

    def cli(self, *args, code=0, **kwargs):
        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(buf):
            result = swe.main([str(a) for a in (*args, '--instance', self.case.instance_id)], **kwargs)
        self.assertEqual(result, code, buf.getvalue())
        return buf.getvalue()

    def predict(self, **kwargs):
        kwargs.setdefault('client_factory', lambda: self.client)
        return self.cli('predict', '--out', self.out, '--source', self.repo, '--issue', self.issue, **kwargs)

    def metrics(self):
        return json.loads((self.out / 'metrics.json').read_bytes())

    def test_real_loop_uses_only_base_and_patch_applies_including_ignored_new_file(self):
        (self.repo / 'calc.py').write_bytes(b'LATER_COMMIT\n')
        self.git('commit', '-qam', 'future')
        (self.repo / 'calc.py').write_bytes(b'DIRTY\n')
        (self.repo / 'private.txt').write_bytes(b'UNTRACKED\n')
        original = self.git('status', '--porcelain')
        with patch('rivet.workspace.Workspace.check', side_effect=AssertionError('execution forbidden')):
            stdout = self.predict()
        first, second = self.client.requests
        self.assertEqual({t['name'] for t in first['tools']}, {'read', 'files', 'search', 'edit'})
        self.assertIn(self.row['problem_statement'], first['input'][-1]['content'])
        self.assertIn('a - b', str(first['input']))
        for marker in ('LATER_COMMIT', 'DIRTY', 'UNTRACKED'):
            self.assertNotIn(marker, str(self.client.requests))
        self.assertEqual(second['input'][-1]['type'], 'function_call_output')
        self.assertTrue(json.loads(second['input'][-1]['output'])['ok'])
        self.assertEqual(self.git('status', '--porcelain'), original)
        self.assertEqual((self.repo / 'calc.py').read_bytes(), b'DIRTY\n')
        self.assertFalse((self.repo / 'extra.py').exists())
        data = (self.out / 'predictions.jsonl').read_bytes()
        self.assertEqual(data.count(b'\n'), 1)
        pred = json.loads(data)
        self.assertEqual(set(pred), {'instance_id', 'model_name_or_path', 'model_patch'})
        self.assertEqual(pred['instance_id'], self.case.instance_id)
        self.assertEqual(pred['model_name_or_path'], 'rivet')
        diff = pred['model_patch'].encode()
        self.assertIn(b'diff --git a/extra.py b/extra.py', diff)
        self.assertNotIn(b'old mode', diff)
        index = dict(GIT_INDEX_FILE=str(self.home / 'independent-index'))
        self.git('read-tree', self.case.base_commit, **index)
        self.git('apply', '--cached', '-', data=diff, **index)
        self.assertEqual(self.git('show', ':calc.py', **index), b'def add(a, b):\n    return a + b\n')
        self.assertEqual(self.git('show', ':extra.py', **index), '# пример'.encode())
        m = self.metrics()
        self.assertEqual((m['calls'], m['input'], m['output']), (2, 34, 6))
        self.assertEqual(m['events'][0]['effort'], 'medium')
        self.assertEqual(m['events'][1]['model'], 'gpt-6.2-sol')
        self.assertEqual(m['base_commit'], self.case.base_commit)
        self.assertEqual(m['predictions_sha256'], hashlib.sha256(data).hexdigest())
        self.assertGreaterEqual(m['elapsed'], 0)
        self.assertEqual(m['status'], 'unscored')
        self.assertNotIn('PRIVATE_ANSWER', stdout + str(m))
        self.assertNotIn('UNSAFE_METADATA', stdout + str(m))

    def page(self):
        raw = dict(self.row, patch='SECRET_PATCH', test_patch='SECRET_TEST', hints_text='SECRET_HINT',
                   FAIL_TO_PASS=['SECRET_FAIL'], PASS_TO_PASS=['SECRET_PASS'], eval_script='SECRET_EVAL')
        return dict(features=[dict(name=k, type={'dtype': 'string'}) for k in self.row],
                    rows=[dict(row_idx=self.case.offset, truncated_cells=[], row=raw)], partial=False)

    def test_cache_is_public_and_reusable_offline_with_injected_solver(self):
        cache = self.home / 'cache'
        with patch.object(swe, '_download', return_value=(json.dumps(self.page()).encode(), 'a' * 40)):
            stdout = self.cli('prepare', '--source', self.repo, '--out', cache)
        self.assertEqual(json.loads((cache / 'issue.json').read_bytes()), self.row)
        self.assertNotIn('SECRET_', stdout)
        seen = []

        def solve(ws, task, *, client, execute, seconds, limit):
            self.assertFalse(execute)
            self.assertEqual((seconds, limit), (90, 3))
            self.assertFalse((ws.root / '.git').exists())
            self.assertEqual(set(ws.files()), {'calc.py', '.gitignore', 'setup.py'})
            self.assertNotIn('SECRET_', task)
            with self.assertRaises(ValueError):
                ws.read('../issue.json')
            seen.append(ws.root)
            (ws.root / 'unrelated.txt').write_bytes(b'NOT_PART_OF_EDIT')
            ws.write('calc.py', 'updated\n')
            return dict(calls=2, input=30, output=7, answer='PRIVATE_ANSWER')

        self.cli('predict', '--source', cache / 'base.tar.gz', '--issue', cache / 'issue.json',
                 '--out', self.out, '--limit', 3, '--seconds', 90, solve=solve, client_factory=Script)
        self.assertFalse(seen[0].exists())
        m = self.metrics()
        self.assertEqual((m['calls'], m['input'], m['output']), (2, 30, 7))
        self.assertEqual(m['usage_source'], 'solver')
        self.assertNotIn(b'NOT_PART_OF_EDIT', (self.out / 'predictions.jsonl').read_bytes())

    def default_prediction(self, *, effort=None, model='gpt-6.2-sol', limit=10, truncated=False, code=0):
        def respond(payload, deadline, attempt):
            attempt['http'] = 200
            reply = self.client.respond(json.loads(payload.decode('utf-8')), timeout=1)
            reply['model'] = model
            if effort is None:
                reply.pop('reasoning')
            else:
                reply['reasoning']['effort'] = effort
            if truncated:
                reply.update(status='incomplete', incomplete_details={'reason': 'max_output_tokens'})
                reply['usage']['output_tokens'] = swe.provider.OUTPUT_TOKENS
            packet = dict(type='response.incomplete' if truncated else 'response.completed', response=reply)
            return b'data: ' + json.dumps(packet).encode() + b'\n\ndata: [DONE]\n\n'

        with patch.object(swe.provider.Client, '_post', side_effect=respond):
            stdout = self.cli('predict', '--source', self.repo, '--issue', self.issue, '--out', self.out,
                              '--limit', limit, code=code)
        self.assertNotIn('synthetic-fixture', stdout + str(self.metrics()) + str(self.client.requests))

    def test_default_hollow_sol_omits_effort_and_accepts_tool_continuation(self):
        self.default_prediction()
        self.assertEqual(len(self.client.requests), 2)
        for body in self.client.requests:
            self.assertEqual(body['model'], 'gpt-6.2-sol')
            self.assertNotIn('effort', body.get('reasoning', {}))
            self.assertTrue({'reasoning_effort', 'reasoningEffort', 'reasoning.effort', 'effort'}.isdisjoint(body))
            self.assertEqual(body['max_output_tokens'], swe.provider.OUTPUT_TOKENS)
            self.assertIs(body['store'], False)
            self.assertIs(body['stream'], True)
        followup = self.client.requests[1]['input'][-1]
        self.assertEqual((followup['type'], followup['call_id']), ('function_call_output', 'one'))
        self.assertTrue(json.loads(followup['output'])['ok'])
        m = self.metrics()
        self.assertIs(m['profile_observed'], True)
        self.assertEqual((m['calls'], m['input'], m['output']), (2, 34, 6))
        self.assertEqual(m['target_model'], 'gpt-6.2-sol')
        self.assertIsNone(m['requested_effort'])
        self.assertEqual([e['sent_effort'] for e in m['events']], [None, None])
        self.assertEqual([e['effort'] for e in m['events']], [None, None])
        pred = json.loads((self.out / 'predictions.jsonl').read_bytes())
        self.assertEqual(pred['model_name_or_path'], 'rivet-gpt-6.2-sol-default')
        self.assertIn('diff --git a/calc.py b/calc.py', pred['model_patch'])

    def test_provider_selected_effort_is_measured_without_requesting_it(self):
        self.default_prediction(effort='high')
        m = self.metrics()
        self.assertTrue(m['profile_observed'])
        self.assertEqual([e['effort'] for e in m['events']], ['high', 'high'])
        self.assertEqual([e['sent_effort'] for e in m['events']], [None, None])

    def test_mismatched_model_is_not_accepted_as_target_prediction(self):
        self.default_prediction(model='unexpected-model', code=1)
        m = self.metrics()
        self.assertFalse(m['profile_observed'])
        self.assertEqual(m['error'], 'protocol')
        self.assertEqual((m['calls'], m['output'], m['events'][0]['model']), (1, 3, 'other'))
        self.assertFalse((self.out / 'predictions.jsonl').exists())

    def test_call_budget_without_effort_stops_before_followup(self):
        self.default_prediction(limit=1, code=1)
        m = self.metrics()
        self.assertEqual((m['error'], m['limit'], m['calls'], m['output']), ('budget', 1, 1, 3))
        self.assertEqual(len(self.client.requests), 1)
        self.assertEqual(self.client.requests[0]['tool_choice'], 'none')
        self.assertFalse((self.out / 'predictions.jsonl').exists())

    def test_output_budget_without_effort_remains_billable_but_not_a_prediction(self):
        self.default_prediction(truncated=True, code=1)
        m = self.metrics()
        self.assertEqual((m['error'], m['calls'], m['output']), ('budget', 1, swe.provider.OUTPUT_TOKENS))
        self.assertFalse(m['events'][0]['completed'])
        self.assertFalse(m['profile_observed'])
        self.assertFalse((self.out / 'predictions.jsonl').exists())

    def test_injected_client_cannot_receive_effort_or_a_substituted_request_model(self):
        client = swe._Measured(self.client, [], strict=False)
        body = {'reasoning': {'effort': 'max', 'summary': 'auto'}, 'reasoning_effort': 'low',
                'reasoningEffort': 'high', 'reasoning.effort': 'minimal', 'effort': 'medium'}
        client.respond(body, 1)
        self.assertEqual(self.client.requests, [{'model': 'gpt-6.2-sol', 'reasoning': {'summary': 'auto'}}])
        self.assertEqual(body['reasoning']['effort'], 'max')
        with self.assertRaisesRegex(swe.Invalid, 'unexpected request model'):
            client.respond({'model': 'unexpected-model'}, 1)
        self.assertEqual(len(self.client.requests), 1)

    def test_local_issue_cannot_supply_extras_or_replace_statement(self):
        for issue in (dict(self.row, test_patch='SECRET_TEST'), dict(self.row, problem_statement='changed')):
            self.issue.write_bytes(json.dumps(issue).encode())
            self.assertNotIn('SECRET_', self.predict(code=1))
            self.assertFalse(self.out.exists())
            self.assertFalse(self.client.requests)

    def test_malformed_remote_rows_fail_closed_before_model(self):
        for mutation in ('partial', 'truncated', 'duplicate', 'missing', 'id', 'offset', 'hash', 'commit'):
            page = self.page()
            entry = page['rows'][0]
            if mutation == 'partial':
                page['partial'] = True
            elif mutation == 'truncated':
                entry['truncated_cells'] = ['problem_statement']
            elif mutation == 'duplicate':
                page['rows'].append(entry)
            elif mutation == 'missing':
                page['features'].pop()
            elif mutation == 'id':
                entry['row']['instance_id'] = 'example__math-2'
            elif mutation == 'offset':
                entry['row_idx'] += 1
            elif mutation == 'hash':
                entry['row']['problem_statement'] += 'modified'
            else:
                entry['row']['base_commit'] = '0' * 40
            with self.subTest(mutation=mutation), patch.object(
                    swe, '_download', return_value=(json.dumps(page).encode(), 'a' * 40)):
                output = self.cli('predict', '--source', self.repo, '--out', self.out, code=1)
                self.assertNotIn('SECRET_', output)
                self.assertFalse(self.out.exists())

    def test_archive_rejects_links_traversal_portability_traps_and_wrong_bytes(self):
        archive = self.home / 'bad.tar.gz'
        for name, kind, expected in [('../outside', tarfile.REGTYPE, 'unsafe archive path'),
                                     ('link', tarfile.SYMTYPE, 'unsupported archive entry'),
                                     ('x', tarfile.LNKTYPE, 'unsupported archive entry'),
                                     ('.git/config', tarfile.REGTYPE, 'unsafe archive path'),
                                     ('sub\\dir', tarfile.REGTYPE, 'unsafe archive path'),
                                     ('x:stream', tarfile.REGTYPE, 'unsafe archive path'),
                                     ('con.py', tarfile.REGTYPE, 'unsafe archive path'),
                                     ('calc.py', tarfile.REGTYPE, 'snapshot differs from base tree')]:
            data = io.BytesIO()
            with tarfile.open(fileobj=data, mode='w', pax_headers={'comment': self.case.base_commit}) as t:
                item = tarfile.TarInfo('math-' + self.case.base_commit + '/' + name)
                item.type = kind
                t.addfile(item)
            archive.write_bytes(gzip.compress(data.getvalue()))
            with self.subTest(name=name):
                result = self.cli('predict', '--source', archive, '--issue', self.issue, '--out', self.out, code=1)
                self.assertIn(expected, result)
                self.assertFalse(self.out.exists())

    def test_wrong_tree_for_commit_rejected_before_client(self):
        with patch.dict(swe.CASES, {self.case.instance_id: replace(self.case, tree='0' * 40)}):
            self.predict(code=1)
        self.assertFalse(self.out.exists())
        self.assertFalse(self.client.requests)

    def test_never_overwrites_or_spends_calls_on_existing_destination(self):
        self.out.mkdir()
        prior = self.out / 'predictions.jsonl'
        prior.write_bytes(b'keep')
        self.predict(code=1)
        self.assertFalse(self.client.requests)
        self.assertEqual(prior.read_bytes(), b'keep')

    def test_partial_usage_is_unknown_and_empty_patch_is_not_a_prediction(self):
        class Empty:
            def respond(self, body, timeout):
                return dict(output=[dict(type='message', content=[dict(type='output_text', text='done')])],
                            usage=dict(input_tokens=9))

        self.predict(code=1, client_factory=Empty)
        m = self.metrics()
        self.assertEqual(m['status'], 'empty_patch')
        self.assertEqual((m['calls'], m['input'], m['output']), (1, 9, None))
        self.assertFalse((self.out / 'predictions.jsonl').exists())

    def test_early_report_after_inspection_gets_one_chance_to_supply_the_patch(self):
        class Early(Script):
            def respond(self, body, timeout):
                self.requests.append(body)
                index = len(self.requests)
                if index == 1:
                    item = dict(type='function_call', name='read', call_id='read-1',
                                arguments=json.dumps(dict(path='calc.py', offset=0)))
                elif index == 3:
                    item = dict(type='function_call', name='edit', call_id='fix-1',
                                arguments=json.dumps(dict(edits=[dict(path='calc.py', old='a - b', new='a + b')])))
                else:
                    item = dict(type='message', content=[dict(type='output_text', text='Done')])
                return dict(output=[item], model='gpt-6.2-sol', usage={'input_tokens': 8, 'output_tokens': 4})

        client = Early()
        with patch('rivet.workspace.Workspace.check', side_effect=AssertionError('execution forbidden')):
            self.predict(client_factory=lambda: client)
        self.assertEqual(len(client.requests), 4)
        self.assertEqual([i['call_id'] for i in client.requests[2]['input'] if 'call_id' in i], ['read-1'] * 2)
        self.assertEqual(self.metrics()['input'], 32)
        self.assertIn(b'+    return a + b', (self.out / 'predictions.jsonl').read_bytes())

    def test_failure_does_not_publish_staged_edits_or_exception_text(self):
        class Broken(Script):
            def respond(self, body, timeout):
                if self.requests:
                    raise RuntimeError('PRIVATE_DETAIL')
                return super().respond(body, timeout)

        stdout = self.predict(code=1, client_factory=Broken)
        m = self.metrics()
        self.assertEqual((m['status'], m['calls'], m['input']), ('error', 2, None))
        self.assertEqual(m['events'][0]['input'], 17)
        self.assertNotIn('PRIVATE_DETAIL', stdout + str(m))
        self.assertFalse((self.out / 'predictions.jsonl').exists())


if __name__ == '__main__':
    unittest.main()
