"""Synthetic submissions and isolated local drivers only. Never contact Hollow or real peers."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
from itertools import combinations
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from bench import arc, gateway, native, study
from rivet import provider
from tools import arc_compare as compare, holdout, paired


_PEERS = dict(freehand=dict(version='0.1.5', sha256='b' * 64, source_sha256='c' * 64),
              opencode=dict(version='2.4.5', sha256='a' * 64))
_FIXTURE = 'offline-arc-fixture-only'


def _view(answer, status='score'):
    event = dict(model=provider.MODEL, sent_effort=None, requested_effort='high', effort='medium',
                 max_output_tokens=provider.OUTPUT_TOKENS, attempts=[dict(http=200)], completed=True,
                 usage=dict(input_tokens=7, output_tokens=2), failure=None, reason='')
    api = dict(calls=1, input=7, output=2, events=[event], failure=None, reason='')
    client = dict(final=True, code=0, timeout=False, detail='')
    if status in ('http_429', 'http_403'):
        failure = 'rate' if status == 'http_429' else 'auth'
        api.update(input=0, output=0, failure=failure, reason=status)
        event.update(usage={}, failure=failure, reason=status, attempts=[dict(http=int(status[-3:]))],
                     completed=False, effort=None, model=None)
    elif status == 'budget':
        client.update(final=False, timeout=True, detail='deadline')
    elif status == 'client':
        client.update(final=False, code=1, detail='client_error')
    return dict(files={'answer.json': json.dumps(answer), 'puzzle.json': '{}'}, elapsed=1.5, api=api, client=client)


class ArcComparisonTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.out = self.folder / 'прогон'
        self.identity = self.enterContext(patch.object(native, 'identity', return_value=_PEERS))
        self.enterContext(patch.object(study, 'load_key', side_effect=AssertionError('No profile access')))
        self.enterContext(patch.object(provider, 'load_key', side_effect=AssertionError('No profile access')))
        self.enterContext(patch.object(provider.Client, 'exchange', side_effect=AssertionError('Offline tests only')))
        self.enterContext(patch.dict(os.environ, HOLLOW_BASE_URL=provider.DEFAULT_BASE_URL))
        self.loader = Mock(return_value=_FIXTURE)
        self.tasks, self.targets = compare._cases()
        self.ids = list(self.tasks)
        self.calls = []

    def _fake(self, reply=None):
        def capture(root, plan, slot, number, public, token):
            # Inspect the outgoing boundary before generating any fixture answer.
            self.assertEqual(set(public), {'prompt', 'files'})
            self.assertEqual(set(public['files']), {'puzzle.json'})
            self.assertEqual(public['prompt'], arc._PROMPT)
            puzzle = json.loads(public['files']['puzzle.json'])
            self.assertTrue(all(set(pair) == {'input'} for pair in puzzle['test']))
            self.assertEqual(token, _FIXTURE)
            self.calls.append((slot['key'], number))
            answer = deepcopy(self.targets[slot['task']])
            view = reply(slot, number, answer) if reply else _view(answer)
            with patch.object(study, 'trial', return_value=view):
                return study._capture(root, plan['id'], slot, number, public['prompt'], public['files'], token)
        return patch.object(holdout, '_capture', side_effect=capture)

    def test_plan_preserves_manifest_and_balances_order_without_shipping_the_judge(self):
        plan = compare.freeze(self.out)
        self.assertEqual(list(plan['tasks']), self.ids)
        self.assertEqual(plan['manifest'], arc._MANIFEST_SHA256)
        self.assertEqual((len(plan['slots']), len(plan['inputs']), sum(plan['inputs'].values())), (24, 8, 11))
        self.assertEqual((plan['model'], plan['calls'], plan['seconds'], plan['output']), ('gpt-6.2-sol', 10, 240, 8192))
        self.assertIsNone(plan['sent_effort'])
        self.assertIsNone(plan['observed_effort_required'])
        self.assertEqual(plan['predictions_per_input'], 1)
        self.assertEqual(plan['peers'], _PEERS)
        orders = [[s['product'] for s in plan['slots'] if s['task'] == name] for name in self.ids]
        for left, right in combinations(plan['products'], 2):
            self.assertEqual(sum(group.index(left) < group.index(right) for group in orders), 4)
        client = self.out / 'frozen/clients/rivet'
        self.assertEqual({p.relative_to(client).as_posix() for p in client.rglob('*') if p.is_file()}, set(holdout._CLIENT))
        self.assertFalse((client / 'bench/data').exists())
        self.assertFalse((client / 'bench/arc.py').exists())
        self.assertNotIn('puzzle.json', (self.out / 'plan.json').read_text(encoding='utf-8'))
        with self.assertRaises(FileExistsError):
            compare.freeze(self.out)
        with patch.object(provider, 'EFFORT', 'high'), self.assertRaises(ValueError):
            compare.run(self.out, key_loader=self.loader)
        self.loader.assert_not_called()

    def test_resume_strict_task_micro_and_macro_rates_including_all_costs(self):
        plan = compare.freeze(self.out)
        partial = next(t for t in self.ids if len(self.targets[t]) == 2)

        def reply(s, attempt, grids):
            if s['task'] == self.ids[0] and s['product'] == 'rivet' and attempt == 1:
                return _view([], 'http_429')
            if s['product'] == 'freehand':
                return _view([])
            if s['product'] == 'opencode' and s['task'] == self.ids[0]:
                return _view(grids, 'budget')
            if s['product'] == 'rivet' and s['task'] == partial:
                grids[1][0][0] = (grids[1][0][0] + 1) % 10
            return _view(grids)

        with self._fake(reply):
            first = compare.run(self.out, 3, key_loader=self.loader)
            self.assertEqual((first['matched'], first['valid'], first['infra']), (0, 2, 1))
            self.assertIsNone(first['products']['rivet']['input_rate'])
            self.assertEqual(compare.audit(self.out), first)
            almost = compare.run(self.out, 21, key_loader=self.loader)
            self.assertFalse((self.out / 'audit.json').exists())
            self.assertEqual((almost['matched'], almost['matched_inputs'], almost['valid']), (7, 10, 23))
            result = compare.run(self.out, 1, key_loader=self.loader)
            self.loader.reset_mock()
            self.assertEqual(compare.run(self.out, 1, key_loader=self.loader), result)
        self.assertEqual(self.calls, [(s['key'], 1) for s in plan['slots']] + [(plan['slots'][0]['key'], 2)])
        self.assertTrue(result['complete'])
        self.assertEqual(result['outcomes'][partial]['rivet'], dict(status='fail', hits=[True, False]))
        self.assertEqual(result['outcomes'][self.ids[0]]['opencode'], dict(status='budget', hits=[False]))
        self.assertEqual(result['pairs']['freehand']['wins'], 7)
        self.assertEqual(result['pairs']['opencode']['losses'], 1)
        self.assertEqual(result['totals']['attempts'], 25)
        self.assertEqual(result['totals']['unknown_usage'], 1)
        self.assertEqual(result['totals']['input'], 24 * 7)
        self.assertEqual(result['totals']['effort'], {'medium': 24})
        self.assertEqual(result['infra_by_reason'], {'http_429': 1})
        rivet = result['products']['rivet']
        self.assertEqual((rivet['passed'], rivet['tasks'], rivet['correct_inputs'], rivet['inputs']), (7, 8, 10, 11))
        self.assertEqual((rivet['rate'], rivet['input_rate'], rivet['mean_input_rate']), (7 / 8, 10 / 11, 7.5 / 8))
        self.assertEqual(rivet['cost']['attempts'], 8)
        self.assertEqual(result['costs']['rivet']['attempts'], 9)
        self.identity.side_effect = AssertionError('Audit must not launch peers')
        self.assertEqual(compare.audit(self.out), result)
        self.loader.assert_not_called()
        self.assertEqual(paired._read(self.out / 'audit.json')['matched_inputs'], 11)
        self.assertIn('10/11', (self.out / 'report.md').read_text(encoding='utf-8'))
        for folder in ('attempts', 'scores', '.'):
            for p in (self.out / folder).glob('*'):
                if p.is_file():
                    self.assertNotIn(_FIXTURE.encode(), p.read_bytes())

    def test_rivet_only_needs_no_peers_and_handles_fatal_or_consecutive_failures(self):
        self.identity.side_effect = AssertionError('Single-agent runs must not launch peers')
        with redirect_stdout(io.StringIO()), patch.object(compare, 'getpass', return_value=_FIXTURE) as ask:
            args = ['--out', str(self.out)]
            self.assertEqual(compare.main(['freeze', *args, '--rivet-only']), 0)
            plan = paired._read(self.out / 'plan.json')
            self.assertTrue(plan['rivet_only'])
            self.assertEqual(plan['peers'], {})
            self.assertEqual(len(plan['slots']), 8)
            ask.assert_not_called()
            with self._fake(lambda *_: _view([], 'http_403')):
                self.assertEqual(compare.main(['run', *args, '--ask-key']), 3)
            self.assertEqual(len(self.calls), 1)
            with self._fake(lambda *_: _view([], 'http_429')):
                self.assertEqual(compare.main(['run', *args, '--ask-key', '--limit', '8']), 3)
            self.assertEqual(len(self.calls), 4)
            with self._fake():
                self.assertEqual(compare.main(['run', *args, '--ask-key']), 0)
            self.assertEqual(ask.call_count, 3)
            self.assertEqual(compare.main(['audit', *args]), 0)
        result = compare.audit(self.out)
        self.assertTrue(result['complete'])
        self.assertEqual(result['pairs'], {})
        self.assertEqual(result['products']['rivet']['passed'], 8)
        self.assertEqual(result['products']['rivet']['correct_inputs'], 11)
        self.assertEqual(result['infra'], 4)

    def test_one_guess_only_with_strict_cells_order_shapes_and_json(self):
        expected = [[[1]], [[0]]]
        for grids, hits in [([[[1]], [[0]]], [True, True]), ([[[True]], [[0]]], [False, True]),
                            ([[[1.0]], [[0]]], [False, True]), ([[[1]], [[0], [0]]], [True, False]),
                            (expected[::-1], [False, False]), (expected[:1], [False, False]),
                            (expected + expected, [False, False]), (None, [False, False])]:
            with self.subTest(grids=grids):
                self.assertEqual(compare._predictions({'answer.json': json.dumps(grids)}, expected), hits)
        for files in ({}, {'other.json': json.dumps(expected)}, {'answer.json': '{}[]'}, {'answer.json': 'null'}):
            self.assertEqual(compare._predictions(files, expected), [False, False])
        with self.assertRaises(ValueError):
            compare._annotate(dict(status='pass', reason=''), _view([]), expected)

    def test_bad_credential_source_or_override_cannot_spend_or_leak_callback_diagnostics(self):
        compare.freeze(self.out, rivet_only=True)
        with self._fake():
            with patch.dict(os.environ, HOLLOW_BASE_URL='https://other.invalid/v1'), self.assertRaises(provider.Failure):
                compare.run(self.out, 1, key_loader=self.loader)
            self.loader.assert_not_called()
            for value in (None, '', 'invalid value'):
                with self.assertRaises(provider.Failure):
                    compare.run(self.out, 1, key_loader=lambda: value)
            with patch.object(compare, 'getpass', side_effect=RuntimeError(_FIXTURE)), redirect_stderr(io.StringIO()) as err:
                self.assertEqual(compare.main(['run', '--out', str(self.out), '--ask-key']), 1)
                self.assertNotIn(_FIXTURE, err.getvalue())
            self.assertEqual(self.calls, [])

    def test_endpoint_change_while_waiting_for_key_prevents_submission(self):
        compare.freeze(self.out, rivet_only=True)

        def redirected_during_prompt():
            os.environ['HOLLOW_BASE_URL'] = 'https://other.invalid/v1'
            return _FIXTURE

        with self._fake(), self.assertRaisesRegex(provider.Failure, 'non_default_endpoint'):
            compare.run(self.out, 1, key_loader=redirected_during_prompt)
        self.assertEqual(self.calls, [])
        self.assertFalse(list((self.out / 'attempts').glob('*.json')))

    def test_source_peer_schedule_or_corpus_drift_refuses_live_use(self):
        compare.freeze(self.out)
        self.identity.return_value = dict(_PEERS, freehand={'version': 'changed'})
        with self.assertRaises(ValueError):
            compare.run(self.out, 1, key_loader=self.loader)
        self.identity.return_value = _PEERS
        for relative in ('clients/rivet/rivet/agent.py', 'bench/data/arc/evaluation/0934a4d8.json', 'tools/arc_compare.py'):
            path = self.out / 'frozen' / relative
            original = path.read_bytes()
            path.write_bytes(original + b' ')
            with self.assertRaises(ValueError):
                compare.run(self.out, 1, key_loader=self.loader)
            path.write_bytes(original)
        plan = paired._read(self.out / 'plan.json')
        plan.pop('id')
        plan['slots'].reverse()
        study._write(self.out / 'plan.json', study._seal(plan), replace=True)
        with self.assertRaises(ValueError):
            compare.run(self.out, key_loader=self.loader)
        self.loader.assert_not_called()

    def test_judge_interruption_recovers_unscored_snapshot_and_audit_rejects_forgery(self):
        compare.freeze(self.out, rivet_only=True)
        with self._fake():
            with patch.object(study.scorer, 'score', side_effect=OSError('offline fixture')), self.assertRaises(OSError):
                compare.run(self.out, 1, key_loader=self.loader)
            path = next((self.out / 'attempts').glob('*.json'))
            path.rename(path.with_suffix('.pending'))
            with self.assertRaises(ValueError):
                compare.audit(self.out)
            result = compare.run(self.out, 1, key_loader=self.loader)
        self.assertEqual(result['matched'], 2)
        self.assertEqual(len(set(self.calls)), 2)
        self.assertEqual(compare.audit(self.out), result)
        for name in ('summary.json', 'report.md'):
            path = self.out / name
            raw = path.read_bytes()
            path.write_bytes(b'{}')
            with self.assertRaises(ValueError):
                compare.audit(self.out)
            path.write_bytes(raw)
        path = next((self.out / 'scores').glob('*.json'))
        score = paired._read(path)
        score.pop('id')
        score.update(status='fail', reason='exit')
        study._write(path, study._seal(score), replace=True)
        with self.assertRaisesRegex(ValueError, 'Replay mismatch'):
            compare.audit(self.out)
        self.assertFalse((self.out / 'audit.json').exists())

    def test_frozen_cli_runs_offline_with_no_installed_peers_or_project(self):
        compare.freeze(self.out)
        with self._fake():
            compare.run(self.out, 1, key_loader=self.loader)
        script = '''
import sys
def offline(event, args):
    if event.startswith('socket.'):
        raise AssertionError(event)
sys.addaudithook(offline)
sys.path.insert(0, '.')
from tools import arc_compare
raise SystemExit(arc_compare.main(['audit', '--out', '..']))
'''
        env = {k: os.environ[k] for k in ('SYSTEMROOT', 'WINDIR', 'TEMP', 'TMP') if k in os.environ}
        child = subprocess.run([sys.executable, '-I', '-S', '-B', '-X', 'utf8', '-c', script],
                               cwd=self.out / 'frozen', stdin=subprocess.DEVNULL, capture_output=True,
                               env=env, encoding='utf-8', timeout=30)
        self.assertEqual(child.returncode, 0, child.stderr)
        self.assertEqual(paired._read(self.out / 'audit.json')['attempts'], 1)

    @unittest.skipUnless(os.name == 'nt', 'Requires native Windows process isolation')
    def test_real_isolated_driver_only_sees_public_puzzle_and_no_grader(self):
        src = self.folder / 'fixture'
        for name, path in compare._inventory(self.tasks):
            if not name.startswith('clients/'):
                dest = src / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, dest)
        (src / 'rivet/agent.py').write_text('''
import json, sys
from pathlib import Path

def solve(workspace, prompt, **kwargs):
    assert sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode
    assert 'bench.arc' not in sys.modules and 'bench.study' not in sys.modules
    assert not (Path(__file__).resolve().parents[1] / 'bench/data').exists()
    assert [p.name for p in Path.cwd().iterdir()] == ['puzzle.json']
    puzzle = json.loads(workspace.read('puzzle.json'))
    assert puzzle['train'] and all(set(pair) == {'input'} for pair in puzzle['test'])
    assert prompt.startswith('Read puzzle.json')
    workspace.write('answer.json', '[]')
    return dict(answer='done', verified=False, verification='')
''', encoding='utf-8')
        with patch.object(study, '_ROOT', src), patch.object(gateway, 'Gateway') as fake:
            server = fake.return_value.__enter__.return_value
            server.base = 'http://127.0.0.1:1/v1'
            server.report.return_value = _view([])['api']
            compare.freeze(self.out, rivet_only=True)
            result = compare.run(self.out, 1, key_loader=self.loader)
            self.assertEqual(result['outcomes'][self.ids[0]]['rivet'], dict(status='fail', hits=[False]))
            self.assertEqual(compare.audit(self.out), result)


if __name__ == '__main__':
    unittest.main()
