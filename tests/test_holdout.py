"""Offline tests for the four-client holdout. No provider credentials or live peers."""

from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from getpass import GetPassWarning
from hashlib import sha256
import io
from itertools import combinations
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import warnings

from bench import gateway, native, study
from rivet import provider
from tools import holdout, paired


_PEERS = dict(freehand=dict(version='0.1.5', sha256='b' * 64, source_sha256='c' * 64),
              opencode=dict(version='2.4.5', sha256='a' * 64))
_REPLICATION = ('humaneval-82', 'mbpp-391', 'humaneval-154', 'mbpp-797',
                'humaneval-52', 'mbpp-306', 'humaneval-44', 'mbpp-784',
                'humaneval-33', 'mbpp-802', 'humaneval-135', 'mbpp-573',
                'humaneval-107', 'mbpp-164', 'humaneval-143', 'mbpp-266')


def _submission(status='pass'):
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
    return dict(files={'solution.py': f'answer = {int(status == "pass")}'}, elapsed=2.5, api=api, client=client)


class HoldoutTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        base = Path(folder.name).resolve()
        self.out, self.current, self.before = base / 'план', base / 'current', base / 'old'
        for name in holdout._SOURCES:
            path = self.current / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if name.endswith('.json'):
                path.write_bytes(b'[]')
            else:
                shutil.copyfile(study._ROOT / name, path)
        for name in holdout._CLIENT:
            path = self.before / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.current / name, path)
        for src, version, answer in ((self.before, 'old', 0), (self.current, 'new', 1)):
            (src / 'rivet/__init__.py').write_text(f'__version__ = {version!r}', encoding='utf-8')
            (src / 'rivet/agent.py').write_text(f'''
import os, sys
from pathlib import Path

def solve(workspace, prompt, **kwargs):
    assert sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode
    assert 'bench.study' not in sys.modules and 'bench.corpus' not in sys.modules
    assert not (Path(__file__).resolve().parents[1] / 'bench/data').exists()
    assert prompt == 'public prompt' and not list(Path.cwd().iterdir())
    assert kwargs['limit'] == 10 and 0 < kwargs['seconds'] <= 240
    workspace.write('solution.py', 'answer = {answer}\\npid = ' + str(os.getpid()))
    return dict(answer='done', verified=False, verification='')
''', encoding='utf-8')
        # No actual puzzle, reference, or log is read by this test suite. The
        # temporary frozen CLI receives the same self-contained synthetic cases.
        self.tasks = {name: dict(id=name, suite=name.split('-')[0], prompt='public prompt', files={},
                                 tests='from solution import answer\nassert answer == 1')
                      for name in (*study._PILOT, *holdout._TASKS, *_REPLICATION, *holdout._CONFIRMATION)}
        with (self.current / 'bench/study.py').open('a', encoding='utf-8') as f:
            f.write(f'\ndef cases(): return {self.tasks!r}\n')
        self._mock(study, '_ROOT', new=self.current)
        self._mock(study, 'cases', return_value=self.tasks)
        self.identity = self._mock(native, 'identity', return_value=_PEERS)
        self.key = self._mock(study, 'load_key', return_value='fixture-only')
        self.enterContext(patch.dict(os.environ, HOLLOW_BASE_URL=provider.DEFAULT_BASE_URL))
        self._mock(provider.Client, 'exchange', side_effect=AssertionError('Unexpected provider request'))
        self._mock(provider, 'load_key', side_effect=AssertionError('Unexpected credential lookup'))
        self.plan = holdout.freeze(self.before, self.out)
        self.key.assert_not_called()
        self.calls = []

    def _mock(self, obj, name, **kwargs):
        ctx = patch.object(obj, name, **kwargs)
        self.addCleanup(ctx.stop)
        return ctx.start()

    def _fixture(self, *statuses):
        iterator = iter(statuses)

        def capture(root, plan, slot, number, task, token):
            self.calls.append((slot['key'], number))
            self.assertEqual(token, 'fixture-only')
            with patch.object(study, 'trial', return_value=_submission(next(iterator, 'pass'))):
                return study._capture(root, plan['id'], slot, number, task['prompt'], task['files'], token)
        return patch.object(holdout, '_capture', side_effect=capture)

    def test_fixed_plan_balances_every_pair_and_pins_both_versions(self):
        plan = self.plan
        self.assertEqual(plan['versions'], dict(baseline='old', rivet='new'))
        self.assertEqual((plan['calls'], plan['seconds'], plan['output'], plan['jobs']), (10, 240, 8192, 1))
        self.assertEqual(plan['model'], 'gpt-6.2-sol')
        self.assertIsNone(plan['sent_effort'])
        self.assertIsNone(plan['observed_effort_required'])
        self.assertEqual(list(plan['tasks']), ['humaneval-23', 'mbpp-754', 'humaneval-58', 'mbpp-559',
                                              'humaneval-31', 'mbpp-272'])
        self.assertEqual(len({s['key'] for s in plan['slots']}), 24)
        self.assertFalse(set(plan['tasks']) & set(study._PILOT + study._CALIBRATION))
        orders = [[s['product'] for s in plan['slots'] if s['task'] == t] for t in plan['tasks']]
        for a, b in combinations(holdout._PRODUCTS, 2):
            self.assertEqual(sum(order.index(a) < order.index(b) for order in orders), 3)
        for product in holdout._PRODUCTS:
            for position in range(4):
                self.assertIn(sum(order[position] == product for order in orders), (1, 2))
        with self.assertRaises(FileExistsError):
            holdout.freeze(self.before, self.out)
        self.assertNotIn('answer == 1', (self.out / 'plan.json').read_text(encoding='utf-8'))
        with patch.object(provider, 'EFFORT', 'high'), self.assertRaises(ValueError):
            holdout.run(self.out, 1)
        self.key.assert_not_called()

    def test_key_loader_is_lazy_and_used_once_per_run_including_retries(self):
        loader = Mock(return_value=' fixture-only ')
        with self.assertRaises(ValueError):
            holdout.run(self.out, 0, key_loader=loader)
        with patch.object(native, 'identity', return_value={}), self.assertRaises(ValueError):
            holdout.run(self.out, 1, key_loader=loader)
        loader.assert_not_called()
        with self._fixture('http_429', *(['client'] * 24)):
            result = holdout.run(self.out, 25, key_loader=loader)
            self.assertEqual((result['complete'], result['valid'], result['infra']), (True, 24, 1))
            loader.assert_called_once_with()
            self.assertEqual(holdout.audit(self.out), result)
            audit = (self.out / 'audit.json').read_bytes()
            self.assertEqual(holdout.run(self.out, key_loader=loader), result)
            loader.assert_called_once_with()
            with patch.object(holdout, 'getpass') as ask, redirect_stdout(io.StringIO()):
                self.assertEqual(holdout.main(['run', '--out', str(self.out), '--ask-key']), 0)
                ask.assert_not_called()
            self.assertEqual((self.out / 'audit.json').read_bytes(), audit)
        self.key.assert_not_called()

    def test_key_loader_rejects_invalid_values_or_redirects_without_fallback(self):
        holdout.audit(self.out)
        audit = (self.out / 'audit.json').read_bytes()
        loader = Mock(return_value='fixture-only')
        with self._fixture(), patch.dict(os.environ, HOLLOW_API_KEY='ambient-fixture'):
            with patch.dict(os.environ, HOLLOW_BASE_URL='https://other.invalid/v1'):
                with self.assertRaisesRegex(provider.Failure, 'non_default_endpoint'):
                    holdout.run(self.out, 1, key_loader=loader)
            loader.assert_not_called()
            for value in (None, '', ' ', 'invalid value', '{env:OTHER}'):
                with self.subTest(value=value), self.assertRaises(provider.Failure):
                    holdout.run(self.out, 1, key_loader=lambda: value)

            def changed_endpoint():
                os.environ['HOLLOW_BASE_URL'] = 'https://other.invalid/v1'
                return 'fixture-only'

            with self.assertRaisesRegex(provider.Failure, 'non_default_endpoint'):
                holdout.run(self.out, 1, key_loader=changed_endpoint)
        self.assertEqual(self.calls, [])
        self.assertEqual((self.out / 'audit.json').read_bytes(), audit)
        self.key.assert_not_called()

    def test_key_prompt_is_hidden_and_failures_do_not_disclose_callback_text(self):
        def echo_fallback(_):
            warnings.warn('fixture-only', GetPassWarning)
            self.fail('Refuse echoing input')

        args = ['run', '--out', str(self.out), '--ask-key', '--limit', '1']
        for cause, reason in ((echo_fallback, 'interactive_terminal_required'),
                              (EOFError('fixture-only'), 'interactive_terminal_required'),
                              (RuntimeError('fixture-only'), 'key_loader_failed')):
            with self.subTest(reason=reason), self._fixture(), patch.object(holdout, 'getpass', side_effect=cause), \
                    redirect_stderr(io.StringIO()) as err, redirect_stdout(io.StringIO()) as out:
                self.assertEqual(holdout.main(args), 1)
                self.assertIn(reason, err.getvalue())
                self.assertNotIn('fixture-only', err.getvalue() + out.getvalue())
        with patch.object(holdout, 'getpass', side_effect=KeyboardInterrupt):
            self.assertEqual(holdout.main(args), 130)
        self.assertEqual(self.calls, [])
        self.key.assert_not_called()

    def test_replication_ask_key_uses_one_hidden_prompt_and_leaves_no_credential_in_results(self):
        target = self._replication_sources()
        with patch.object(holdout, 'getpass', return_value='fixture-only') as ask, self._fixture('client', 'pass'), \
                redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            args = ['--out', str(target)]
            self.assertEqual(holdout.main(['freeze', '--baseline', str(self.before), '--replication', *args]), 0)
            ask.assert_not_called()
            self.assertEqual(holdout.main(['run', *args, '--ask-key', '--attempts', '2']), 3)
            self.assertEqual(holdout.main(['audit', *args]), 0)
            ask.assert_called_once()
            self.assertNotIn('fixture-only', out.getvalue() + err.getvalue())
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(paired._read(target / 'audit.json')['valid'], 2)
        for folder in (target, target / 'attempts', target / 'scores'):
            for path in folder.iterdir():
                if path.is_file():
                    self.assertNotIn(b'fixture-only', path.read_bytes())
        self.key.assert_not_called()

    @unittest.skipUnless(os.name == 'nt', 'Uses native Windows Job Objects')
    def test_real_drivers_use_two_clean_processes_and_only_public_inputs(self):
        # The tiny synthetic engines produce separate snapshots without HTTP.
        # Simulate evidence so we also exercise the real common judge.
        with patch.object(gateway, 'Gateway') as fake:
            server = fake.return_value.__enter__.return_value
            server.base = 'http://127.0.0.1:1/v1'
            server.report.return_value = _submission()['api']
            summary = holdout.run(self.out, 2)
        self.assertEqual(summary['outcomes'][holdout._TASKS[0]],
                         dict(baseline='fail', rivet='pass', freehand=None, opencode=None))
        entries = [paired._read(p) for p in (self.out / 'attempts').glob('*.json')]
        pids = {r['files']['solution.py'].split('pid = ')[-1] for r in entries}
        self.assertEqual(len(pids), 2)
        self.assertNotIn(str(os.getpid()), pids)
        self.assertEqual(holdout.audit(self.out), summary)
        self.assertFalse(any(b'fixture-only' in p.read_bytes() for p in (self.out / 'attempts').glob('*.json')))

    def test_limited_runs_resume_in_order_include_infra_and_count_only_complete_groups(self):
        with self._fixture('http_429', 'pass', 'budget', 'client', *(['pass'] * 20), 'fail'):
            part = holdout.run(self.out, 4)
            self.assertEqual((part['matched'], part['valid'], part['infra']), (0, 3, 1))
            self.assertIsNone(part['products']['rivet']['rate'])
            self.assertEqual(holdout.audit(self.out), part)
            almost = holdout.run(self.out, 20)
            self.assertFalse((self.out / 'audit.json').exists())
            self.assertEqual((almost['matched'], almost['valid']), (5, 23))
            result = holdout.run(self.out, 1)
            self.key.reset_mock()
            self.assertEqual(holdout.run(self.out, 1), result)
            self.key.assert_not_called()
        self.assertEqual(self.calls, [(s['key'], 1) for s in self.plan['slots']] + [(self.plan['slots'][0]['key'], 2)])
        self.assertTrue(result['complete'])
        self.assertEqual((result['totals']['calls'], result['totals']['input']), (25, 168))
        self.assertEqual(result['costs']['baseline']['unknown_usage'], 1)
        self.assertEqual(result['totals']['effort'], {'medium': 24})
        self.assertEqual(result['infra_by_reason'], {'http_429': 1})
        self.assertEqual(result['products']['rivet']['passed'], 6)
        self.assertEqual(result['suites']['humaneval']['matched'], 3)
        for pair in result['pairs'].values():
            self.assertEqual((pair['wins'], pair['losses'], pair['ties']), (1, 0, 5))
        self.identity.side_effect = AssertionError('Do not launch peers during offline audit')
        self.assertEqual(holdout.audit(self.out), result)
        self.key.assert_not_called()
        self.assertEqual(paired._read(self.out / 'audit.json')['attempts'], 25)

    def test_fatal_and_consecutive_infra_pause_and_cli_retains_partial_metrics(self):
        with self._fixture('http_403', 'http_429', 'http_429', 'http_429'), redirect_stdout(io.StringIO()):
            args = ['--out', str(self.out)]
            self.assertEqual(holdout.main(['run', *args, '--limit', '20']), 3)
            self.assertEqual(len(self.calls), 1)
            self.assertEqual(holdout.main(['run', *args, '--attempts', '20']), 3)
            self.assertEqual(len(self.calls), 4)
            self.assertEqual(holdout.main(['audit', *args]), 0)
            with redirect_stderr(io.StringIO()):
                self.assertEqual(holdout.main(['run', *args, '--limit', '0']), 1)
            self.assertEqual(paired._read(self.out / 'audit.json')['valid'], 0)

    def test_recover_snapshot_if_judge_fails_without_retrying_the_solver(self):
        with self._fixture('fail', 'pass'):
            with patch.object(study.scorer, 'score', side_effect=OSError('judge')), self.assertRaises(OSError):
                holdout.run(self.out, 1)
            path = next((self.out / 'attempts').glob('*.json'))
            path.rename(path.with_suffix('.pending'))
            with self.assertRaises(ValueError):
                holdout.audit(self.out)
            summary = holdout.run(self.out, 1)
            self.assertEqual(summary['outcomes'][holdout._TASKS[0]]['baseline'], 'fail')
            self.assertEqual(len(set(key for key, _ in self.calls)), 2)
            self.assertEqual(holdout.audit(self.out), summary)

    def test_rejects_environment_task_source_and_order_drift_before_spend(self):
        self.identity.return_value = {'opencode': {}}
        with self.assertRaises(ValueError):
            holdout.run(self.out)
        self.identity.return_value = _PEERS
        with patch.dict(self.tasks[holdout._TASKS[0]], tests='assert False'), self.assertRaises(ValueError):
            holdout.run(self.out)
        path = self.out / 'frozen/clients/baseline/rivet/agent.py'
        original = path.read_bytes()
        path.write_bytes(original + b'\n')
        with self.assertRaises(ValueError):
            holdout.run(self.out)
        path.write_bytes(original)
        plan = paired._read(self.out / 'plan.json')
        plan.pop('id')
        plan['slots'].reverse()
        study._write(self.out / 'plan.json', study._seal(plan), replace=True)
        with self.assertRaises(ValueError):
            holdout.run(self.out)
        self.key.assert_not_called()

    def test_frozen_cli_can_audit_the_synthetic_cases_without_the_project_or_network(self):
        target = self.out.parent / 'autonomous'
        with redirect_stdout(io.StringIO()):
            self.assertEqual(holdout.main(['freeze', '--baseline', str(self.before), '--out', str(target)]), 0)
        self._offline_audit(target)

    def _offline_audit(self, target):
        (self.current / 'rivet/agent.py').write_text('raise AssertionError()', encoding='utf-8')
        script = '''
import sys
def offline(event, args):
    if event.startswith(('socket.', 'subprocess.')):
        raise AssertionError(event)
sys.addaudithook(offline)
sys.path.insert(0, '.')
from tools import holdout
raise SystemExit(holdout.main(['audit', '--out', '..']))
'''
        child = subprocess.run([sys.executable, '-I', '-S', '-B', '-X', 'utf8', '-c', script],
                               cwd=target / 'frozen', stdin=subprocess.DEVNULL, capture_output=True,
                               env={k: os.environ[k] for k in ('SYSTEMROOT', 'WINDIR') if k in os.environ},
                               encoding='utf-8', timeout=20)
        self.assertEqual(child.returncode, 0, child.stderr)
        self.assertEqual(paired._read(target / 'audit.json')['attempts'], 0)
        self.key.assert_not_called()

    def test_confirmation_sample_excludes_first_16_and_uses_only_the_pinned_baseline(self):
        out = self.out.parent / 'confirm'
        with self.assertRaises(ValueError):
            holdout.freeze(self.before, out, replication=True, confirmation=True)
        for root, version in ((self.before,'0.11.0'),(self.current,'0.12.0')):
            (root/'rivet/__init__.py').write_text(f'__version__ = {version!r}\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'зафиксированный'):
            holdout.freeze(self.before, out, confirmation=True)
        digest = study._digest({k:holdout._hash(self.before/k) for k in holdout._CLIENT_011})
        with patch.object(holdout,'_BASELINE_011',digest), redirect_stdout(io.StringIO()):
            self.assertEqual(holdout.main(['freeze','--confirmation','--baseline',str(self.before),
                                           '--out',str(out)]),0)
            plan = paired._read(out/'plan.json')
            self.assertEqual(plan['kind'],'confirmation')
            self.assertEqual(plan['versions'],{'baseline':'0.11.0','rivet':'0.12.0'})
            self.assertEqual(len(plan['slots']),64)
            self.assertTrue(set(plan['tasks']).isdisjoint((*_REPLICATION,*holdout._TASKS)))
            self.assertEqual(set(plan['tasks']),set(holdout._CONFIRMATION))
            self.assertFalse((out/'frozen/clients/baseline/rivet/grid_relations.py').exists())
            self.assertTrue((out/'frozen/clients/rivet/rivet/grid_relations.py').is_file())
            self.assertEqual(holdout.audit(out)['planned'],64)
            (out/'frozen/clients/baseline/rivet/evidence.py').write_bytes(b'changed')
            with self.assertRaises(ValueError):
                holdout.audit(out)
        self.key.assert_not_called()

    def _replication_sources(self):
        for root, version in ((self.before, '0.9.0'), (self.current, '0.11.0')):
            (root / 'rivet/__init__.py').write_text(f'__version__ = {version!r}', encoding='utf-8')
        with (self.before / 'rivet/workspace.py').open('a', encoding='utf-8') as f:
            f.write('\n# Old engine workspace\n')
        return self.out.parent / 'replication'

    def test_selection_auditor_uses_only_names_including_failed_and_pending_attempts(self):
        from tools import replication_ids
        folder = self.out.parent / 'archive/run-01/attempts'
        folder.mkdir(parents=True)
        for name in ('humaneval-17-1-rivet.00002.json', 'humaneval-17-1-freehand.00001.json',
                     'mbpp-71-1-baseline.00001.pending', 'workshop-rollout-1-opencode.00001.json'):
            (folder / name).write_bytes(b'Not a result')
        with patch.object(Path, 'read_bytes', side_effect=AssertionError('Do not open attempts')), \
             patch.object(Path, 'read_text', side_effect=AssertionError('Do not open attempts')):
            self.assertEqual(replication_ids.attempted(folder.parent.parent, ['run-01']),
                             {'humaneval-17', 'mbpp-71'})
        (folder / 'mbpp-71-unknown.json').touch()
        with self.assertRaises(ValueError):
            replication_ids.attempted(folder.parent.parent, ['run-01'])

    def test_replication_ids_order_versions_and_pair_balance_in_each_suite(self):
        target = self._replication_sources()
        plan = holdout.freeze(self.before, target, replication=True)
        self.assertEqual(plan['kind'], 'replication')
        self.assertEqual(plan['versions'], {'baseline': '0.9.0', 'rivet': '0.11.0'})
        for key in ('model', 'sent_effort', 'observed_effort_required', 'stream', 'store', 'jobs', 'calls',
                    'seconds', 'output', 'score_seconds', 'score_hash_seed', 'provider', 'peers'):
            self.assertEqual(plan[key], self.plan[key])
        self.assertEqual(tuple(plan['tasks']), _REPLICATION)
        self.assertTrue(set(_REPLICATION).isdisjoint(self.plan['tasks']))
        self.assertEqual(plan['selection']['excluded'], {'humaneval': 71, 'mbpp': 177})
        self.assertEqual(plan['selection']['excluded_ids_sha256'],
                         '228334fa2551bc0817230e94f37b157af8267960b56091a3edb3222c52865cab')
        self.assertEqual(plan['selection']['selected_ids_sha256'], sha256('\n'.join(_REPLICATION).encode()).hexdigest())
        self.assertEqual(len({s['key'] for s in plan['slots']}), 64)
        self.assertEqual([s['task'] for s in plan['slots']], [t for t in _REPLICATION for _ in range(4)])
        for suite in ('humaneval', 'mbpp'):
            orders = [[s['product'] for s in plan['slots'] if s['task'] == t]
                      for t in _REPLICATION if t.startswith(suite + '-')]
            for left, right in combinations(holdout._PRODUCTS, 2):
                self.assertEqual(sum(order.index(left) < order.index(right) for order in orders), 4)
            for position in range(4):
                self.assertEqual(Counter(order[position] for order in orders), dict.fromkeys(holdout._PRODUCTS, 2))
        # The original plan keeps its own schedule and report after replication.
        self.assertEqual(holdout.audit(self.out)['planned'], 24)
        self.assertIn('На шести задачах', (self.out / 'report.md').read_text(encoding='utf-8'))
        self.assertNotIn('шести задачах', (target / 'report.md').read_text(encoding='utf-8'))
        self.assertEqual(holdout.audit(target)['planned'], 64)
        self.key.assert_not_called()

    def test_replication_rejects_wrong_version_and_unshared_provider_even_if_resealed(self):
        target = self.out.parent / 'replication'
        with self.assertRaises(ValueError):
            holdout.freeze(self.before, target, replication=True)
        self.assertFalse(target.exists())
        self._replication_sources()
        with self.assertRaises(ValueError):
            holdout.freeze(self.before, target)
        path = self.before / 'rivet/provider.py'
        original = path.read_bytes()
        path.write_bytes(original + b'\n')
        with self.assertRaises(ValueError):
            holdout.freeze(self.before, target, replication=True)
        path.write_bytes(original)
        plan = holdout.freeze(self.before, target, replication=True)
        plan.pop('id')
        plan['selection']['prefix'] = 'changed'
        study._write(target / 'plan.json', study._seal(plan), replace=True)
        with self.assertRaises(ValueError):
            holdout.run(target, 1)
        self.key.assert_not_called()

    def test_replication_cli_freeze_and_standalone_audit_without_network_or_corpus(self):
        target = self._replication_sources()
        with redirect_stdout(io.StringIO()):
            self.assertEqual(holdout.main(['freeze', '--replication', '--baseline', str(self.before),
                                           '--out', str(target)]), 0)
        self.assertEqual(len(paired._read(target / 'plan.json')['slots']), 64)
        self._offline_audit(target)

    def test_replication_resume_and_report_use_all_sixteen_tasks_with_first_valid_locked(self):
        target = self._replication_sources()
        holdout.freeze(self.before, target, replication=True)
        with self._fixture('http_429', *(['client'] * 63), 'budget'):
            partial = holdout.run(target)
            self.assertEqual((partial['matched'], partial['valid'], partial['planned']), (15, 63, 64))
            self.assertEqual(holdout.audit(target), partial)
            report = io.StringIO()
            with redirect_stdout(report):
                self.assertEqual(holdout.main(['run', '--out', str(target), '--limit', '1']), 0)
            self.assertIn('16/16', report.getvalue())
        final = holdout.audit(target)
        self.assertEqual((final['matched'], final['valid'], final['infra']), (16, 64, 1))
        for suite in final['suites'].values():
            self.assertEqual((suite['planned'], suite['matched']), (8, 8))
        self.assertEqual(len(self.calls), 65)
        self.assertEqual(self.calls[-1], (self.calls[0][0], 2))
        self.assertEqual(holdout.audit(self.out)['planned'], 24)

    def test_replay_does_not_trust_resealed_score_summary_or_report(self):
        with self._fixture('pass'):
            holdout.run(self.out, 1)
        holdout.audit(self.out)
        for name in ('report.md', 'summary.json'):
            path = self.out / name
            original = path.read_bytes()
            path.write_bytes(b'{}')
            with self.assertRaises(ValueError):
                holdout.audit(self.out)
            path.write_bytes(original)
        path = next((self.out / 'scores').glob('*.json'))
        score = paired._read(path)
        score.pop('id')
        score.update(status='fail', reason='exit')
        study._write(path, study._seal(score), replace=True)
        with self.assertRaisesRegex(ValueError, 'Replay mismatch'):
            holdout.audit(self.out)
        self.assertFalse((self.out / 'audit.json').exists())


if __name__ == '__main__':
    unittest.main()
