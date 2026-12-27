import json
from collections import Counter
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from bench import study
from rivet import provider
from rivet.provider import MODEL, OUTPUT_TOKENS


def submission(answer=True):
    event = dict(model=MODEL, effort='medium', sent_effort=None, max_output_tokens=OUTPUT_TOKENS,
                 attempts=[{'http': 200}], usage={'input_tokens': 3, 'output_tokens': 1},
                 failure=None, reason='', tool_calls=1)
    return dict(elapsed=1.5, files={'solution.py': f'answer = {answer}'},
                client=dict(code=0, timeout=False, final=True, detail=''),
                api=dict(input=3, output=1, calls=1, events=[event], failure=None, reason=''))


class StudyTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / 'benchmark'
        peers = patch.object(study.native, 'identity', return_value={'freehand': {}, 'opencode': {}})
        peers.start()
        self.addCleanup(peers.stop)
        self.cases = study.cases()
        for task in self.cases.values():
            task['tests'] = 'from solution import answer\nassert answer'
        fake = patch.object(study, 'cases', return_value=self.cases)
        fake.start()
        self.addCleanup(fake.stop)
        self.plan = study.freeze(self.root, 'pilot', 1)

    def test_plan_is_balanced_unique_frozen_and_separate(self):
        self.assertEqual(self.plan['provider'], provider.DEFAULT_BASE_URL + '/responses')
        self.assertEqual(self.plan['model'], 'gpt-6.2-sol')
        self.assertIsNone(self.plan['sent_effort'])
        self.assertIsNone(self.plan['observed_effort_required'])
        slots = study.schedule('full', self.cases)
        self.assertEqual(len({s['key'] for s in slots}), 1869)
        self.assertEqual(len(self.plan['slots']), 9)
        for pos in range(0, len(slots), 3):
            triple = slots[pos:pos + 3]
            self.assertEqual(len({(s['task'], s['repeat']) for s in triple}), 1)
            self.assertEqual({s['product'] for s in triple}, {'rivet', 'freehand', 'opencode'})
        for pos in range(3):
            self.assertEqual(len({row['product'] for row in self.plan['slots'][pos::3]}), 3)
            for suite in ('humaneval', 'mbpp', 'workshop'):
                counts = Counter(s['product'] for s in slots[pos::3] if s['suite'] == suite)
                self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)
        with self.assertRaises(FileExistsError):
            study.freeze(self.root, 'full', 1)
        self.cases[self.plan['slots'][0]['task']]['prompt'] += ' drift'
        with self.assertRaises(ValueError):
            study.run(self.root)

    def test_freeze_rejects_forced_effort_and_changed_model(self):
        for field, value in (('EFFORT', 'medium'), ('MODEL', 'other')):
            with self.subTest(field=field), patch.object(provider, field, value), self.assertRaises(ValueError):
                study._plan('pilot', 1, self.cases)

    def test_fixed_endpoint_rejects_custom_env_or_profile_before_spending_or_modifying_audit(self):
        study.audit(self.root)
        audit = (self.root / 'audit.json').read_bytes()
        url = 'https://other.invalid/v1'
        for env in ({'HOLLOW_API_KEY': 'offline', 'HOLLOW_BASE_URL': url}, {}):
            with (self.subTest(env=bool(env)), patch.dict(study.os.environ, env, clear=True),
                  patch.object(provider, '_settings', return_value=(None, {'apiKey': 'offline', 'baseURL': url})),
                  patch.object(study, 'trial') as trial):
                with self.assertRaisesRegex(provider.Failure, 'non_default_endpoint'):
                    study.run(self.root, limit=1)
                trial.assert_not_called()
                self.assertEqual((self.root / 'audit.json').read_bytes(), audit)

    def test_rate_retry_not_counted_and_first_valid_locked_even_on_failure(self):
        rate = submission()
        rate['api'].update(failure='rate', reason='http_429')
        rate['client'].update(final=False, code=1, detail='client_error')
        with patch.object(study, 'load_key', return_value='fixture'), \
             patch.object(study, 'trial', side_effect=[rate, submission(False)] + [submission()] * 8) as solve:
            result = study.run(self.root)
            self.assertTrue(result['complete'])
            self.assertEqual((result['infra'], result['valid'], result['totals']['input']), (1, 9, 30))
            self.assertEqual(solve.call_count, 10)
            self.assertEqual(study.run(self.root), result)
            self.assertEqual(solve.call_count, 10)
        self.assertEqual(study.audit(self.root), result)
        self.assertEqual(sum(p['passed'] for s in result['suites'].values() for p in s['products'].values()), 8)
        self.assertFalse(result['lead'])

    def test_calibration_is_a_separate_balanced_study_and_never_confers_a_lead(self):
        from tools import paired
        dest = self.root.with_name('calibration')
        plan = study.freeze(dest, 'calibration')
        self.assertEqual(len(plan['slots']), 18)
        self.assertTrue(plan['tasks'].keys().isdisjoint(self.plan['tasks']))
        for pos in range(3):
            column = plan['slots'][pos::3]
            self.assertEqual(Counter((s['suite'], s['product']) for s in column),
                             {(s, p): 1 for s in ('humaneval', 'mbpp') for p in ('rivet', 'opencode', 'freehand')})
        with patch.object(study, 'load_key', return_value='fixture'), \
             patch.object(study, 'trial', side_effect=lambda product, *_: submission(product == 'rivet')):
            study.run(dest)
        audited = study.audit(dest)
        result, triples = paired.verify(dest)
        self.assertEqual(len(triples), 6)
        self.assertEqual(result, audited)
        self.assertTrue(result['complete'])
        self.assertFalse(result['lead'])
        self.assertIn('Калибровка', (dest / 'report.md').read_text(encoding='utf-8'))
        self.assertFalse((self.root / 'audit.json').exists())

    def test_deadline_or_budget_even_with_working_file_is_not_infra(self):
        for kind, reason in [('budget', 'call_limit'), ('protocol', 'output_limit_exceeded'),
                             ('timeout', 'deadline')]:
            view = submission()
            view['api'].update(failure=kind, reason=reason)
            self.assertEqual(study.classify(view)[0], 'budget')
        view['api'].update(failure='timeout', reason='http_504')
        self.assertEqual(study.classify(view)[0], 'infra')
        view = submission()
        view['client'].update(code=1, final=False, detail='client_error')
        self.assertEqual(study.classify(view)[0], 'client')

    def test_replay_requires_consistent_default_effort_and_usage(self):
        for effort in (None, 'high', 'other'):
            view = submission()
            view['api']['events'][0].update(effort=effort, requested_effort='max')
            self.assertEqual(study.classify(view), ('score', ''))
        for item in ({'sent_effort': 'medium'}, {'effort': 2}, {'effort': 'unrecorded'}, {'model': 'other'},
                     {'max_output_tokens': 8193}, {'max_output_tokens': 8192.0},
                     {'usage': {'input_tokens': 3, 'output_tokens': 1, 'total_tokens': 4.0}},
                     {'usage': {'input_tokens': 4, 'output_tokens': 1}}):
            view = submission()
            view['api']['events'][0].update(item)
            with self.assertRaises(ValueError):
                study.classify(view)
        for field, value in (('calls', True), ('input', 3.0), ('output', True)):
            view = submission()
            view['api'][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                study.classify(view)

    def test_scorer_outage_resumes_from_original_snapshot_without_second_solve(self):
        with patch.object(study, 'load_key', return_value='fixture'), \
             patch.object(study, 'trial', return_value=submission()) as solve:
            with patch.object(study.scorer, 'score', side_effect=OSError('runner unavailable')):
                with self.assertRaises(OSError):
                    study.run(self.root, limit=1)
            summary = study.run(self.root, limit=1)
            self.assertEqual((summary['valid'], solve.call_count), (2, 2))
        path = next((self.root / 'attempts').glob('*.json'))
        data = json.loads(path.read_bytes())
        data['files']['solution.py'] = 'answer = False'
        path.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            study.audit(self.root)

    def test_audit_reexecutes_and_rejects_disagreement(self):
        with patch.object(study, 'load_key', return_value='fixture'), \
             patch.object(study, 'trial', return_value=submission()):
            study.run(self.root, limit=1)
        study.audit(self.root)
        with patch.object(study.scorer, 'score', return_value={'passed': False, 'reason': 'exit', 'elapsed': 1}):
            with self.assertRaises(ValueError):
                study.audit(self.root)
        self.assertFalse((self.root / 'audit.json').exists())

    def test_wrong_solver_version_cannot_delete_an_existing_audit(self):
        study.audit(self.root)
        marker = self.root / 'audit.json'
        before = marker.read_bytes()
        with patch.object(study, '__version__', 'different'), self.assertRaises(ValueError):
            study.audit(self.root)
        self.assertEqual(marker.read_bytes(), before)

    def test_only_transient_errors_can_precede_a_retry(self):
        view = submission()
        attempts = view['api']['events'][0]['attempts']
        attempts.insert(0, {'http': 429, 'failure': 'rate', 'reason': 'http_429'})
        self.assertEqual(study.classify(view), ('score', ''))
        for bad in ({'http': 200}, {'http': 401, 'failure': 'auth', 'reason': 'http_401'},
                    {'http': None, 'failure': 'transport', 'reason': 'certificate'}):
            attempts[0] = bad
            with self.subTest(first=bad), self.assertRaises(ValueError):
                study.classify(view)

    def test_interrupted_publication_recovers_same_submission_and_cost(self):
        with patch.object(study, 'load_key', return_value='fixture'), \
             patch.object(study, 'trial', side_effect=[submission(False), submission()]):
            with patch.object(study.os, 'link', side_effect=OSError('interrupted publication')):
                with self.assertRaises(OSError):
                    study.run(self.root, limit=1)
            summary = study.run(self.root, limit=1)
        self.assertEqual((summary['valid'], summary['totals']['input']), (2, 6))
        self.assertEqual(study.audit(self.root), summary)

    def test_snapshot_io_failure_cannot_be_scored_as_bad_code(self):
        with patch.object(study.native, 'measured', return_value=(submission()['client'], 1.0)), \
             patch.object(study.Workspace, 'files', side_effect=PermissionError('temporary lock')):
            view = study.trial('freehand', 'Test', {}, 'fixture')
        view['api'] = submission()['api']
        self.assertEqual(study.classify(view), ('infra', 'snapshot_io'))

    def test_provider_truncation_requires_the_right_model_with_optional_effort(self):
        for changes, outcome in [({'model': 'other'}, ('infra', 'response_model')),
                                 ({'effort': 'high'}, ('budget', 'max_output_tokens')),
                                 ({'effort': None}, ('budget', 'max_output_tokens'))]:
            view = submission()
            view['api'].update(failure='budget', reason='max_output_tokens')
            view['api']['events'][0].update(**changes, failure='budget', reason='max_output_tokens')
            self.assertEqual(study.classify(view), outcome)

    def test_invalid_file_cannot_earn_another_attempt_and_extends_invalidate_audit(self):
        bad = submission()
        bad['files']['../oops.py'] = 'pass'
        with patch.object(study, 'load_key', return_value='fixture'), \
             patch.object(study, 'trial', side_effect=[bad, submission(), submission()]):
            result = study.run(self.root, limit=1)
            self.assertEqual(result['valid'], 1)
            self.assertEqual(study.audit(self.root), result)
            self.assertTrue((self.root / 'audit.json').exists())
            result = study.run(self.root, limit=2)
            self.assertFalse((self.root / 'audit.json').exists())
            suite = result['suites'][self.plan['slots'][0]['suite']]
            self.assertEqual(suite['matched'], 1)
            self.assertEqual(sum(p['passed'] for p in suite['products'].values()), 2)
            self.assertEqual(study.audit(self.root), result)

    def test_stops_on_provider_outage_preserving_all_costs(self):
        rate = submission()
        rate['api'].update(failure='rate', reason='http_429')
        with patch.object(study, 'load_key', return_value='fixture'), \
             patch.object(study, 'trial', return_value=rate):
            result = study.run(self.root)
            self.assertEqual((result['valid'], result['infra'], result['totals']['input']), (0, 3, 9))
            self.assertEqual(study.audit(self.root), result)

    def test_exhausted_account_pauses_without_burning_remaining_slots(self):
        quota = submission()
        quota['api'].update(failure='quota', reason='http_402')
        with patch.object(study, 'load_key', return_value='fixture'), \
             patch.object(study, 'trial', return_value=quota):
            result = study.run(self.root)
        self.assertEqual((result['valid'], result['infra']), (0, 1))
        self.assertEqual(study.audit(self.root), result)

    def test_scoring_replays_with_the_planned_hash_seed_in_a_clean_environment(self):
        view = submission()
        view['files']['solution.py'] = 'import sys, os\nanswer = (sys.flags.safe_path, sys.flags.no_site, sys.flags.no_user_site, hash("alphabet"))'
        import subprocess, sys
        env = dict(study.os.environ, PYTHONHASHSEED='42')
        expected = int(subprocess.check_output([sys.executable, '-B', '-P', '-s', '-S', '-c',
                                                'print(hash("alphabet"))'], env=env))
        checks = f'from solution import answer\nassert answer == (True,1,1,{expected})'
        for _ in range(2):
            self.assertEqual(study._judge(view, checks), ('pass', ''))
        self.assertEqual(self.plan['score_hash_seed'], 42)

    def test_tampering_with_published_result_fails_replay(self):
        with patch.object(study, 'load_key', return_value='fixture'), \
             patch.object(study, 'trial', return_value=submission()):
            study.run(self.root, limit=1)
        path = self.root / 'summary.json'
        altered = json.loads(path.read_bytes())
        altered['lead'] = True
        path.write_text(json.dumps(altered), encoding='utf-8')
        with self.assertRaises(ValueError):
            study.audit(self.root)
