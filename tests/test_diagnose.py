from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import unittest
from unittest.mock import patch

from tools import diagnose, paired


class DiagnoseTests(unittest.TestCase):
    def setUp(self):
        self.triples, self.attempts = {}, {}

    def add(self, task, repeat, check, status, reason='', winners=(), attempt=1, events=None):
        suite = task.split('-')[0]
        self.triples[task, suite, repeat] = dict(
            rivet=dict(status=status, reason=reason),
            **{p: dict(status='pass' if p in winners else 'fail') for p in paired.PEERS})
        path = Path(f'{task}-{repeat}-rivet.{attempt:05}.json')
        self.attempts[path] = dict(client=dict(verification=check), files={'solution.py': 'PRIVATE'})
        if events is not None:
            self.attempts[path]['client']['events'] = events

    def report(self):
        result = dict(id='abc', kind='pilot', suites={'workshop': dict(planned=5), 'mbpp': dict(planned=1)})
        out = io.StringIO()
        with (patch.object(paired, 'verify', return_value=(result, self.triples)),
              patch.object(Path, 'glob', return_value=reversed(self.attempts)),
              patch.object(paired, '_read', side_effect=self.attempts.__getitem__), redirect_stdout(out)):
            self.assertEqual(diagnose.main(['example']), 0)
        self.assertNotIn('PRIVATE', out.getvalue())
        return out.getvalue()

    def test_mismatches_use_final_matched_attempt_and_exclude_limits(self):
        self.attempts[Path('workshop-a-1-rivet.00001.json')] = dict(client=dict(verification='failed'))
        self.attempts[Path('workshop-unmatched-1-rivet.00001.json')] = {}
        self.add('workshop-a', 1, 'passed', 'fail', 'AssertionError at test line 7', attempt=2)
        self.add('workshop-b', 1, 'failed', 'pass')
        self.add('workshop-c', 1, 'passed', 'budget', 'deadline')
        self.add('workshop-d', 1, 'stale', 'pass')
        self.add('mbpp-2', 1, None, 'pass')
        workshop, _, mbpp = self.report().partition('mbpp ·')
        for text in ('4/5', 'прошли, судья отклонил: 1', 'не прошли, судья принял: 1',
                     'workshop-b#1', 'stale: 1', 'лимит: 1', 'deadline', 'AssertionError at test line 7'):
            self.assertIn(text, workshop)
        self.assertIn('нет статуса: 1', mbpp)
        self.assertIn('не прошли, судья принял: 0', mbpp)

    def test_probe_coverage_uses_only_final_matched_attempts_with_split_events(self):
        self.add('workshop-a', 1, 'failed', 'infra', events=dict(check=7, check_failed=7))
        self.add('workshop-a', 1, 'passed', 'pass', attempt=2,
                 events=dict(check=3, check_passed=3, replay=1, observe=8, PRIVATE=17, attempts=42))
        self.add('workshop-b', 1, 'passed', 'pass', events=dict(check=5))  # Legacy, including replay.
        self.add('mbpp-2', 1, 'passed', 'pass', events=dict(check=2, observe=1))
        workshop, _, mbpp = self.report().partition('mbpp ·')
        self.assertIn('Запуски проверок (охват попыток: 1/2): 3, из них автоповторов: 1', workshop)
        self.assertIn('успехов: 3, регрессий: 0, других ошибок: 0', workshop)
        self.assertIn('попыток с итогом passed после ошибки: 0', workshop)
        self.assertIn('Проверки Rivet: passed: 1', mbpp)
        self.assertNotIn('Запуски проверок', mbpp)

    def test_failed_only_probes_are_measured_separately_for_each_suite(self):
        self.add('workshop-a', 1, 'passed', 'pass', events=dict(check=2, check_passed=2))
        self.add('mbpp-2', 1, 'failed', 'pass', events=dict(check=1, check_failed=1))
        workshop, _, mbpp = self.report().partition('mbpp ·')
        self.assertIn('успехов: 2, регрессий: 0, других ошибок: 0', workshop)
        self.assertIn('Запуски проверок (охват попыток: 1/1): 1, из них автоповторов: 0', mbpp)
        self.assertIn('успехов: 0, регрессий: 0, других ошибок: 1', mbpp)

    def test_review_events_have_separate_coverage_on_final_matched_attempts(self):
        self.add('workshop-a', 1, '', 'infra', events=dict(consumer=8, direct_review=7))
        self.add('workshop-a', 1, 'not_run', 'pass', attempt=2, events=dict(consumer=1, probe_skipped=1))
        self.add('workshop-a', 2, 'passed', 'pass', events=dict(direct_review=2, check=1, check_passed=1))
        self.add('workshop-b', 1, 'failed', 'fail', 'exit',
                 events=dict(challenge=1, probe_skipped=1, regression_review=1, check=3, check_passed=1, regression=2))
        self.add('workshop-c', 1, None, 'pass', events={})
        self.attempts[Path('workshop-unmatched-1-rivet.00001.json')] = dict(client=dict(events=dict(probe_skipped=9)))
        self.add('mbpp-2', 1, '', 'budget', 'deadline', events=dict(consumer=1))
        workshop, _, mbpp = self.report().partition('mbpp ·')
        for text in ('запросов примера API: 1 (1/4)', 'запросов теста: 1 (1/4)', 'явных пропусков: 2 (2/4)',
                     'прямых ревью: 2 (1/4)', 'разборов регрессий: 1 (1/4)'):
            self.assertIn(text, workshop)
        self.assertIn('Запуски проверок (охват попыток: 2/4): 4', workshop)
        self.assertIn('успехов: 2, регрессий: 2, других ошибок: 0', workshop)
        self.assertIn('попыток с итогом passed после ошибки: 0', workshop)
        self.assertIn('запросов примера API: 1 (1/1)', mbpp)
        self.assertNotIn('явных пропусков', mbpp)
        self.assertNotIn('Запуски проверок', mbpp)
        self.assertIn('Проверки Rivet: нет статуса: 1', mbpp)

    def test_review_counts_keep_explicit_zero_and_ignore_invalid_fields_individually(self):
        self.add('workshop-a', 1, 'not_run', 'pass', events=dict(probe_skipped=0, direct_review=True))
        self.add('workshop-b', 1, 'not_run', 'pass', events=dict(probe_skipped=False, regression_review=-1))
        self.add('workshop-c', 1, 'not_run', 'pass', events=dict(consumer='PRIVATE', challenge=1.0))
        self.add('workshop-d', 1, 'not_run', 'pass', events=['PRIVATE'])
        out = self.report()
        self.assertIn('События ревью (охват попыток): явных пропусков: 0 (1/4)\n', out)
        self.assertNotIn('Запуски проверок', out)

    def test_legacy_events_do_not_imply_review_counts(self):
        self.add('workshop-a', 1, '', 'client', 'missing_evidence', events={})
        self.add('workshop-b', 1, 'passed', 'pass')
        self.add('workshop-c', 1, 'failed', 'fail', 'exit', events=dict(review=1, observe=1, regression=1))
        self.assertNotIn('События ревью', self.report())

    def test_recovery_counts_attempts_by_final_verification_not_judge_or_any_pass(self):
        self.add('workshop-a', 1, 'passed', 'fail', 'exit', events=dict(check=3, check_failed=2, check_passed=1))
        self.add('workshop-a', 2, 'passed', 'pass', events=dict(check=3, check_passed=2, regression=1))
        self.add('workshop-b', 1, 'failed', 'pass', events=dict(check=3, check_passed=2, regression=1, replay=1))
        self.add('workshop-c', 1, 'stale', 'pass', events=dict(check=2, check_failed=1, check_passed=1))
        out = self.report()
        self.assertEqual(out.count('Запуски проверок'), 1)
        self.assertIn('Запуски проверок (охват попыток: 4/4): 11, из них автоповторов: 1', out)
        self.assertIn('успехов: 6, регрессий: 2, других ошибок: 3', out)
        self.assertIn('попыток с итогом passed после ошибки: 2', out)

    def test_incomplete_or_malformed_events_leave_status_report_intact(self):
        for events in (['PRIVATE'], {}, dict(observe=1), dict(check=0, check_passed=0),
                       dict(check_passed=1), dict(check=2, check_passed=1),
                       dict(check=1, check_passed=1, regression=1), dict(check=1, check_passed=1, replay=2),
                       dict(check=True, check_passed=1), dict(check=1, check_passed=1.0),
                       dict(check=1, check_passed=2, check_failed=-1), dict(check=1, check_failed='PRIVATE'),
                       dict(check=1, check_passed=1, replay=-1)):
            with self.subTest(events=events):
                self.add('workshop-a', 1, 'passed', 'pass', events=events)
                out = self.report()
                self.assertIn('Проверки Rivet: passed: 1', out)
                self.assertNotIn('Запуски проверок', out)

    def test_impossible_histories_stay_in_denominator_but_not_probe_totals(self):
        self.add('workshop-a', 1, 'passed', 'pass', events=dict(check=2, check_failed=1, check_passed=1))
        for state, events in (
                ('passed', dict(check=1, check_failed=1)),
                ('failed', dict(check=1, check_passed=1)),
                ('failed', dict(check=1, regression=1)),
                ('passed', dict(check=2, check_passed=1, regression=1)),
                ('passed', dict(check=2, check_passed=2, replay=2)),
                ('passed', dict(check=3, check_passed=3, replay=2)),
                ('passed', dict(check=4, check_passed=3, check_failed=1, replay=2)),
                ('failed', dict(check=3, check_passed=1, check_failed=1, regression=1, replay=1)),
                ('failed', dict(check=3, check_failed=3, replay=1)),
                ('passed', dict(check=3, check_failed=2, check_passed=1, replay=1)),
                ('passed', dict(check=3, check_passed=2, regression=1, replay=1)),
                ('not_run', dict(check=1, check_passed=1)),
                ('disabled', dict(check=1, check_failed=1))):
            with self.subTest(state=state, events=events):
                self.add('workshop-b', 1, state, 'pass', events=events)
                out = self.report()
                self.assertIn('Запуски проверок (охват попыток: 1/2): 2, из них автоповторов: 0', out)
                self.assertIn('попыток с итогом passed после ошибки: 1', out)

    def test_repeated_regressions_can_share_one_prior_pass(self):
        self.add('workshop-a', 1, 'failed', 'pass', events=dict(check=3, check_passed=1, regression=2))
        self.add('workshop-b', 1, 'passed', 'pass', events=dict(check=4, check_passed=3, regression=1, replay=1))
        out = self.report()
        self.assertIn('Запуски проверок (охват попыток: 2/2): 7, из них автоповторов: 1', out)
        self.assertIn('успехов: 4, регрессий: 3, других ошибок: 0', out)
        self.assertIn('попыток с итогом passed после ошибки: 1', out)

    def test_one_successful_direct_check_can_trigger_multiple_failed_replays(self):
        self.add('workshop-a', 1, 'failed', 'pass', events=dict(check=5, check_passed=1, check_failed=4, replay=2))
        self.assertIn('Запуски проверок (охват попыток: 1/1): 5, из них автоповторов: 2', self.report())

    def test_priority_groups_repeats_and_counts_each_winning_peer(self):
        self.add('workshop-a', 1, '', 'client', 'missing_evidence', ['opencode'])
        self.add('workshop-z', 1, 'failed', 'fail', 'TypeError', paired.PEERS)
        self.add('workshop-z', 2, '', 'budget', 'call_limit', ['freehand'])
        self.add('workshop-c', 1, 'not_run', 'fail', 'exit')
        out = self.report()
        self.assertIn('workshop-z', out)
        self.assertIn('workshop-a', out)
        self.assertLess(out.index('workshop-z'), out.index('workshop-a'))
        row, = (line for line in out.splitlines() if 'workshop-z' in line)
        for text in ('OpenCode: 1', 'FreeHand: 2', '#1', '#2', 'TypeError', 'call_limit'):
            self.assertIn(text, row)
        self.assertNotIn('workshop-c', out)

    def test_invalid_audit_stops_diagnosis(self):
        out, err = io.StringIO(), io.StringIO()
        with (patch.object(paired, 'verify', side_effect=ValueError('PRIVATE')),
              redirect_stdout(out), redirect_stderr(err)):
            self.assertEqual(diagnose.main(['example']), 1)
        self.assertEqual(out.getvalue(), '')
        self.assertNotIn('PRIVATE', err.getvalue())
