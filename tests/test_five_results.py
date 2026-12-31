"""Independent arithmetic and coverage checks with fictional measurements on real schedules."""

from copy import deepcopy
from fractions import Fraction
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from tools import five_protocol as protocol, five_results as calc, panel_data, panel_stats


def fixture(plans, omit=frozenset()):
    ledgers = {}
    for name, plan in plans.items():
        options = list(panel_data.CLIENTS)
        seen = set()
        trials, grades, accepted = [], {}, {}
        for index, q in enumerate(plan['questions']):
            task = q['id']
            group = protocol.category(q)
            for client in options:
                if (name, index, client) in omit:
                    continue
                key = task + '.' + client
                # One short and one long source keep pooled and equal-source means distinct.
                value = int(group == 'bbeh' if client == 'rivet' else index % 2 == 0)
                local = client == 'rivet' and group == 'bbeh'
                usage = dict.fromkeys(panel_data.FIELDS, 0)
                amount = 0 if local else (160_000 if group == 'plan' else 40_000)
                usage.update(calls=int(not local), quarter_micro_usd=amount)
                row = dict(key=key, status='score', utc='2026-12-28T00:00:00+00:00',
                           timeout=False, seconds=(2 if local else 25), usage=usage)
                trials.append(row)
                accepted[key] = row
                grades[key] = dict(result=dict(passed=bool(value), points=value))
                seen.add(task)
        total, actual = len(plan['slots']), len(trials)
        status = dict(complete=total == actual, accepted=actual, attempts=actual, scored=actual,
                      matched_tasks=sum(all(t+'.'+c in grades for c in options) for t in seen),
                      planned=total, estimated_usd=sum(t['usage']['quarter_micro_usd'] for t in trials)/4e6,
                      exhausted=0, remaining_grader_requests=0, infra=0)
        ledgers[name] = panel_data.Panel(plan, status, trials, [], accepted, grades, 'a'*64)
    return ledgers


class FiveResults(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plans = protocol.load()

    def setUp(self):
        self.enterContext(patch.object(panel_stats, 'RESAMPLES', 200))

    def test_weight_each_release_once_and_keep_all_four_pairings(self):
        view = calc.assemble(self.plans, fixture(self.plans))
        self.assertEqual((view['matched'], view['complete'], view['closed']), (166, True, True))
        self.assertEqual(list(view['suites']), list(protocol.SIZES))
        self.assertEqual([q['matched'] for q in view['suites'].values()], [46, 50, 20, 20, 30])
        self.assertEqual(len(view['contrasts']), 4)
        ours = view['results']['rivet']
        self.assertEqual(ours['macro']['accuracy'], 20)
        self.assertEqual(ours['macro']['bounds'], [20,20])
        self.assertAlmostEqual(ours['macro']['mean_seconds'], (2+4*25)/5)
        self.assertAlmostEqual(ours['macro']['mean_usd'], (.04+3*.01)/5)
        self.assertAlmostEqual(ours['pooled']['accuracy'], 4600/166)
        self.assertAlmostEqual(ours['pooled']['per_solution'], (.04*30+.01*90)/46)
        self.assertEqual(ours['pooled']['local_correct'], 46)
        self.assertEqual(ours['pooled']['median_seconds'], 25)
        self.assertEqual(ours['pooled']['calls'], 120)
        self.assertEqual(set(view['versions']), set(panel_data.CLIENTS) - {'rivet'})
        for pair in view['contrasts'].values():
            self.assertEqual((pair['wins'], pair['ties'], pair['losses']), (23,83,60))
            self.assertAlmostEqual(pair['delta'], -30)
            self.assertAlmostEqual(pair['omitting']['bbeh'], -50)
            self.assertAlmostEqual(pair['ratio']['accuracy'], .4)
            self.assertAlmostEqual(pair['ratio']['mean_seconds'], 25/20.4)
            self.assertAlmostEqual(pair['ratio']['mean_usd'], 8/7)
            self.assertIsNotNone(pair['interval95'])
            self.assertLessEqual(pair['exact_p'],pair['holm_p'])

    def test_one_missing_grade_removes_time_cost_and_points_from_every_client(self):
        ledgers = fixture(self.plans, {('field',0,'pi')})
        row = ledgers['field'].trials[0]
        row['seconds'] = 250
        row['usage']['quarter_micro_usd'] = 40_000_000
        ledgers['field'].status['estimated_usd'] = round(ledgers['field'].status['estimated_usd']+10, 6)
        view = calc.assemble(self.plans, ledgers)
        self.assertEqual((view['matched'], view['complete'], view['closed']), (165, False, False))
        self.assertEqual(view['results']['rivet']['pooled']['mean_usd'], 2.10/165)
        self.assertEqual(view['results']['rivet']['pooled']['correct'], 45)
        self.assertEqual(view['results']['rivet']['pooled']['observed_correct'], 46)
        self.assertEqual(view['results']['rivet']['macro']['bounds'], [20,20])
        lo, hi = view['results']['pi']['macro']['bounds']
        self.assertAlmostEqual(hi-lo, 20/46)
        self.assertAlmostEqual(view['results']['rivet']['macro']['mean_seconds'], 20.4)
        self.assertTrue(all(p['holm_p'] is p['interval95'] is p['exact_p'] is None for p in view['contrasts'].values()))
        ledgers['field'].status['exhausted'] = 1
        self.assertTrue(calc.assemble(self.plans, ledgers)['closed'])

    def test_absent_suite_blocks_headline_and_keeps_the_row(self):
        ledgers = fixture(self.plans)
        ledgers['plan'] = None
        view = calc.assemble(self.plans, ledgers)
        self.assertEqual((view['matched'], view['planned']), (136,166))
        self.assertEqual(view['suites']['plan']['matched'], 0)
        self.assertEqual(view['results']['rivet']['macro']['bounds'], [20,40])
        self.assertIsNone(view['results']['rivet']['macro']['accuracy'])
        self.assertIsNone(view['contrasts']['freehand']['ratio']['accuracy'])
        self.assertIsNone(view['contrasts']['freehand']['delta'])
        self.assertAlmostEqual(view['contrasts']['freehand']['omitting']['plan'], -25)

    def test_zeroes_are_not_missing_and_missing_usage_does_not_change_grades(self):
        ledgers = fixture(self.plans)
        for ledger in ledgers.values():
            for key, value in ledger.grades.items():
                if key.endswith('.freehand'):
                    value['result'] = dict(points=0, passed=False)
        row = next(t for t in ledgers['logic'].trials if t['key'].endswith('.freehand'))
        row['usage']['missing_usage'] = 1
        row.update(status='budget', timeout=True)
        view = calc.assemble(self.plans, ledgers)
        data = view['results']['freehand']
        self.assertEqual(data['macro']['accuracy'], 0)
        self.assertEqual(data['macro']['bounds'], [0, 0])
        self.assertEqual(data['pooled']['missing_usage'], 1)
        self.assertEqual(data['pooled']['timeouts'], 1)
        self.assertIsNone(data['pooled']['per_solution'])
        pair = view['contrasts']['freehand']
        self.assertIsNone(pair['ratio']['accuracy'])
        self.assertIsNone(pair['ratio']['per_solution'])
        self.assertEqual(pair['exact_p'], 2 / 2**46)
        self.assertEqual(pair['delta'], 20)

    def test_cross_check_weighted_estimates_and_paired_counts_with_rational_arithmetic(self):
        rng = Random(817)
        ledgers = fixture(self.plans, {('trace', 3, 'pi'), ('plan', 9, 'opencode'), ('field', 11, 'rivet')})
        records = {suite: [] for suite in protocol.SIZES}
        for ledger in ledgers.values():
            for q in ledger.plan['questions']:
                answers = {}
                for client in panel_data.CLIENTS:
                    key = q['id'] + '.' + client
                    if key in ledger.grades:
                        val = rng.randrange(2)
                        ledger.grades[key]['result'] = dict(points=val, passed=bool(val))
                        answers[client] = val
                if len(answers) == 5:
                    records[q.get('stratum') if q['suite'] == 'trace' else q['suite']].append(answers)
        view = calc.assemble(self.plans, ledgers)
        self.assertEqual(view['matched'], 163)
        for c, row in view['results'].items():
            expected = sum(Fraction(20 * sum(t[c] for t in group), len(group)) for group in records.values())
            self.assertAlmostEqual(row['macro']['accuracy'], float(expected))
            if c == 'rivet':
                continue
            wins = sum(t['rivet'] > t[c] for group in records.values() for t in group)
            losses = sum(t['rivet'] < t[c] for group in records.values() for t in group)
            self.assertEqual(view['contrasts'][c]['wins'], wins)
            self.assertEqual(view['contrasts'][c]['losses'], losses)

    def test_rejects_inconsistent_rows_even_if_summaries_have_not_changed(self):
        for error in ('orphan', 'negative', 'infinite', 'nan', 'negative_cost', 'invalid_usage',
                      'infra', 'wrong_task', 'duplicate', 'timestamp'):
            ledger_map = fixture(self.plans)
            ledger = ledger_map['logic']
            row = ledger.trials[0]
            if error == 'orphan':
                ledger.accepted.pop(row['key'])
            elif error in {'negative', 'infinite', 'nan'}:
                row['seconds'] = {'negative': -1, 'infinite': float('inf'), 'nan': float('nan')}[error]
            elif error == 'negative_cost':
                ledger.trials[1]['usage']['quarter_micro_usd'] += row['usage']['quarter_micro_usd'] + 1
                row['usage']['quarter_micro_usd'] = -1
            elif error == 'invalid_usage':
                row['usage']['missing_usage'] = 2
            elif error == 'infra':
                ledger.status['infra'] += 1
            elif error == 'wrong_task':
                row['key'] = 'different.rivet'
            elif error == 'duplicate':
                ledger.trials[1] = row.copy()
            else:
                row['utc'] = '2026-12-26T12:00:00'
            with self.subTest(error=error), self.assertRaises(ValueError):
                calc.assemble(self.plans, ledger_map)

    def test_rejects_replaced_plan_missing_or_inconsistent_data(self):
        for error in ('plan','status','grade','cost'):
            ledgers = fixture(deepcopy(self.plans))
            ledger = ledgers['trace']
            if error == 'plan':
                ledger.plan['slots'].reverse()
            elif error == 'status':
                ledger.status['matched_tasks'] -= 1
            elif error == 'grade':
                next(iter(ledger.grades.values()))['result']['points'] = True
            else:
                ledger.status['estimated_usd'] += .001
            with self.subTest(error=error), self.assertRaises(ValueError):
                calc.assemble(self.plans, ledgers)

    def test_real_bbeh_recount_digest_and_missing_files(self):
        with TemporaryDirectory() as tmp, patch.object(protocol,'load',return_value=self.plans):
            folder = Path(tmp)/'benchmarks/015/field'
            folder.mkdir(parents=True)
            src = protocol.ROOT / 'benchmarks/015/field'
            for p in src.iterdir():
                (folder/p.name).write_bytes(p.read_bytes())
            with self.assertRaisesRegex(ValueError, 'Missing public ledger'):
                calc.read(Path(tmp))
            view = calc.read(Path(tmp), partial=True)
            self.assertEqual(view['matched'],46)
            self.assertEqual([r['pooled']['correct'] for r in view['results'].values()], [37,22,22,17,21])
            self.assertAlmostEqual(view['cost_usd'], 6.4098665)
            self.assertEqual(view['contrasts']['freehand']['omitting']['bbeh'], None)
            with self.assertRaisesRegex(ValueError, 'digest'):
                calc.read(Path(tmp), partial=True, expected='0'*64)
            (folder/'scores.jsonl').unlink()
            with self.assertRaisesRegex(ValueError, 'export contents'):
                calc.read(Path(tmp), partial=True)
