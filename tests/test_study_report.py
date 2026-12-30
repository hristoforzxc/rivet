"""Exercise the display layer with small fictional ledgers, without network or credentials."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from tools import panel_data, reasoning_field, reasoning_pair, transfer_pair, study_report as report
from tools import study_chart as chart


def ledger(name, *, partial=False, empty=False):
    module = report.STUDIES[name]
    products = module.CLIENTS
    suites = tuple(transfer_pair.split.COUNTS) if name == 'transfer' else (name if name in report.NEW_STUDIES else 'bbeh',)
    questions, trials, grades = [], [], {}
    for suite in suites:
        for index in range(4):
            task = f'{suite}-{index}'
            stratum = f'{2 + index // 2}*{2 + index % 2}' if name == 'logic' else 'arithmetic'
            if name == 'trace':
                stratum = ('crux', 'execution')[index % 2]
            elif name == 'plan':
                stratum = ('calendar_scheduling', 'meeting_planning', 'trip_planning')[index % 3]
            questions.append(dict(id=task, suite=suite, stratum=stratum))
            for i, client in enumerate(products):
                if (partial and index == 3 or empty) and i == len(products)-1:
                    continue
                key = f'{task}.{client}'
                local = name in report.FIVE_CLIENTS and client == 'rivet' and index < 2
                usage = dict.fromkeys(panel_data.FIELDS, 0)
                usage.update(calls=int(not local), quarter_micro_usd=0 if local else (i+1)*40_000)
                trials.append(dict(key=key, status='score', seconds=.2 if local else 10+i, usage=usage,
                                   utc='2026-12-28T00:00:00+00:00', timeout=False))
                correct = index in ({0, 1, 2} if not i else {1, 3})
                result = dict(passed=correct, points=int(correct))
                if suite == 'aa':
                    result.update(grade='A' if correct else 'B', points=1 if correct else -1)
                grades[key] = dict(result=result)
    plan = dict(id='7'*64, engine='e'*64, clients={k: dict(version='1.0.0') for k in products},
                model='fixture', suites={k: 4 for k in suites}, questions=questions)
    total = len(questions)*len(products)
    status = dict(complete=len(trials) == total, accepted=len(trials), attempts=len(trials),
                  matched_tasks=(0 if empty else 3 if partial else 4)*len(suites), planned=total,
                  scored=len(grades), estimated_usd=sum(r['usage']['quarter_micro_usd'] for r in trials)/4e6,
                  exhausted=0, exhausted_grades=0, remaining_grader_requests=0, infra=0,
                  agent_usage=panel_data._total(trials), judge_usage=panel_data._total([]))
    return panel_data.Panel(plan, status, trials, [], {r['key']: r for r in trials}, grades, 'b'*64)


class StudyReports(TestCase):
    def test_planning_reserve_uses_three_suites_and_the_correct_version(self):
        for partial in (False, True):
            view = report.analyze('plan', ledger('plan', partial=partial))
            self.assertEqual(view['stats']['matched'], 4 - partial)
            self.assertEqual(view['sizes']['calendar_scheduling']['matched'], 2 - partial)
            self.assertEqual(view['sizes']['trip_planning']['correct']['rivet'], 1)
            self.assertEqual(len(view['contrasts']), 4)
            self.assertEqual(all(r['holm'] is not None for r in view['contrasts']), not partial)
            page = report.markdown(view)
            for item in ['Calendar Scheduling', 'Meeting Planning', 'Trip Planning', 'images/017/plan.png',
                         '../benchmarks/017/field-plan.json', 'tools.plan_field freeze', 'tree/v0.17.0',
                         'planning-protocol.md#как-повторить-без-ключа', '../plan-data']:
                self.assertIn(item, page)
            html = chart.document(view).split('</style>')[-1]
            for item in ['Natural Plan', 'Без модели', 'Календари, встречи и поездки']:
                self.assertIn(item, html)
            for item in ['BBEH', '0.16.0', 'CRUXEval-O', 'Parquet']:
                self.assertNotIn(item, page + html)

    def test_exact_prespecified_five_client_schedule_is_required(self):
        for name, filename in report.TRIAL_FILES.items():
            with self.subTest(study=name):
                module = report.STUDIES[name]
                self.assertTrue((module.trial.DATA / filename).is_file())
                with patch.object(module, 'read_public', return_value=ledger(name)):
                    with self.assertRaisesRegex(ValueError, 'predeclared'):
                        report.read(name, Path('unused'))

    def test_grid_breakdown_rebuilds_every_client_from_common_tasks(self):
        panel = ledger('logic', partial=True)
        view = report.analyze('logic', panel)
        self.assertEqual(view['stats']['matched'], 3)
        self.assertEqual(view['metrics']['rivet']['offline'], 2)
        self.assertEqual(len(view['contrasts']), 4)
        self.assertIsNone(view['drop_category'])
        self.assertIsNone(view['contrasts'][0]['p'])
        self.assertEqual(view['sizes']['2*2']['correct']['rivet'], 1)
        self.assertEqual(view['sizes']['3*3']['matched'], 0)
        self.assertEqual(view['sizes']['3*3']['planned'], 1)
        self.assertEqual(sum(s['matched'] for s in view['sizes'].values()), 3)
        page = report.markdown(view)
        figure = chart.document(view).split('</style>')[-1]
        for content in (page, figure):
            self.assertIn('ZebraLogic', content)
            self.assertNotIn('BBEH', content)
            self.assertIn('Промежуточно', content)
        self.assertIn('images/016/logic.png', page)
        self.assertIn('../benchmarks/016/logic/', page)
        self.assertIn('3 × 3 | 0/1 | — | — | — | — | —', page)
        self.assertIn('Без модели', figure)
        self.assertIn('Таблицы', figure)

    def test_grid_zero_cost_is_valid_and_does_not_imply_infinite_speedup(self):
        panel = ledger('logic')
        for row in panel.trials:
            if row['key'].endswith('.rivet'):
                row['usage'].update(calls=0, quarter_micro_usd=0)
                row['seconds'] = 0
        view = report.analyze('logic', panel)
        self.assertEqual(view['metrics']['rivet']['cost_per_correct'], 0)
        self.assertEqual(view['ratios']['accuracy'], 1.5)
        for k in ('median_time', 'cost_per_correct', 'calls'):
            self.assertIsNone(view['ratios'][k])
        self.assertIn('0,00000', report.markdown(view))
        self.assertIn('>0,00</strong>', chart.document(view))
        self.assertTrue(all(c['holm'] is not None for c in view['contrasts']))

    def test_leave_one_category_out_uses_only_matched_pairs(self):
        sample = ledger('paired')
        for i, q in enumerate(sample.plan['questions']):
            q['stratum'] = 'spatial' if i < 2 else 'time'
        view = report.analyze('paired', sample)
        # The two groups have score differences of (+1, 0) and (+1, -1).
        self.assertEqual(view['drop_category'], {'groups': 2, 'min': 0.0, 'max': 50.0})
        self.assertIn('0,0 … +50,0', report.markdown(view))
        self.assertAlmostEqual(view['metrics']['rivet']['mean_seconds'], 10)
        self.assertIsNone(report.analyze('paired', ledger('paired', partial=True))['drop_category'])
        self.assertIsNone(report.analyze('paired', ledger('paired'))['drop_category'])
        self.assertIsNone(report.analyze('transfer', ledger('transfer'))['drop_category'])

    def test_plot_reports_cost_per_success_not_per_call(self):
        view = report.analyze('field', ledger('field'))
        html = chart.document(view).split('</style>')[-1]
        self.assertIn('Цена решения', html)
        self.assertIn('>0,67</strong>', html)  # Two cents over three successes.
        self.assertIn('>4,00</strong>', html)
        self.assertIn('Вызовы', html)
        self.assertIn('5,10', html)
        self.assertIn('5,10', report.markdown(view))

    def test_disjoint_quality_cost_and_latency_ratios(self):
        data = ledger('field')
        view = report.analyze('field', data)
        self.assertEqual(view['stats'], reasoning_field.summary(data))
        rivet = view['metrics']['rivet']
        self.assertEqual((rivet['correct'], rivet['offline'], rivet['local_correct']), (3, 2, 2))
        self.assertAlmostEqual(rivet['cost_per_correct'], .02 / 3)
        self.assertAlmostEqual(rivet['median_seconds'], 5.1)
        self.assertEqual(rivet['calls'], 2)
        self.assertEqual(view['ratios']['accuracy'], 1.5)
        self.assertEqual(view['ratios']['calls'], 2)
        self.assertAlmostEqual(view['ratios']['cost_per_correct'], 6)
        self.assertAlmostEqual(view['ratios']['median_time'], 11 / 5.1)
        page = chart.document(view)
        for text in ['BBEH', 'FreeHand', '75,0', '50,0', '5,10', '11,00']:
            self.assertIn(text, page)
        self.assertNotIn('Промежуточно', page)
        self.assertIn('Холм', report.markdown(view))

    def test_partial_studies_drop_unmatched_rows_for_every_metric(self):
        for name in report.STUDIES:
            with self.subTest(study=name):
                panel = ledger(name, partial=True)
                for r in panel.trials:
                    if '-3.' in r['key']:
                        r['usage']['quarter_micro_usd'] = 1_000_000
                        r['seconds'] = 98
                view = report.analyze(name, panel)
                count = 18 if name == 'transfer' else 3
                self.assertEqual(view['stats']['matched'], count)
                self.assertAlmostEqual(view['metrics']['freehand']['usd'], count * .02)
                self.assertIn('Промежуточно', chart.document(view))
                self.assertIn('Промежуточно', report.markdown(view))
                self.assertTrue(all(r['p'] is None and r['holm'] is None for r in view['contrasts']))
                with self.assertRaisesRegex(ValueError, 'common'):
                    report.analyze(name, ledger(name, empty=True))

    def test_exhausted_missing_attempts_are_distinct_from_an_active_study(self):
        for name in report.STUDIES:
            with self.subTest(study=name):
                panel = ledger(name, partial=True)
                panel.status['exhausted'] = panel.status['planned'] - panel.status['accepted']
                view = report.analyze(name, panel)
                for doc in (report.markdown(view), chart.document(view)):
                    self.assertIn('Сбор завершён с пропусками', doc)
                self.assertIn('Выборка неполная', report.markdown(view))
                self.assertTrue(all(r['p'] is None and r['holm'] is None for r in view['contrasts']))

    def test_transfer_signed_index_stays_separate(self):
        panel = ledger('transfer')
        for k, g in panel.grades.items():
            if k.startswith('aa-') and k.endswith('.freehand'):
                g['result'].update(grade='B', points=-1, passed=False)
        with patch.dict(transfer_pair.split.COUNTS, panel.plan['suites'], clear=True):
            view = report.analyze('transfer', panel)
        self.assertEqual(view['metrics']['rivet']['correct'], 15)
        self.assertEqual(view['metrics']['rivet']['binary'], 20)
        self.assertEqual(view['metrics']['rivet']['calls'], 24)
        self.assertAlmostEqual(view['metrics']['rivet']['cost_per_correct'], .20/15)
        self.assertEqual(view['stats']['products']['rivet']['macro'], 75)
        self.assertEqual(view['ratios']['accuracy'], 1.5)
        self.assertEqual(len(view['contrasts']), 5)
        self.assertIn('−100,0', chart.document(view))
        self.assertIn('−100,0', report.markdown(view))
        self.assertIn('AA-Omniscience', report.markdown(view))

    def test_zero_success_and_missing_usage_cannot_make_infinite_claims(self):
        panel = ledger('paired')
        for k, g in panel.grades.items():
            if k.endswith('.freehand'):
                g['result'].update(points=0, passed=False)
        panel.trials[0]['usage']['missing_usage'] = 1
        view = report.analyze('paired', panel)
        self.assertEqual(view['stats'], reasoning_pair.summary(panel))
        self.assertIsNone(view['ratios']['accuracy'])
        self.assertIsNone(view['ratios']['cost_per_correct'])
        self.assertIn('—', report.markdown(view))
        self.assertIn('нет данных о токенах', report.markdown(view))
        self.assertNotIn('Infinity', chart.document(view))
        self.assertNotIn('nan', chart.document(view))
        self.assertNotIn('Цена решения', chart.document(view))
        self.assertIn('Цена задачи', chart.document(view))

    def test_wrong_trial_or_protocol_is_not_a_public_result(self):
        panel = ledger('paired')
        with patch.object(reasoning_pair, 'read_public', return_value=panel):
            with self.assertRaisesRegex(ValueError, 'protocol'):
                report.read('paired', Path('unused'))
        plans = report.protocols()
        self.assertEqual([plans['studies'][s]['slots'] for s in ('paired', 'field', 'transfer')], [92, 230, 152])
        self.assertEqual(sum(p['slots'] for p in plans['studies'].values()), 474)

    def test_provenance_includes_source_layout_and_png(self):
        view = report.analyze('field', ledger('field'))
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            png = (chart.ASSETS / 'bbeh-local.png').read_bytes()
            path = directory / 'field.png'
            path.write_bytes(png)
            before = chart.source(view, directory)
            changed = deepcopy(view)
            changed['stats']['manifest'] = 'c'*64
            self.assertNotEqual(chart.source(changed, directory), before)
            with patch.object(chart, 'STYLE', chart.STYLE + ' /*changed*/'):
                self.assertNotEqual(chart.source(view, directory), before)
            path.write_bytes(png[:-2])
            with self.assertRaisesRegex(ValueError, 'PNG'):
                chart.source(view, directory)
