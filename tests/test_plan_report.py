"""Cross-check the two Natural Plan grading criteria on invented predictions."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from bench import study
from tools import plan_report as report, plan_split as split, plan_trial as trial


class PlanningReport(TestCase):
    def setUp(self):
        self.repo = Path(self.enterContext(TemporaryDirectory()))
        self.data = self.repo / 'benchmarks/017'
        self.data.mkdir(parents=True)
        self.enterContext(redirect_stdout(StringIO()))
        for name in ('engine.json', 'planning.json'):
            (self.data / name).write_bytes((trial.DATA / name).read_bytes())
        engine = study._read(self.data / 'engine.json')
        plan = study._read(self.data / 'planning.json')
        fixture = [('correct', True), ('correct', False), ('incorrect', True), ('incorrect', False),
                   ('needs_model', False), ('error', False)]
        rows = []
        for suite in split.SETS:
            for q in plan['questions'][suite]:
                if q['group'] in trial.ROUNDS:
                    outcome, strict = fixture[len(rows) % len(fixture)]
                    rows.append(dict(task=q['task'], suite=suite, size=q['size'], group=q['group'],
                                     outcome=outcome, strict=strict,
                                     answer_sha256='a'*64 if outcome in ('correct', 'incorrect') else None))
        self.journal = trial.build(plan, engine, rows)
        self.path = self.data / 'planning-local.json'
        study._write(self.path, self.journal)

    def test_grader_overlap_unanswered_rows_and_all_strata(self):
        view = report.read(self.data)
        page = report.markdown(view)
        html = report.document(view)
        self.assertIn(report.panel_data.digest(view), page)
        self.assertEqual(html.count('width:33.333333%'), 3)
        for s, n in zip(split.SETS, [150, 150, 240], strict=True):
            self.assertEqual(view['cross'][s], dict(both=n, original_only=n, constraints_only=n, neither=n*3))
            self.assertIn(f'| {report.NAMES[s]} | {n*6} | {n*2} | 33,33% | {n*2} | {n*2} | {n} | {n} |', page)
            self.assertIn(f'{n*2}/{n*6}', html)
            self.assertNotIn(self.journal['records'][0]['task'], html + page)
        self.assertEqual(page.count('| 90 | 30 | 33,33% |'), 20)
        self.assertEqual(page.count('| 180 | 60 | 33,33% |'), 8)
        self.assertIn('| 5 × 2 |', page)

    def test_resealed_summary_order_and_engine_drift(self):
        self.journal.pop('id')
        first = self.journal['summary'][split.SETS[0]]['all']
        first['strict'] += 1
        study._write(self.path, study._seal(self.journal), replace=True)
        with self.assertRaisesRegex(ValueError, 'summary'):
            report.read(self.data)
        first['strict'] -= 1
        self.journal['records'].reverse()
        study._write(self.path, study._seal(self.journal), replace=True)
        with self.assertRaisesRegex(ValueError, 'ordering'):
            report.read(self.data)
        with patch.object(report, 'ENGINE', '0'*64), self.assertRaisesRegex(ValueError, 'engine'):
            report.read(self.data)

    def test_all_report_artifacts_and_expected_digest_are_checked(self):
        def fake_capture(docs, folder):
            self.assertEqual(list(docs), ['natural-plan'])
            folder.mkdir(parents=True)
            (folder / 'natural-plan.png').write_bytes(b'\x89PNG\r\n\x1a\nIEND\xaeB\x60\x82')
        args = ['--repo', str(self.repo)]
        with patch.object(report.panel_chart, 'capture', side_effect=fake_capture):
            report.main(args + ['--render'])
        report.main(args + ['--expect', report.panel_data.digest(report.read(self.data))])
        with self.assertRaisesRegex(ValueError, 'digest'):
            report.main(args + ['--expect', '0'*64])
        for path in (self.repo / 'docs').rglob('natural-plan.*'):
            blob = path.read_bytes()
            path.write_bytes(blob + b'!')
            with self.subTest(path=path.name), self.assertRaisesRegex(ValueError, 'Stale|Invalid PNG'):
                report.main(args)
            path.write_bytes(blob)
        report.main(args)
