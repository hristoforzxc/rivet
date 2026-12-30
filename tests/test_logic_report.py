"""Use invented outcomes to test all cells, counts and report checks."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from bench import study
from tools import logic_report as report, logic_trial as trial, panel_data, reasoning_eval


def fixture(folder):
    engine = reasoning_eval.manifest()
    engine.pop('id')
    engine['version'] = '0.16.0'
    engine = study._seal(engine)
    study._write(folder / 'engine.json', engine)
    plan = trial.sampling()
    rows = [dict(task=t, stratum=report.split.SIZES[i % 25], outcome=trial.OUTCOMES[i % 4])
            for i, t in enumerate(plan['groups']['local'])]
    result = study._seal(dict(schema=1, kind='grid-exact-local', plan=plan['id'], engine=engine['id'],
                              version=engine['version'], records=rows, summary=trial.counts(r['outcome'] for r in rows)))
    study._write(folder / 'logic-local.json', result)


class GridReport(TestCase):
    def setUp(self):
        self.repo = Path(self.enterContext(TemporaryDirectory()))
        self.data = self.repo / 'benchmarks/016'
        self.data.mkdir(parents=True)
        fixture(self.data)
        self.enterContext(redirect_stdout(StringIO()))

    def test_750_markers_in_declared_stratum_order(self):
        view = report.read(self.data)
        self.assertEqual(view['summary']['outcomes'], dict(correct=188, incorrect=188, needs_model=187, error=187))
        html = report.document(view)
        self.assertEqual(html.count('class="cell"'), 25)
        for outcome, total in view['summary']['outcomes'].items():
            self.assertEqual(html.count(f'<i class="{outcome}"></i>'), total + 1)
        for i, (size, marks) in enumerate(view['marks'].items()):
            self.assertEqual(marks, [trial.OUTCOMES[(j+i) % 4] for j in range(30)], size)
            self.assertIn(''.join(f'<i class="{m}"></i>' for m in marks), html)
        page = report.markdown(view)
        self.assertIn('| Всего |  | 188 | 188 | 187 | 187 |', page)
        self.assertIn('25,07%', page)
        self.assertIn(panel_data.digest(view), page)
        self.assertNotIn('lgp-test-', page)

    def test_cli_rejects_outdated_png_text_metadata_and_wrong_digest(self):
        def draw(documents, assets):
            self.assertEqual(list(documents), [report.IMAGE])
            assets.mkdir(parents=True)
            (assets / 'zebralogic.png').write_bytes(b'\x89PNG\r\n\x1a\nIEND\xaeB\x60\x82')
        args = ['--repo', str(self.repo)]
        with patch.object(report.panel_chart, 'capture', side_effect=draw):
            report.main([*args, '--render'])
        report.main([*args, '--expect', panel_data.digest(report.read(self.data))])
        with self.assertRaisesRegex(ValueError, 'digest'):
            report.main([*args, '--expect', '0' * 64])
        for path in (self.repo / 'docs').rglob('zebralogic.*'):
            data = path.read_bytes()
            path.write_bytes(data + b'!')
            with self.subTest(artifact=path.name), self.assertRaisesRegex(ValueError, 'Stale|Invalid PNG'):
                report.main(args)
            path.write_bytes(data)
        report.main(args)

    def test_bad_seal_and_wrong_engine_version(self):
        path = self.data / 'engine.json'
        engine = json.loads(path.read_bytes())
        engine['version'] = '1.0.0'
        path.write_bytes(study._bytes(engine) + b'\n')
        with self.assertRaisesRegex(ValueError, 'digest'):
            report.read(self.data)
        engine.pop('id')
        path.write_bytes(study._bytes(study._seal(engine)) + b'\n')
        with self.assertRaisesRegex(ValueError, '0.16'):
            report.read(self.data)
