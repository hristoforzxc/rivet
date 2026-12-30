"""Check chart geometry and labels using deliberately invented task outcomes."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from bench import study
from tools import panel_data, reasoning_eval, trace_report as report, trace_trial as trial
from tests.test_trace_trial import records


def fixture(folder):
    engine = reasoning_eval.manifest()
    engine.pop('id')
    engine['version'] = '0.16.0'
    engine = study._seal(engine)
    study._write(folder / 'engine.json', engine)
    items = records(trial.sampling(engine))
    for i, row in enumerate(items):
        row['outcome'] = trial.OUTCOMES[i % 4]
    study._write(folder / 'trace-local.json', trial.build(engine, items))


class PythonReport(TestCase):
    def setUp(self):
        self.repo = Path(self.enterContext(TemporaryDirectory()))
        self.data = self.repo / 'benchmarks/016'
        self.data.mkdir(parents=True)
        fixture(self.data)
        self.enterContext(redirect_stdout(StringIO()))

    def test_every_task_in_original_order_and_secondary_score(self):
        view = report.read(self.data)
        html = report.document(view)
        self.assertEqual(html.count('class="sequence"'), 2)
        self.assertEqual(html.count('<i class='), 1279 + 3 * 4)
        for k in report.TITLES:
            self.assertEqual(view['marks'][k], [trial.OUTCOMES[i % 4] for i in range(len(view['marks'][k]))])
            self.assertIn(''.join(f'<i class="{m}"></i>' for m in view['marks'][k]), html)
        data = view['summary']['execution']
        self.assertEqual(data['all']['total'], 479)
        self.assertEqual(data['distinct']['total'], 478)
        self.assertIn(report.ratio(data['distinct']), html)
        self.assertIn('200 из 800', html)
        page = report.markdown(view)
        self.assertIn('| CRUXEval-O, все | 800 | 200 | 200 | 200 | 200 | 25,00% |', page)
        self.assertIn('| LiveCodeBench Execution v2, без повторов | 478 |', page)
        self.assertIn(panel_data.digest(view), page)
        self.assertNotIn('crux-1', page)

    def test_cli_rejects_mismatched_text_plot_and_checksum(self):
        def draw(documents, assets):
            self.assertEqual(list(documents), [report.IMAGE])
            assets.mkdir(parents=True)
            (assets / 'python-output.png').write_bytes(b'\x89PNG\r\n\x1a\nIEND\xaeB\x60\x82')
        args = ['--repo', str(self.repo)]
        with patch.object(report.panel_chart, 'capture', side_effect=draw):
            report.main([*args, '--render'])
        report.main([*args, '--expect', panel_data.digest(report.read(self.data))])
        with self.assertRaisesRegex(ValueError, 'digest'):
            report.main([*args, '--expect', '0' * 64])
        for path in (self.repo / 'docs').rglob('python-output.*'):
            raw = path.read_bytes()
            path.write_bytes(raw + b'!')
            with self.subTest(path=path.name), self.assertRaisesRegex(ValueError, 'Stale|Invalid PNG'):
                report.main(args)
            path.write_bytes(raw)
        report.main(args)
