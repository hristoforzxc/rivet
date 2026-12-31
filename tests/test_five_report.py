"""Test the reader-facing report, including disagreement between its files."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from tools import five_chart as chart, five_protocol as protocol, five_report as report, five_results as results
from tools import panel_data, panel_stats
from tests.test_five_results import fixture


class FiveReport(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plans = protocol.load()
        with patch.object(panel_stats, 'RESAMPLES', 200):
            cls.full = results.assemble(cls.plans, fixture(cls.plans))
        cls.limited = results.assemble(cls.plans, fixture(cls.plans, {('field', 0, 'rivet')}))

    def test_charts_and_breakdown_are_sourced_from_the_same_sample(self):
        html = chart.document(self.full)
        text = report.markdown(self.full)
        self.assertEqual(html.count('class="plot"'), 3)
        self.assertEqual(html.count('class="column our"'), 3)
        self.assertEqual(html.count('class="column"'), 12)
        self.assertIn('height:17.200000%', html)
        self.assertIn('20,0</strong>', html)
        self.assertIn('1,40</strong>', html)
        self.assertIn('20,40</strong>', html)
        self.assertIn('166 общих задач', text)
        self.assertIn('830 оценок из 830', text)
        self.assertIn('у FreeHand, OpenCode, Pi, DeepSeek Harness', text)
        self.assertNotIn('у Rivet — **', text)
        self.assertIn('−30,00 п. п.', text)
        self.assertIn('46/166', text)
        self.assertIn('| BBEH | −50,00 |', text)
        self.assertNotIn('Как могут повлиять пропуски', text)
        for label in [*protocol.NAMES.values(), *panel_data.CLIENTS.values(), *self.full['versions'].values()]:
            self.assertIn(label, html)
            self.assertIn(label, text)
        self.assertIn(panel_data.digest(self.full), text)
        self.assertNotIn('--partial', text)

    def test_missing_results_cannot_look_final(self):
        text = report.markdown(self.limited)
        self.assertIn('Промежуточно · 165 из 166', text)
        self.assertIn('829 оценок из 830', text)
        self.assertIn('Как могут повлиять пропуски', text)
        self.assertIn('До получения всех оценок', text)
        self.assertIn('five_report --partial --expect', text)
        self.assertNotIn('10 000', text)
        self.assertIn('Промежуточно · 165 из 166', chart.document(self.limited))
        self.assertIn('С пропусками · 165 из 166', chart.document(dict(self.limited, closed=True)))

    def test_no_bar_charts_without_every_benchmark(self):
        inputs = fixture(self.plans)
        inputs['logic'] = None
        view = results.assemble(self.plans, inputs)
        html = chart.document(view)
        text = report.markdown(view)
        self.assertNotIn('class="plot"', html)
        self.assertIn('ZebraLogic', html)
        self.assertIn('0 / 50', html)
        self.assertIn('пока рассчитать нельзя', text)
        self.assertIn('| ZebraLogic | 0.16.0 | 0/50 | — | — | — | — | — |', text)
        self.assertNotIn('benchmarks/016/logic/', text)

    def test_png_checksums_and_snapshot_provenance(self):
        image = (protocol.ROOT / 'docs/images/015/field.png').read_bytes()
        self.assertEqual(chart.png_size(image)[0], 3000)
        for changed in (image[:-1], b'no image', image + b'_', image[:101] + bytes([image[101] ^ 1]) + image[102:]):
            with self.assertRaisesRegex(ValueError, 'PNG'):
                chart.png_size(changed)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'docs/images').mkdir(parents=True)
            (root / 'benchmarks').mkdir()
            png = root / 'docs/images/five.png'
            png.write_bytes(image)
            with patch.object(report, 'capture') as capture:
                report.publish(root, self.full, render=True)
                capture.assert_called_once_with({'five': chart.document(self.full)}, png.parent)
                report.publish(root, self.full)
                self.assertEqual(capture.call_count, 1)
            info = json.loads(png.with_suffix('.json').read_bytes())
            self.assertEqual(info['results'], panel_data.digest(self.full))
            self.assertEqual(info['protocol'], panel_data.digest(protocol.summary(self.plans)))
            for name in ('benchmarks/five.json', 'docs/five.md', 'docs/images/five.png', 'docs/images/five.json'):
                file = root / name
                source = file.read_bytes()
                file.write_bytes(source + b' ')
                with self.subTest(path=name), self.assertRaises(ValueError):
                    report.publish(root, self.full)
                file.write_bytes(source)
            with self.assertRaisesRegex(ValueError, 'Stale metrics'):
                report.publish(root, self.limited)

    def test_json_is_reconstructed_without_opening_derived_files(self):
        view = results.read(partial=True)
        with redirect_stdout(StringIO()) as out, patch.object(report, 'publish', side_effect=AssertionError):
            report.main(['--json', '--partial', '--expect', panel_data.digest(view)])
        self.assertEqual(json.loads(out.getvalue()), view)
        self.assertEqual(view['suites']['bbeh']['clients']['rivet']['correct'], 37)
        self.assertEqual(view['suites']['bbeh']['clients']['freehand']['correct'], 22)
