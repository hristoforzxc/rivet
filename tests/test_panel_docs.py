"""Check consistency of the published study, images, tables and intermediate results offline."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from tools import panel_chart as chart, panel_data as data, panel_docs as docs, panel_stats as stats


ROOT = Path(__file__).resolve().parents[1]


class PublishedReports(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = data.read_panel()
        cls.stats = stats.report(cls.panel)

    def duplicate(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name in ('README.md', 'BENCHMARKS.md'):
            shutil.copyfile(ROOT/name, root/name)
        shutil.copytree(data.DATA, root/'benchmarks/013')
        folder = root/'docs/images'
        folder.mkdir(parents=True)
        for image in (ROOT/'docs/images').glob('benchmark*'):
            shutil.copyfile(image, folder/image.name)
        return root

    def test_distributed_content_is_current_and_offline(self):
        with patch('socket.socket', side_effect=AssertionError('Unexpected network request')):
            self.assertEqual(docs.refresh(ROOT, complete=False, check=True), self.panel.manifest)
        self.assertEqual(len(self.panel.plan['questions']), 115)
        self.assertEqual(self.panel.status['planned'], 575)
        self.assertEqual(self.panel.plan['clients']['rivet']['version'], '0.13.0')
        self.assertEqual(self.panel.plan['seed'], 'rivet-1')

    def test_labeled_preview_no_score_without_all_seven_suites(self):
        grades = {key: g for key, g in self.panel.grades.items()
                  if not key.startswith(tuple(t + '.' for t in self.panel.matched('terminal')))}
        n = self.panel.status['matched_tasks'] - len(self.panel.matched('terminal'))
        panel = replace(self.panel, grades=grades, status=dict(self.panel.status, complete=False, matched_tasks=n))
        r = stats.report(panel)
        headline = docs.headline(panel, r)
        self.assertIn('Промежуточный', headline)
        self.assertIn(docs.MATRIX, headline)
        self.assertNotIn(docs.OVERVIEW, headline)
        self.assertNotIn('×', headline)
        self.assertIn('Terminal-Bench', headline)
        self.assertNotIn('Отношение средних', docs.full_report(panel, r))
        self.assertEqual(set(chart.documents(panel, r)), {'benchmark-details'})
        with self.assertRaisesRegex(ValueError, 'Need matched'):
            chart.overview(panel, r)

    def test_source_id_and_each_png_are_bound_to_this_export(self):
        root = self.duplicate()
        directory = root/'docs/images'
        generated = chart.documents(self.panel, self.stats)
        descriptor = json.loads((directory/'benchmark-source.json').read_bytes())
        self.assertEqual(descriptor['manifest'], self.panel.manifest)
        self.assertEqual(set(descriptor['images']), set(generated))
        for name in generated:
            self.assertIn(self.panel.manifest[:12], generated[name])
            image = directory/(name+'.png')
            before = image.read_bytes()
            self.assertEqual(descriptor['images'][name]['png_sha256'], sha256(before).hexdigest())
            image.write_bytes(before[:500] + b'changed' + before[500:])
            with self.assertRaisesRegex(ValueError, 'stale'):
                chart.check_figures(self.panel, self.stats, directory)
            image.write_bytes(before[:-3])
            with self.assertRaisesRegex(ValueError, 'truncated'):
                chart.check_figures(self.panel, self.stats, directory)
            image.write_bytes(before)
        with patch.object(chart, 'STYLE', chart.STYLE + '\n/* different layout */'):
            with self.assertRaisesRegex(ValueError, 'stale'):
                chart.check_figures(self.panel, self.stats, directory)
        other = replace(self.panel, manifest='0'*64)
        with self.assertRaisesRegex(ValueError, 'stale'):
            chart.check_figures(other, self.stats, directory)

    def test_preserve_handwritten_prose_and_refuse_bad_markers(self):
        root = self.duplicate()
        page = root/'README.md'
        before = page.read_bytes()
        changed = b'New intro\n' + docs.insert(before.decode(), 'stale numbers').encode()
        page.write_bytes(changed)
        with self.assertRaisesRegex(ValueError, 'Stale report'):
            docs.refresh(root, check=True, complete=False)
        self.assertEqual(page.read_bytes(), changed)
        with self.assertRaisesRegex(ValueError, 'manifest ID'):
            docs.refresh(root, complete=False, expected='0'*64)
        self.assertEqual(page.read_bytes(), changed)
        docs.refresh(root, complete=False)
        self.assertEqual(page.read_bytes(), b'New intro\n'+before)
        for bad in ('', docs.START, docs.END + docs.START, docs.START*2 + docs.END, docs.START + docs.END*2):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'markers'):
                docs.insert(bad, 'replacement')

    def test_no_write_when_second_page_is_invalid(self):
        root = self.duplicate()
        page = root/'README.md'
        page.write_bytes(docs.insert(page.read_text(encoding='utf-8'), 'stale').encode())
        before = page.read_bytes()
        (root/'BENCHMARKS.md').write_bytes(b'invalid')
        with self.assertRaisesRegex(ValueError, 'markers'):
            docs.refresh(root, complete=False)
        self.assertEqual(page.read_bytes(), before)

    def test_coverage_counts_are_distinct_from_pass_rates(self):
        p = self.panel
        n = sum(len(p.matched(s)) for s in data.BINARY)
        for key, product in self.stats['products'].items():
            self.assertEqual(product['binary_tasks'], n)
            self.assertEqual(product['matched']['runs'], p.status['matched_tasks'])
            self.assertEqual(product['attempted']['runs'] - product['infra'],
                             sum(k.endswith('.'+key) for k in p.accepted))
            aa = product['suites']['aa']
            self.assertEqual(sum(aa['grades'].values()), len(p.matched('aa')))
            if aa['tasks']:
                self.assertAlmostEqual(aa['score'], 100*(aa['grades'].get('A', 0) - aa['grades'].get('B', 0))/aa['tasks'])
        for pair in self.stats['paired'].values():
            self.assertEqual(pair['wins'] + pair['ties'] + pair['losses'], n)

    def test_linux_controls_belong_to_this_plan(self):
        control = json.loads((data.DATA.parent/'terminal-controls.json').read_bytes())
        self.assertEqual(control['plan'], self.panel.plan['id'])
        rows = control['tasks']
        self.assertEqual({r['task'] for r in rows}, set(self.panel.plan['inputs']['terminal']))
        self.assertEqual(len(rows), 4)
        self.assertEqual(sum(r['oracle']['tests'] for r in rows), 66)
        for row in rows:
            self.assertFalse(row['baseline']['passed'])
            self.assertTrue(row['oracle']['passed'])
            self.assertEqual(row['oracle']['tests_passed'], row['oracle']['tests'])
            for key in ('baseline', 'oracle'):
                record = row[key]
                data._terminal(dict(record, points=int(record['passed'])), row['task'])

    def test_rounding_does_not_print_a_tiny_p_value_as_zero(self):
        self.assertEqual(docs.num(.000001, 4), '< 0,0001')
        self.assertEqual(docs.num(0, 4), '0,0000')
        self.assertEqual(docs.num(-31.25, 2), '−31,25')
        self.assertEqual(docs.num(None), '—')
        self.assertEqual(docs.num(1.26, delta=True), '+1,3')


if __name__ == '__main__':
    unittest.main()
