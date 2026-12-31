"""Checks for both the decision boundary and the independent public replay."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from tools import placement_results as results, placement_report as report, placement_chart as chart
from tools.panel_data import canonical, digest


def trial_row(key, rank=0):
    paths = [f'files/source_{i}.py' for i in range(1, 6)]
    return dict(key=key, scans=1, status='ok', inventory='2' * 64, files=17, ast_files=4, ast_chars=42,
                targets=[f'files/source_{rank}.py'], paths=paths)


def examples():
    doc = dict(schema=1, protocol=results.trial.PLAN, group='science', engine=results.BASE,
               records=[trial_row(str(k), k) for k in range(5)])
    return doc, [dict(key=r['key'], repo='a' if i < 2 else 'b') for i, r in enumerate(doc['records'])]


class Counts(unittest.TestCase):
    def test_pairing_uses_only_old_targets_and_keeps_all_four_cells(self):
        doc, tasks = examples()
        left = doc['records']
        left[-1].update(targets=[])
        right = deepcopy(left)
        right[0]['paths'].insert(0, right[0]['targets'][0])
        right[0]['paths'].pop()
        right[1].update(status='timeout', paths=[])
        result = results._holdout(tasks, left, right)
        self.assertEqual((result['wins'], result['losses'], result['both'], result['neither']), (1, 1, 2, 1))
        self.assertEqual((result['no_targets'], result['candidate']['errors'], result['n']), (1, 1, 5))
        self.assertEqual(result['p'], 1)
        self.assertEqual(result['base']['mrr'], (60 + 30 + 20) / 300)
        self.assertEqual(result['omitting_project'], {'a': 0, 'b': 0})
        self.assertEqual(result['projects']['b']['n'], 3)

    def test_incomplete_or_unpaired_data_are_rejected(self):
        doc, tasks = examples()
        a = doc['records']
        self.assertEqual(results._check(doc, 'science', results.BASE, tasks), a)
        for patch in (dict(files=27), dict(inventory='b' * 64), dict(key='other'), dict(targets=[])):
            b = deepcopy(a)
            b[0].update(patch)
            with self.assertRaises(ValueError):
                results.compare(a, b)
        for b in (a[:-1], a[::-1], a[1:] + a[-1:]):
            with self.assertRaises(ValueError):
                results._check(dict(doc, records=b), 'science', results.BASE, tasks)
        with self.assertRaises(ValueError):
            results.compare(a, a[:-1])

    def test_limits_status_and_private_fields(self):
        doc, tasks = examples()
        for patch in (dict(files=True), dict(ast_chars=3_000_001), dict(ast_files=65), dict(scans=2),
                      dict(status='timeout'), dict(status='error:ValueError'), dict(paths=['x'] * 2),
                      dict(paths=['a', 'b', 'c', 'd', 'e', 'f']), dict(targets=['../secret']),
                      dict(paths=['/opt/main.py']), dict(prompt='unwanted')):
            bad = deepcopy(doc)
            bad['records'][0].update(patch)
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                results._check(bad, 'science', results.BASE, tasks)
        doc['records'][0].update(scans=0, status='error:ValueError', paths=[])
        self.assertEqual(len(results._check(doc, 'science', results.BASE, tasks)), 5)

    def test_both_tests_must_meet_the_effect_threshold_and_holm_is_strict(self):
        def holdout(p, size=100):
            return dict(p=p, n=size, wins=13, losses=3)
        both = dict(data=holdout(.02), science=holdout(.035))
        self.assertTrue(results.adjust(both))
        self.assertEqual([r['holm_p'] for r in both.values()], [.04, .04])
        self.assertFalse(results.adjust(dict(data=holdout(.01), science=holdout(.05))))
        self.assertFalse(results.adjust(dict(data=holdout(.025), science=holdout(.04))))
        self.assertFalse(results.adjust(dict(data=holdout(.001, 101), science=holdout(.003))))
        with self.assertRaises(ValueError):
            results.adjust(dict(science=holdout(.001)))

    def test_malformed_json_and_duplicate_fields_fail_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'trial.json'
            path.write_bytes(b'{"test":1,"test":1}\n')
            with self.assertRaises(ValueError):
                results._load(path)
            path.write_bytes(canonical({'x': 4}) + b'\n')
            with self.assertRaises(ValueError):
                results._load(path, digest({'x': 3}))


class PublicResults(unittest.TestCase):
    def test_recompute_published_inputs_text_image_and_decision(self):
        view = results.read()
        self.assertEqual(view['tied'], [10, 11, 12])
        self.assertEqual(view['dev']['ratio'], 3.0)
        self.assertEqual([view['held'][k]['n'] for k in results.TESTS], [112, 99])
        self.assertEqual(sum(len(r['projects']) for r in view['held'].values()), 12)
        self.assertEqual(json.loads((results.data.DATA / 'summary.json').read_bytes()), view)
        self.assertIn(digest(view), report.markdown(view).decode())
        self.assertEqual(chart.document(view).count('class="pair"'), 6)
        with self.assertRaises(ValueError):
            results.read(expected='1' * 64)
        report.publish(report.ROOT, view)
