from copy import deepcopy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from bench import arc
from bench.scorer import score


DATA = Path(__file__).resolve().parents[1] / 'bench' / 'data' / 'arc'
# First eight stems from the pinned GitHub evaluation tree, in text order.
IDS = ('0934a4d8', '135a2760', '136b0064', '13e47133',
       '142ca369', '16b78196', '16de56c4', '1818057f')


def source(puzzle_id):
    return json.loads((DATA / 'evaluation' / f'{puzzle_id}.json').read_bytes())


class ArcTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(tempfile, 'tempdir', str(Path.cwd())))

    def test_exact_public_subset_and_no_test_targets_in_workspace(self):
        rows = arc.tasks()
        self.assertEqual([r['id'] for r in rows], ['arc-' + name for name in IDS])
        self.assertEqual(len({row['prompt'] for row in rows}), 1)
        for name, row in zip(IDS, rows):
            with self.subTest(name=name):
                self.assertEqual(set(row), {'id', 'suite', 'prompt', 'files', 'tests'})
                self.assertEqual(row['suite'], 'arc')
                self.assertIn('puzzle.json', row['prompt'])
                self.assertIn('answer.json', row['prompt'])
                self.assertNotIn('[[', row['prompt'])
                self.assertEqual(set(row['files']), {'puzzle.json'})
                expected = source(name)
                for case in expected['test']:
                    del case['output']
                self.assertEqual(json.loads(row['files']['puzzle.json']), expected)
        rows[0]['files'].clear()
        self.assertIn('puzzle.json', arc.tasks()[0]['files'])

    def test_checks_original_bytes_including_license_and_manifest(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory())) / 'arc'
        shutil.copytree(DATA, directory)
        with patch.object(arc, '_DATA', directory):
            for name in ('manifest.json', 'LICENSE', 'evaluation/1818057f.json'):
                with self.subTest(name=name):
                    path = directory / name
                    original = path.read_bytes()
                    path.write_bytes(original + b' ')
                    with self.assertRaisesRegex(ValueError, 'SHA-256'):
                        arc.tasks()
                    path.write_bytes(original)

    def test_validates_both_splits_and_grid_limits(self):
        pair = {'input': [[0]], 'output': [[9] * 30 for _ in range(30)]}
        record = {'train': [pair], 'test': [pair]}
        arc._validate(record)
        for section in ('train', 'test'):
            for bad in (None, [], {}, [None], [{'output': [[0]]}], [{'input': [[0]]}],
                        [dict(pair, extra='metadata')]):
                with self.subTest(section=section, bad=bad), self.assertRaises(ValueError):
                    arc._validate({**record, section: bad})
            for field in pair:
                for grid in (None, [], [0], [[]], [[1], [2, 3]], [[0] * 31], [[1]] * 31,
                             [[-1]], [[10]], [[False]], [[1.0]], [['1']]):
                    with self.subTest(section=section, field=field, grid=grid), self.assertRaises(ValueError):
                        arc._validate({**record, section: [{**pair, field: grid}]})

    def test_real_scorer_requires_every_grid_in_order_and_every_cell(self):
        for row in arc.tasks():
            with self.subTest(task=row['id']):
                record = source(row['id'].removeprefix('arc-'))
                grids = [case['output'] for case in record['test']]
                tests = row['tests']
                files = {'answer.json': json.dumps(grids, indent=1)}
                self.assertTrue(score(files, tests)['passed'])
                if len(grids) > 1:
                    self.assertFalse(score({'answer.json': json.dumps(grids[::-1])}, tests)['passed'])
                    self.assertFalse(score({'answer.json': json.dumps(grids[:-1])}, tests)['passed'])
                grids[-1][-1][-1] = (grids[-1][-1][-1] + 1) % 10
                self.assertFalse(score({'answer.json': json.dumps(grids)}, tests)['passed'])

    def test_strict_json_shape_and_integer_types(self):
        tests = arc.tasks()[0]['tests']
        grids = [source(IDS[0])['test'][0]['output']]
        self.assertFalse(score({}, tests)['passed'])
        for text in ('', 'null', '[]', '{}', 'NaN', json.dumps(grids) + '[]', json.dumps(grids[0]),
                     json.dumps(grids * 2), json.dumps([grids[0][1:]]), json.dumps([grids[0] + [[1]]])):
            with self.subTest(prefix=text[:15]):
                self.assertFalse(score({'answer.json': text}, tests)['passed'])
        i, j = next((i, j) for i, row in enumerate(grids[0]) for j, cell in enumerate(row) if cell in (0, 1))
        value = grids[0][i][j]
        for cell in (bool(value), float(value), str(value), None):
            with self.subTest(cell=cell):
                bad = deepcopy(grids)
                bad[0][i][j] = cell
                self.assertFalse(score({'answer.json': json.dumps(bad)}, tests)['passed'])

    def test_submission_modules_and_edited_puzzle_are_ignored(self):
        tests = arc.tasks()[0]['tests']
        files = {'json.py': 'raise RuntimeError()', 'solution.py': 'raise RuntimeError()',
                 'puzzle.json': '{}', 'answer.json': json.dumps([source(IDS[0])['test'][0]['output']])}
        self.assertTrue(score(files, tests, hash_seed=17)['passed'])
        files['answer.json'] = '[]'
        self.assertFalse(score(files, tests, hash_seed=17)['passed'])
