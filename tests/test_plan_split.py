import os
from collections import Counter
from hashlib import sha256
from pathlib import Path
import unittest

from bench import study
from tools import plan_split as split


class NaturalPlanSplit(unittest.TestCase):
    def test_published_protocol(self):
        plan = study._read(split.FILE)
        self.assertEqual(plan['id'], '3a0d1668403ed285d325d5f362d3770bef182ae3c0f51a00fb3e50f7f1f542e4')
        self.assertEqual(plan['program'], sha256(Path(split.__file__).read_bytes()).hexdigest())
        self.assertEqual(plan['revision'], split.REVISION)
        self.assertEqual({key: tuple(value) for key, value in plan['sources'].items()}, split.SOURCES)
        self.assertEqual(set(plan['questions']), set(split.SETS))
        rows = [q for group in plan['questions'].values() for q in group]
        self.assertEqual(len(rows), 3600)
        self.assertEqual(len({q['task'] for q in rows}), 3600)
        self.assertEqual(len({q['sha256'] for q in rows}), 3600)
        self.assertTrue(all(set(q) == {'task', 'size', 'group', 'sha256'} for q in rows))
        for name, questions in plan['questions'].items():
            self.assertEqual(Counter((q['size'], q['group']) for q in questions), {
                (size, group): count * fraction // 100 for size, count in split.STRATA[name].items()
                for group, fraction in split.GROUPS.items()})

    def test_selection_ignores_source_order_and_rejects_duplicates(self):
        suite = split.SETS[1]
        data = {str(i): (f'{i // 100 + 1}p', f'Workshops on day {i}') for i in range(1000)}
        self.assertEqual(split.split(suite, data), split.split(suite, dict(reversed(list(data.items())))))
        data['82'] = ('1p', '  Workshops on day 81 ')
        with self.assertRaises(ValueError):
            split.split(suite, data)
        with self.assertRaises(ValueError):
            split.check(b'unpinned', next(iter(split.SOURCES)))

    @unittest.skipUnless(os.getenv('RIVET_PLAN_SOURCE'), 'Set RIVET_PLAN_SOURCE to the Natural Plan checkout')
    def test_reconstruct_every_prompt_and_assignment(self):
        split.verify(Path(os.environ['RIVET_PLAN_SOURCE']))
