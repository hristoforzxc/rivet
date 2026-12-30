"""Verify the published grid split and exact-table scoring with no external data."""

from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import unittest

from bench import study
from tools import logic_split as logic


class GridSampling(unittest.TestCase):
    def test_published_plan_has_disjoint_balanced_samples_and_pins(self):
        plan = study._read(logic.PATH)
        self.assertEqual(plan['id'], '3a2b308ea8020a29ebdcf2af5712ddeede660833033f63237ef106d0f6e3b806')
        self.assertEqual(plan['program'], sha256(Path(logic.__file__).read_bytes()).hexdigest())
        self.assertEqual(plan['sources'], logic.SOURCE)
        self.assertEqual(plan['request'], logic.REQUEST)
        self.assertEqual(len(set(plan['questions'].values())), 1000)
        seen = set()
        for group, count in logic.PER_SIZE.items():
            ids = plan['groups'][group]
            self.assertFalse(seen.intersection(ids))
            self.assertEqual(len(set(ids)), 25 * count)
            self.assertEqual([t.split('-')[2].replace('x', '*') for t in ids], list(logic.SIZES) * count)
            seen.update(ids)
        self.assertEqual(seen, set(plan['questions']))

    def test_no_preview_leaks_or_ambiguous_items(self):
        items = [(f"lgp-test-{s.replace('*', 'x')}-{i}", s) for i in range(40) for s in logic.SIZES]
        selected = logic.split(items)
        self.assertFalse({t for t, _ in items[:16]}.intersection(selected['local'] + selected['clients']))
        self.assertEqual(selected, logic.split(items[:16] + list(reversed(items[16:]))))
        first = items[0]
        for bad in (items[:-1], [first] + items[:-1], [first[:1] + ('2*4',)] + items[1:], sorted(items)):
            with self.assertRaises(ValueError):
                logic.split(bad)

    def test_judge_requires_exact_strings_order_and_whole_table(self):
        expected = [['1', 'Amy', 'silver'], ['2', 'Bill', 'orange']]
        self.assertTrue(logic.grade(json.dumps(expected, indent=2), expected))
        for guess in [expected[:-1], expected[::-1], [[1, 'Amy', 'silver'], expected[1]],
                      [expected[0], ['2', 'bill', 'orange']], {'rows': expected}, [], None]:
            self.assertFalse(logic.grade(json.dumps(guess), expected))
        for raw in (None, 5, '['*2000, 'unparsed', 'answer ' + json.dumps(expected), ' '*100_001):
            self.assertFalse(logic.grade(raw, expected))

    def test_refuse_unverified_source_bytes(self):
        good = dict(size=5, sha256=sha256(b'hello').hexdigest())
        logic._check(b'hello', good)
        for bad in (b'hellO', b'hello!'):
            with self.assertRaises(ValueError):
                logic._check(bad, good)

    @unittest.skipUnless(os.getenv('RIVET_LOGIC_SOURCE'), 'Set RIVET_LOGIC_SOURCE to the two pinned Parquet files')
    def test_development_partition_only(self):
        rows = logic.select(Path(os.environ['RIVET_LOGIC_SOURCE']), 'development')
        self.assertEqual(Counter(q.stratum for q in rows), dict.fromkeys(logic.SIZES, 4))
        for q in rows:
            self.assertTrue(logic.grade(json.dumps(q.reference), q.reference))
            self.assertTrue(q.prompt.endswith(logic.REQUEST))
            self.assertNotIn(q.id, q.prompt)
