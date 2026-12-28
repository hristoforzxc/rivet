"""Check the mutation diagnostic against an independent, fully enumerable domain."""

import unittest
from unittest.mock import patch

from tools import reference_check as diagnostic


class ReferenceCheck(unittest.TestCase):
    def test_unexpanded_baseline_cannot_be_published_as_expanded(self):
        task = diagnostic.Task('no neighbors', 'def reference(a): return a > 0',
                               tuple((n,) for n in range(6)), '0 <= a < 6')
        with self.assertRaisesRegex(ValueError, 'No expansion in no neighbors, repeat 1'):
            diagnostic.detection(task, 1, require_growth=True)
        with patch.object(diagnostic, 'tasks', return_value=[task]), self.assertRaisesRegex(ValueError, 'No expansion'):
            diagnostic.measure(1)

    def test_changes_are_unique_single_site_edits(self):
        source = 'def reference(a): return a > 4'
        changes = list(diagnostic.variants(source))
        self.assertEqual(len(changes), len(set(changes)))
        self.assertEqual({x.split('return ')[1] for x in changes},
                         {'a > 3', 'a > 5', 'a >= 4', 'a < 4', 'a <= 4', 'a == 4', 'a != 4'})

    def test_replay_counts_equivalent_variants_outside_the_denominator(self):
        task = diagnostic.Task('tiny', 'def reference(a): return a > 0',
                               tuple((n,) for n in range(8)), '0 <= a < 8')
        row = diagnostic.detection(task, 2)
        self.assertEqual(row, diagnostic.detection(task, 2))
        self.assertEqual((row['domain'], row['mutations'], row['distinguishable']), (8, 7, 6))
        self.assertEqual((row['trials'], row['original_cases']), (12, 12))
        self.assertLessEqual(row['controls_detected'], row['original_detected'])
        self.assertLessEqual(row['original_detected'], row['expanded_detected'])
        self.assertLessEqual(row['expanded_detected'], row['trials'])
