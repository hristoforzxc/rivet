"""Unlabelled examples must support *all* surviving digit assignments."""

from itertools import permutations
from random import Random
from unittest import TestCase

from rivet import calculation, numerals
from tests.test_numerals import brute_places
from tools.reasoning_route import NeedsModel, route


def canonical(systems):
    return sorted((tuple(weights), tuple(sorted(mapping.items()))) for weights, mapping in systems or ())


def puzzle(forms, numbers, query):
    header = 'Here are the numerals ' + ', '.join(map(str, numbers)) + ' in shuffled order:'
    return '\n'.join([header, *forms, query, 'Give only the final answer.'])


class ShuffledPlaces(TestCase):
    def test_exact_agreement_with_independent_permutations_and_full_place_search(self):
        rng = Random(391)
        for _ in range(50):
            totals = rng.sample(range(1, 10), 4)
            rows = [rng.sample('abcdef', rng.randint(1, 2)) for _ in totals]
            expected = [entry for perm in permutations(totals) for entry in brute_places(rows, perm)]
            got = numerals.mixed_radix(rows, totals, shuffled=True)
            self.assertEqual(canonical(got), canonical(expected) if len(expected) <= 32 else [])

    def test_mixed_radices_and_joint_permutation_invariance(self):
        totals = [1, 2, 3, 4, 5, 7, 8, 9, 12, 13, 17, 25]
        words = ['a', 'b', 'c', 'd', 'da', 'dc', 'e', 'ea', 'f', 'fa', 'fda', 'ga']
        rows = [list(word) for word in words]
        found = numerals.mixed_radix(rows, totals, shuffled=True)
        self.assertIn(([1, 4, 12], dict(a=(1, 1), b=(1, 2), c=(1, 3), d=(4, 1),
                                         e=(4, 2), f=(12, 1), g=(12, 2))), found)
        self.assertEqual(canonical(found), canonical(numerals.mixed_radix(rows[::-1], totals[3:]+totals[:3],
                                                                          shuffled=True)))
        self.assertIsNone(numerals.mixed_radix(rows, totals, shuffled=True, limit=1))
        self.assertIsNone(numerals.mixed_radix([['a'], ['a'], ['c']], [1, 2, 3], shuffled=True))

    def test_order_constraints_do_not_disappear_when_row_order_is_unknown(self):
        rows = [['x'], ['y'], ['z'], ['y', 'x'], ['x', 'y']]
        self.assertIsNone(numerals.mixed_radix(rows, [1, 2, 3, 4, 5], shuffled=True))
        self.assertIsNone(numerals.mixed_radix([['x'], ['y'], ['x', 'x']], [2, 3, 5], shuffled=True))

    def test_partial_matches_do_not_become_predictions(self):
        task = puzzle(['ta', 'su', 'do', 'do ne ta', 'do ne su'], [1, 2, 4, 5, 6], 'Write in numerals: ta.')
        item = calculation.for_prompt(task)
        self.assertIsNone(item.value)
        self.assertIn('place_hypotheses', item.facts)
        with self.assertRaises(NeedsModel):
            route(task)

    def test_agreement_requires_a_unique_assignment_and_independent_reconstructions(self):
        forms = ['a', 'b', 'c', 'd', 'd ne a', 'd ne c', 'e', 'e ne a', 'f', 'f ne a', 'f ne d ne a', 'g ne a']
        values = [1, 2, 3, 4, 5, 7, 8, 9, 12, 13, 17, 25]
        shuffled = forms[5:] + forms[:5]
        task = puzzle(shuffled, values, 'Write out in words: 19.')
        place, = calculation.for_prompt(task).facts['place_hypotheses']
        self.assertEqual(place['row_totals'], values[5:] + values[:5])
        self.assertEqual(route(task), 'f ne d ne c')
        self.assertEqual(route(puzzle(shuffled, values[::-1], 'Write in numerals: f ne d ne c.')), '19')
        with self.assertRaises(NeedsModel):
            route(puzzle(shuffled, values, 'Write out in words: 26.'))

    def test_one_unseen_term_remains_hypothetical(self):
        forms = ['a', 'b', 'd', 'd ne a', 'd ne b', 'e', 'e ne a', 'e ne b', 'e ne d ne a']
        task = puzzle(forms, [1, 2, 4, 5, 6, 8, 9, 10, 13], 'Write in numerals: d ne q.')
        place, = calculation.for_prompt(task).facts['place_hypotheses']
        self.assertEqual(place['possible_query_totals'], [7])
        with self.assertRaises(NeedsModel):
            route(task)

    def test_interleaved_spelling_and_repeated_stems_are_evidence_not_a_unit_rule(self):
        task = '''Here are numerals and their values:
one | 1
three | 3
lo pai | 8
lo tiu | 12
ara-pai | 32
ara-tiu | 48
ara-four | 64
ara-pai ne lo tiu ne one | 45
ara-tiu ne lo pai ne one | 57
Write out in words: 34.
Give only the final answer.'''
        item = calculation.for_prompt(task)
        self.assertIsNone(item.value)
        place, = item.facts['place_hypotheses']
        self.assertIn('tiu', str(place['repeated_digit_forms']))
        self.assertIn('pai', str(place['repeated_digit_forms']))
        # Without either anchor, a shared spelling could stand for different digits.
        ambiguous = task.replace('three | 3\n', '').replace('ara-four | 64\n', '')
        self.assertNotIn('repeated_digit_forms', calculation.for_prompt(ambiguous).facts['place_hypotheses'][0])
        self.assertNotIn('inductive_prediction', item.facts)
        with self.assertRaises(NeedsModel):
            route(task)
