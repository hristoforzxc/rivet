"""Compare the numeral hypotheses with independent exhaustive searches."""

from collections import defaultdict
from itertools import product
from random import Random
from unittest import TestCase

from rivet import answer, calculation, numerals
from tests.test_answer import Client, text


PAIRED = '''Here are numerals in an unfamiliar notation:
mi | 1
to | 2
sa | 6
sa plus mi | 7
sa plus to | 8
Write out in this notation: 5.'''


def brute(rows, totals, shuffled):
    names = sorted(set().union(*rows))
    supported = defaultdict(set)
    count = 0
    for candidate in product(range(1, max(totals) + 1), repeat=len(names)):
        values = dict(zip(names, candidate, strict=True))
        if any(values[a] <= values[b] for row in rows for a, b in zip(row, row[1:])):
            continue
        sums = [sum(values[w] for w in row) for row in rows]
        if (sorted(sums) == sorted(totals) if shuffled else sums == totals):
            count += 1
            for k, v in values.items():
                supported[k].add(v)
    if count:
        return count, {k: sorted(v) for k, v in supported.items()}
    return None


def brute_places(rows, totals):
    """For small totals, enumerate whole systems before parsing any of the words."""
    found = []
    for n in range(max(map(len, rows)), max(map(len, rows)) + 2):
        for multipliers in product(range(2, max(totals) + 1), repeat=n-1):
            weights = [1]
            for m in multipliers:
                weights.append(weights[-1] * m)
            if weights[-1] > max(totals):
                continue
            pairs = []
            for value in totals:
                digits = []
                for w in reversed(weights):
                    digit, value = divmod(value, w)
                    if digit:
                        digits.append((w, digit))
                pairs.append(digits)
            if list(map(len, pairs)) != list(map(len, rows)):
                continue
            items = list(zip(sum(rows, []), sum(pairs, []), strict=True))
            if len(set(items)) != len(dict(items)) or len(set(dict(items).values())) != len(dict(items)):
                continue
            if set(weights) == {w for _, (w, _) in items}:
                found.append((weights, dict(items)))
    return sorted(found)


class NumeralTests(TestCase):
    def test_exact_support_under_known_and_unknown_row_order(self):
        rng = Random(8091)
        for _ in range(80):
            rows = [rng.sample('abc', rng.randint(1, 3)) for _ in range(rng.choice((2, 3, 4)))]
            totals = rng.sample(range(1, 8), len(rows))
            for shuffled in [True, False]:
                self.assertEqual(numerals.supports(rows, totals, shuffled=shuffled), brute(rows, totals, shuffled))

    def test_mixed_radix_matches_small_full_system_enumeration(self):
        rng = Random(802)
        for _ in range(60):
            totals = rng.sample(range(1, 12), 4)
            rows = [rng.sample('abcdef', rng.randint(1, 2)) for _ in totals]
            got = numerals.mixed_radix(rows, totals) or []
            self.assertEqual(sorted(got), brute_places(rows, totals))

    def test_nondecimal_place_values_and_zero_omission(self):
        rows = [['u'], ['t'], ['p'], ['p', 'u'], ['q', 'p', 't'], ['q'], ['q', 't']]
        totals = [1, 2, 4, 5, 18, 12, 14]
        systems = numerals.mixed_radix(rows, totals)
        self.assertIn(([1, 4, 12], {'u': (1, 1), 't': (1, 2), 'p': (4, 1), 'q': (12, 1)}), systems)
        self.assertIsNone(numerals.mixed_radix(rows, totals, limit=1))
        self.assertIsNone(numerals.supports([['x'], ['y'], ['x', 'y']], [1, 3, 4], shuffled=True, limit=3))

    def test_repeated_terms_powers_and_unknown_chunks_remain_conditional(self):
        group = '''The squares of the numbers 1 to 4 are spelt out in arbitrary order:
la
mu
sa plus la
pa plus mu
Write in numerals: sa plus unknown.'''
        item = calculation.for_prompt(group)
        self.assertIsNone(item.value)
        facts, = item.facts['hypotheses']
        self.assertEqual(facts['separator'], 'plus')
        self.assertEqual(facts['unseen_parts'], ['unknown'])
        self.assertNotIn('conditional_sum', facts)
        self.assertIsNone(calculation.for_prompt(group.replace('1 to 4', '1 to 5')))
        self.assertIsNone(calculation.for_prompt(group.replace('la\nmu', 'la\nla')))
        self.assertIsNone(calculation.for_prompt(group + '\nTranslate another sentence.'))

    def test_no_instruction_or_final_answer_from_a_hypothesis(self):
        task = PAIRED.replace('mi', 'PRIVATE')
        client = Client(text('result'))
        result = answer.answer(task, compute=True, client=client)
        self.assertEqual(result['skill'], 'infer-examples')
        self.assertEqual(result['usage']['local_checks'], 1)
        self.assertNotIn('PRIVATE', client.calls[0]['instructions'])
        self.assertIsNone(calculation.for_prompt(task).value)
        self.assertIsNone(calculation.for_prompt(task + '\nNo calculator.'))

    def test_ambiguous_and_malformed_tables(self):
        for prompt in (PAIRED.replace('2', '1'), PAIRED.replace('mi | 1', 'mi | word'),
                       PAIRED.replace('mi | 1', 'mi | 1 | 2'), PAIRED.replace('sa | 6', 'to | 6'),
                       PAIRED + '\nWrite out: 7'):
            self.assertIsNone(numerals.infer(prompt))
        for totals in ([1, 1, 2], [1, 2, -3], [1, 2], [1, 2, 10001]):
            self.assertIsNone(numerals.mixed_radix([['a'], ['b'], ['c']], totals))
            self.assertIsNone(numerals.supports([['a'], ['b'], ['c']], totals, shuffled=True))
        self.assertEqual(numerals._overlap(['tea\u0301', 'tea\u0300'], [1, 2]), [])
