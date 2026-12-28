"""Composition of number words from the prompt, including omitted places."""

from random import Random
from unittest import TestCase

from rivet import calculation, numerals
from tools.reasoning_route import NeedsModel, route


EXAMPLES = [('na', 1), ('ri', 2), ('ši', 3), ('ta', 4), ('fu', 5), ('fu con na', 6),
            ('fu con ri', 7), ('mek con na', 11), ('mek con ši', 13), ('mek con ta', 14)]


def question(ask='Spell out in the same notation: 12.', items=EXAMPLES):
    return ('Numerals in another language:\n' + '\n'.join(f'{s} | {n}' for s, n in items) + '\n'
            + ask + '\nGive only the final answer.')


class WordComposition(TestCase):
    def test_two_place_systems_can_still_give_one_spelling(self):
        problem = question()
        item = calculation.for_prompt(problem)
        self.assertIsNone(item.value)
        self.assertEqual(item.facts['place_hypotheses'][0]['systems'], 2)
        self.assertEqual(route(problem), 'mek con ri')
        self.assertGreaterEqual(item.facts['reconstructed_rows'], 2)
        self.assertIn('assumption', item.facts)
        self.assertEqual(route(question('Write in numerals: mek con ri.')), '12')

    def test_round_trip_with_distinct_radices_and_orders(self):
        rng = Random(831)
        for base in range(4, 10):
            words = rng.sample(['lu', 'va', 'jo', 'ÿa', 'dʒi', 'te', 'pa', 'o\u0300'], base - 1)
            rows = [(w, i) for i, w in enumerate(words, 1)] + [('ko', base)]
            rows.extend(('ko en ' + w, base+i) for i, w in enumerate(words, 1) if i != 2)
            rng.shuffle(rows)
            with self.subTest(base=base):
                value = base + 2
                spelled = 'ko en ' + words[1]
                self.assertEqual(route(question(f'Write out in words: {value}.', rows)), spelled)
                self.assertEqual(route(question('Write in numerals: ' + spelled + '.', rows)), str(value))

    def test_conflict_unknown_digits_and_extrapolation_need_a_model(self):
        for prompt in [question('Write out in words: 99.'), question('Write in numerals: ri con mek.'),
                       question('Write in numerals: mek con zed.'), question('Write in numerals: ri con ri.'),
                       question('Write in numerals: 12.'), question('Write out in words: 8.', EXAMPLES[:7]),
                       question(items=EXAMPLES + [('we', 12), ('li con na', 10)]),
                       question().replace('12.', '12 and 8.'), question() + '\nShow the reasoning.',
                       question() + '\nDo not use tools.']:
            with self.subTest(problem=prompt[-112:]), self.assertRaises(NeedsModel):
                route(prompt)

    def test_no_vote_if_any_valid_system_cannot_parse(self):
        first = ([1, 5], {'five': (5, 1), 'two': (1, 2)})
        second = ([1, 4], {'five': (4, 1), 'two': (1, 2)})
        self.assertEqual(numerals.compose([first], 7), ('five', 'two'))
        self.assertIsNone(numerals.compose([first, second], 7))
        self.assertIsNone(numerals.compose([], 7))
        self.assertIsNone(numerals.compose([first], 0))
