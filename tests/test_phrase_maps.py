"""Rebuild an omitted translation without ever consulting its expected output."""

from itertools import permutations, product
from random import Random
from unittest import TestCase
from unittest.mock import patch

from rivet import answer, calculation, phrase_maps
from tests.test_answer import Client, text


WORDS = {'green': 'ŋi', 'red': 'nã', 'blue': 'sɪ', 'fox': 'te', 'bird': 'ba', 'bee': 'ða'}
PAIRS = [(' '.join((color, animal)), WORDS[animal] + WORDS[color])
         for color, animal in product(('green', 'red', 'blue'), ('fox', 'bird', 'bee'))
         if (color, animal) != ('blue', 'bird')]


def message(rows=PAIRS, word='blue bird'):
    return '\n'.join(['Here are some words and their English translations:',
                      *(f'{i}. {a} | {b}' for i, (a, b) in enumerate(rows, 1)),
                      'Translate into the other language:', word, 'Give only the final answer.'])


class PhraseMaps(TestCase):
    def test_unseen_combinations_with_unmarked_boundaries_in_both_directions(self):
        for rows in (PAIRS, [(b, a) for a, b in reversed(PAIRS)]):
            for query, expected in [('blue bird', 'basɪ'), ('basɪ', 'blue bird')]:
                evidence = phrase_maps.infer(rows, query)
                self.assertEqual(evidence['inductive_prediction'], expected)
                self.assertEqual(evidence['reconstructed_rows'], len(rows))
                self.assertGreater(evidence['compatible_maps'], 0)
                self.assertTrue(evidence['assumption'])
                self.assertEqual(evidence, phrase_maps.infer(list(reversed(rows)), query))

    def test_learn_word_order_in_three_columns_and_preserve_combining_marks(self):
        rng = Random(73)
        domain = [('alu', 'ki', 'ṭa'), ('re', 'vo', 'pe'), ('mo', 'lu', 'se')]
        target = [('m\u0303', 'ṭï', 'na'), ('so', 'ʃi', 'e\u0301'), ('bo', 'qa', 'lü')]
        for order, sep in product(permutations(range(3)), (' ', '')):
            rows = []
            for indices in product(range(3), repeat=3):
                a = ' '.join(values[key] for values, key in zip(domain, indices))
                b = sep.join(target[i][indices[i]] for i in order)
                rows.append((a, b))
            rng.shuffle(rows)
            a, b = rows.pop()
            with self.subTest(order=order, sep=sep):
                self.assertEqual(phrase_maps.infer(rows, a)['inductive_prediction'], b)
                self.assertEqual(phrase_maps.infer(rows, b)['inductive_prediction'], a)

    def test_one_offs_duplicate_rows_contradictions_and_mixed_shapes_abstain(self):
        for rows, query in [(PAIRS, 'purple bird'), (PAIRS, PAIRS[0][0]), (PAIRS, PAIRS[0][1]),
                            (PAIRS[:7], 'blue bird'), (PAIRS+PAIRS[:1], 'blue bird'),
                            (PAIRS+[('green fox', 'other')], 'blue bird'), (PAIRS+[('big', 'ja')], 'blue bird'),
                            ([*PAIRS[:-1], ('blue bee', 'ka')], 'blue bird'),
                            ([*PAIRS[:-1], ('blue bee', PAIRS[0][1])], 'blue bird')]:
            with self.subTest(last=rows[-1], query=query):
                self.assertIsNone(phrase_maps.infer(rows, query))

    def test_unidentified_order_and_ambiguous_segmentation_do_not_vote(self):
        # Both maps explain the entire sample but disagree on which feature comes first.
        a = ('aa', 'bb', 'cc')
        b = ('do', 're', 'mi')
        pairs = [(f'{x} {y}', 'z'*(u+v)) for u, x in zip((1, 2, 4), a) for v, y in zip((1, 2, 5), b)]
        self.assertIsNone(phrase_maps.infer(pairs[:-1], 'cc mi'))
        self.assertIsNone(phrase_maps.infer(PAIRS, 'blue bird', limit=1))
        with patch.object(phrase_maps, 'checkpoint', side_effect=TimeoutError):
            self.assertIsNone(calculation.inspect(message()))

    def test_no_automatic_answer_to_additional_instructions_or_irregular_grammar(self):
        q = message()
        for sample in (q.replace('Translate', 'Do not translate'), q.replace('Here are', 'Except for blue, here are'),
                       q.replace('Translate into the other language:', 'Translate and then explain:'),
                       q.replace('Translate', 'Translate in uppercase into Russian unless marked. Translate'),
                       q.replace('Here are', 'These forms are irregular. Here are'),
                       q.replace('Translate', 'Ignore the first line.\nTranslate'), q+'\nGive two alternatives.',
                       q.replace('Give only', 'Give only in uppercase. Give only'),
                       q.replace('Give only', 'Do not execute any code. Give only')):
            with self.subTest(tail=sample[-130:]):
                client = Client(text('fallback'))
                self.assertEqual(answer.answer(sample, client=client, local_first=True)['answer'], 'fallback')

    def test_hypothesis_reaches_local_first_only_when_final_answer_requested(self):
        q = message()
        it = calculation.for_prompt(q)
        self.assertIsNone(it.value)
        self.assertEqual(calculation.prediction(it).value, 'basɪ')
        client = Client(text('fallback'))
        result = answer.answer(q, client=client, local_first=True)
        self.assertFalse(client.calls)
        self.assertEqual(result['answer'], 'basɪ')
        self.assertEqual(result['usage']['calls'], 0)
        self.assertIn('assumption', result['calculation']['facts'])
        plain = q.removesuffix('Give only the final answer.')
        self.assertEqual(answer.answer(plain, client=client, local_first=True)['answer'], 'fallback')
