"""Inductive decisions must remain distinguishable from facts in the transitive closure."""

from random import Random
from unittest import TestCase

from rivet import answer, calculation, constraints
from rivet.precedence import Order
from tools.reasoning_route import Disconnected, NeedsModel


def grammar(rows, choices, query='Choose all that use the correct adjective order.'):
    examples = ' '.join(f'({i}) {value} coat' for i, value in enumerate(rows, 1))
    options = '\n'.join(f'({chr(65 + i)}) {value} trash can' for i, value in enumerate(choices))
    return ('In an invented language, these have correct adjective order:\n' + examples + '\n' + query +
            '\n' + options + '\nReturn a concatenation. Give only the final answer.')


class GrammarInduction(TestCase):
    def test_decompose_only_disjoint_strict_chains(self):
        self.assertEqual(Order(['ab', 'bc', 'ed']).independent_chains(), (('a','b','c'), ('e','d')))
        for rows in (['ba','bc'], ['a','bc'], ['ab', 'ac', 'bd', 'cd'], []):
            self.assertFalse(Order(rows).independent_chains(), rows)

    def test_implicit_predictions_are_marked_and_leave_strict_mode_unchanged(self):
        rng = Random(187)
        words = ['blue', 'large', 'wooden', 'old', 'nice', 'square', 'french', 'running']
        for _ in range(60):
            a, b, c, d, e, f = rng.sample(words, 6)
            rows = [a+' '+b, b+' '+c, d+' '+e, e+' '+f]
            rng.shuffle(rows)
            expected = [a+' '+c, d+' '+e+' '+f]
            choices = expected + [c+' '+a, ' '.join([a,d,b,e,c,f])]
            rng.shuffle(choices)
            labels = ''.join(chr(65+i) for i, v in enumerate(choices) if v in expected)
            text = grammar(rows, choices)
            strict = calculation.for_prompt(text)
            self.assertIsNone(strict.value)
            self.assertEqual(calculation.direct_result(text, constraints.directives(text), strict), labels)
            self.assertEqual(strict.facts['compatible_total_orders'], 20)
            self.assertEqual(strict.facts['total_orders_by_answer_set'][labels], 19)
            result = answer.answer(text, local_first=True, client=Disconnected())
            self.assertEqual(result['answer'], labels)
            self.assertEqual(result['usage']['calls'], 0)
            self.assertEqual(result['calculation']['method'], 'adjective grammar induction')
            self.assertIn('assumption', result['calculation']['facts'])

    def test_no_prediction_for_unseen_classes_ties_or_questions_about_possibility(self):
        pairs = ['nice large', 'old wooden']
        options = ['nice large', 'old nice wooden large']
        for question in [grammar(pairs, ['nice large', 'old blue']),
                         grammar(pairs, ['nice large', 'old nice']),
                         grammar(pairs, ['old nice wooden large', 'wooden nice old']),
                         grammar(pairs, options, 'Choose all that could have correct adjective order.'),
                         grammar(pairs, options, 'Assume a total order. Choose all with correct adjective order.'),
                         grammar(pairs, options).replace('an invented language', 'the set below'),
                         grammar(pairs, options) + ' Explain your reasoning.']:
            self.assertIsNone(calculation.direct_result(question, constraints.directives(question),
                                                        calculation.for_prompt(question)))
            with self.subTest(question=question), self.assertRaises(NeedsModel):
                answer.answer(question, local_first=True, client=Disconnected())
