"""Domain checks must respect format, execution permissions and the original budget."""

import json
import unittest
from unittest.mock import patch

from rivet import answer, constraints, quantitative
from rivet.provider import Failure
from tests.test_answer import Client, call, text


MATH = ('A bag contains 16 red and 12 green tokens. Two tokens are chosen at random without replacement. '
        'Write the probability that they have the same colour as a reduced fraction. '
        'Find the sum of its numerator and denominator. Return only the final integer.')
FIGURE = ('How many series have a higher average in panel B than in panel A?\n'
          '* Your final answer must be an exact integer.')
CHOICES = ('Which statement is false?\nA. North is opposite south\nB. East is opposite west\n'
           'C. East is opposite north\nD. West is left of north on this map\n'
           'Reply only with the letter of the correct option.')
IMAGE = b'\x89PNG\r\n\x1a\nfigure'


class Quantitative(unittest.TestCase):
    def test_check_methods_are_specific_and_contain_no_data(self):
        for keyword, evidence in [('permutations', 'enumeration'), ('A triangle', 'coordinate model'),
                                  ('prime factors', 'residues'), (r'Find the roots of $\sqrt{x}$', 'Substitute')]:
            task = keyword + ' PRIVATE' * 14 + '. Return only an integer.'
            check = quantitative.guidance(task, 'calculate')
            self.assertIn(evidence, check.compute)
            self.assertNotIn('PRIVATE', str(check))
        self.assertIsNone(quantitative.guidance(MATH + ' Explain the result.', 'calculate'))
        self.assertIsNone(quantitative.guidance('Return only an integer. How many roots?', 'calculate'))
        self.assertIsNone(quantitative.guidance(CHOICES.replace('false', 'true'), 'choose'))
        self.assertIsNone(quantitative.guidance(CHOICES.replace('false', '"false"'), 'choose'))

    def test_numerical_check_uses_original_text_and_a_fresh_attempt(self):
        code = ('from fractions import Fraction\nfrom math import comb\n'
                'p=Fraction(comb(16,2)+comb(12,2),comb(28,2))\nprint(p.numerator+p.denominator)')
        client = Client(text('121'), call(code), text('94'))
        events = []
        result = answer.answer(MATH, client=client, compute=True, limit=3, emit=events.append)
        self.assertEqual(result['answer'], '94')
        first, review, final = client.calls
        self.assertEqual(first['input'], review['input'])
        self.assertNotIn('121', str(review))
        self.assertIn('recurrence', review['instructions'])
        self.assertEqual(json.loads(final['input'][-1]['output']), dict(ok=True, output='94\n'))
        self.assertEqual([r['kind'] for r in events], ['compute_review', 'compute'])
        self.assertNotIn('tools', final)
        self.assertEqual(answer.answer(MATH, compute=True, client=Client(text('94'), text('not an integer')))
                         ['answer'], '94')

    def test_single_pass_on_no_permission_short_budget_or_completed_computation(self):
        for opts in (dict(limit=1), dict(limit=2), dict(seconds=70), dict(compute=False)):
            client = Client(text('94'))
            answer.answer(MATH, client=client, **{'compute': True, **opts})
            self.assertEqual(len(client.calls), 1)
        client = Client(call('print(94)'), text('94'))
        answer.answer(MATH, client=client, compute=True)
        self.assertEqual(len(client.calls), 2)
        self.assertNotIn('Use compute', client.calls[-1]['instructions'])
        client = Client(text('94'))
        answer.answer(MATH + ' Do not use tools.', client=client, compute=True)
        self.assertNotIn('tools', client.calls[0])

    def test_chart_audit_reuses_the_original_figure_and_respects_decimal_precision(self):
        for task, first, better in [(FIGURE, '2', '3'),
                                    (FIGURE.replace('an exact integer', 'a number with 2 decimal places'),
                                     '1.80', '1.85')]:
            for options in [dict(image=IMAGE), dict(skill='read-chart')]:
                client = Client(text(first), text(better))
                result = answer.answer(task, client=client, limit=2, **options)
                self.assertEqual(result['answer'], better)
                self.assertEqual(client.calls[0]['input'][0], client.calls[1]['input'][0])
                self.assertIn('denominator', client.calls[1]['input'][-1]['content'])
                self.assertNotIn('tools', client.calls[1])
                if 'image' in options:
                    self.assertEqual(client.calls[1]['input'][0]['content'][1], answer.image_part(IMAGE))
        self.assertTrue(constraints.diagnostics(FIGURE, '3.1'))
        self.assertFalse(constraints.diagnostics(FIGURE + '\nExplain the reasoning.', 'There are three.'))
        self.assertFalse(constraints.diagnostics('Describe "Your final answer must be an exact integer."', 'OK'))
        client = Client(text('2'), text('none'))
        self.assertEqual(answer.answer(FIGURE, image=IMAGE, client=client)['answer'], '2')

    def test_exception_review_accepts_only_a_visible_label(self):
        for revision, expected in [('C', 'C'), ('Q', 'B'), ('All four', 'B')]:
            client = Client(text('B'), text(revision))
            events = []
            result = answer.answer(CHOICES, client=client, limit=2, emit=events.append)
            self.assertEqual(result['answer'], expected)
            self.assertEqual(events[0], dict(kind='answer_check', skill='choose'))
            self.assertIn('counterexample', client.calls[1]['input'][-1]['content'])
            self.assertNotIn('tools', client.calls[1])

    def test_initial_format_errors_and_refusal_have_priority(self):
        client = Client(text('three'), text('3'))
        self.assertEqual(answer.answer(FIGURE, image=IMAGE, client=client)['answer'], '3')
        self.assertIn('expected only an integer', str(client.calls[1]['input'][-1]))
        for script in [(text('No', 'refusal'),), (text('3'), text('No', 'refusal'))]:
            self.assertEqual(answer.answer(FIGURE, image=IMAGE, client=Client(*script))['answer'], 'No')
        for opts in [dict(limit=1), dict(seconds=30)]:
            self.assertEqual(answer.answer(FIGURE, image=IMAGE, client=Client(text('3')), **opts)['answer'], '3')
        client = Client()
        with patch.object(client, 'respond', side_effect=[{'output': [text('3')]}, Failure('rate', 'http_429')]):
            result = answer.answer(FIGURE, image=IMAGE, client=client)
        self.assertEqual(result['answer'], '3')
        self.assertEqual(result['usage']['failed_reviews'], 1)
