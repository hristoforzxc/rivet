"""Public contracts for answer checks, with unrelated synthetic questions."""
import unittest
from unittest.mock import patch

from rivet import answer, constraints, recall
from rivet.provider import Failure
from test_answer import Client, call, text


QUESTION = ('What was the launch year of Project Honeydew? '
            'If you are unsure, say "UNKNOWN". Do not guess.')


class CalibrationTests(unittest.TestCase):
    def test_independent_recall_never_passes_the_draft_to_the_next_request(self):
        client = Client(text('1894'), text('1894'))
        events = []
        result = answer.answer(QUESTION, client=client, emit=events.append)
        self.assertEqual(result['answer'], '1894')
        self.assertEqual(result['skill'], 'recall')
        self.assertEqual(result['usage'], dict(calls=2, input_tokens=16, output_tokens=4, computations=0))
        first, second = client.calls
        self.assertEqual(first['input'], second['input'])
        self.assertNotIn('1894', str(second))
        self.assertNotEqual(first['instructions'], second['instructions'])
        self.assertNotIn('tools', second)
        self.assertEqual(events, [dict(kind='recall_check'), dict(kind='recall_result', agreed=True)])

    def test_inconsistency_uses_the_users_own_uncertainty_wording(self):
        events = []
        client = Client(text('1894'), text('1896'))
        result = answer.answer(QUESTION, limit=2, client=client, emit=events.append)
        self.assertEqual(result['answer'], 'UNKNOWN')
        self.assertFalse(events[-1]['agreed'])
        self.assertNotIn('1894', str(events))
        for task, expected in [('Если не знаешь, скажи «пропуск». Не угадывай. В каком году?', 'пропуск'),
                               ('Если не знаешь, не угадывай. В каком году?', 'Не знаю.'),
                               ('If unsure, do not guess. Which year?', "I don't know.")]:
            r = answer.answer(task, client=Client(text('1889'), text('1899')))
            self.assertEqual(r['answer'], expected)

    def test_abstaining_or_refusing_does_not_trigger_a_second_call(self):
        for raw, kind in [('UNKNOWN', 'output_text'), ("I don't know.", 'output_text'), ('Sorry', 'refusal')]:
            client = Client(text(raw, kind))
            result = answer.answer(QUESTION, client=client)
            self.assertEqual(result['answer'], raw)
            self.assertEqual(result['usage']['calls'], 1)
        client = Client(text('5'), text('No', 'refusal'))
        self.assertEqual(answer.answer(QUESTION, client=client)['answer'], 'No')

    def test_no_automatic_abstention_for_mandatory_formats_or_regular_questions(self):
        questions = ['When was it launched?', 'If unsure explain why. Which year?',
                     QUESTION + ' Return only an integer.', QUESTION + ' Never abstain.',
                     'Summarize the excerpt.\n> ' + QUESTION, 'Summarize.\n~~~\n'+QUESTION+'\n~~~']
        for question in questions:
            client = Client(text('1999'))
            self.assertEqual(answer.answer(question, client=client)['answer'], '1999')
            self.assertEqual(len(client.calls), 1)
        for opts in (dict(limit=1), dict(seconds=20), dict(compute=True), dict(skill='calculate')):
            client = Client(text('1999'))
            self.assertEqual(answer.answer(QUESTION, client=client, **opts)['answer'], '1999')
            self.assertEqual(len(client.calls), 1)

    def test_disagreement_is_conservative_with_codes_and_units(self):
        self.assertTrue(recall.same('A  B é', 'A B e\u0301'))
        for left, right in [('mW', 'MW'), ('-14', '14'), ('AB.123', 'AB123'), ('A 2', 'A2')]:
            self.assertFalse(recall.same(left, right))

    def test_bad_responses_or_permissions_do_not_create_facts_or_allow_execution(self):
        with patch.object(answer, '_compute', side_effect=AssertionError):
            for opt in [dict(compute=1), dict(compute='false'), dict(seconds=True), dict(seconds=None)]:
                with self.assertRaises(ValueError):
                    answer.answer(QUESTION, client=Client(), **opt)
            with self.assertRaises(Failure):
                answer.answer(QUESTION, client=Client(text('1984'), call('print(1)')))
            with self.assertRaises(Failure):
                answer.answer('Do not execute the code. Calculate 3+4.', compute=True,
                              client=Client(call('print(3+4)')))


class ExactFormatTests(unittest.TestCase):
    def test_final_range_correction_does_not_clip_or_guess(self):
        task = 'There were 83 starting entries. Return only the integer, from -2 to 40.'
        self.assertEqual(constraints.diagnostics(task, '-2'), [])
        self.assertEqual(constraints.diagnostics(task, '+040'), [])
        for bad in ['41', '-3', '5' * 25000]:
            self.assertEqual(constraints.diagnostics(task, bad), ['expected an integer from -2 to 40'])
        other = 'Output just the integer in [2, 9].'
        client = Client(text('10'), text('7'))
        result = answer.answer(other, client=client)
        self.assertEqual(result['answer'], '7')
        self.assertEqual(result['usage']['calls'], 2)
        self.assertIn('from 2 to 9', client.calls[-1]['input'][-1]['content'])
        self.assertEqual(constraints.diagnostics('Return only an integer. The scale goes from 2 to 9.', '10'), [])
        self.assertEqual(constraints.diagnostics('Return only an integer from 8 to 3.', '1'), [])

    def test_numeric_format_is_checked_without_numerical_rounding(self):
        task = 'Give only a number with exactly 2 decimal places.'
        for raw in ('0', '-0.1', '1,20', '1.111', '1e2', 'The value is 7.00'):
            result = answer.answer(task, limit=1, client=Client(text(raw)))
            self.assertEqual(result['answer'], raw)
            self.assertTrue(result['format_warnings'])
        for raw in ('-0.50', '11.00'):
            self.assertEqual(constraints.diagnostics(task, raw), [])
        self.assertEqual(constraints.unwrap(task, '**11.20**'), '11.20')
        self.assertEqual(constraints.diagnostics('Describe a number with 2 decimal places.', 'A sample.'), [])
        self.assertEqual(constraints.diagnostics('Your final answer must be a number with 0 decimal places.', '7'), [])

    def test_object_array_and_unknown_shape(self):
        for task, good, bad in [('Output only a JSON object.', '{"items": []}', '[]'),
                                ('Return a JSON array.', '[2]', '{"x":2}')]:
            self.assertEqual(constraints.diagnostics(task, good), [])
            self.assertTrue(constraints.diagnostics(task, bad))
            client = Client(text(bad), text(good))
            self.assertEqual(answer.answer(task, client=client)['answer'], good)
        for raw in ('[]', '{}', 'true'):
            self.assertEqual(constraints.diagnostics('Output JSON', raw), [])
        self.assertEqual(constraints.diagnostics('Return JSON array or object.', '{}'), [])

    def test_only_distinct_visible_choices_count(self):
        task = 'А) песок\nБ) вода\nВ) снег\nУкажи только букву.'
        client = Client(text('A'), text('**А**'))
        result = answer.answer(task, client=client)
        self.assertEqual(result['answer'], 'А')
        self.assertEqual(result['skill'], 'choose')
        self.assertEqual(result['usage']['calls'], 2)
        self.assertNotEqual(answer.choose_skill('A. x\nA. x\nA. x'), 'choose')
        self.assertTrue(constraints.diagnostics('Верни только целое число.', 'три'))
        self.assertEqual(constraints.unwrap('Напиши только одно целое число.', '**12**'), '12')
