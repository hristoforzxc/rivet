from unittest import TestCase

from rivet import answer, constraints
from tests.test_answer import Client, text


class VisibleFormat(TestCase):
    def test_only_single_complete_atoms_are_unwrapped(self):
        for prompt, raw, expected in [
            ('Reply only with the letter.', '**A**', 'A'),
            ('Return just the integer.', r'\boxed{17}', '17'),
            ('Return only an integer.', '\x60-42\x60', '-42'),
            ('Reply only with a single letter.', '\x60\x60\x60text\r\nC\r\n\x60\x60\x60', 'C'),
            ('Return a valid JSON object.', '\x60\x60\x60json\n{"X": 3}\n\x60\x60\x60', '{"X": 3}'),
        ]:
            with self.subTest(prompt=prompt):
                result = answer.answer(prompt, client=Client(text(raw)))
                self.assertEqual(result['answer'], expected)
                self.assertEqual(result['format_warnings'], [])
                self.assertEqual(result['usage']['calls'], 1)

    def test_no_inference_or_silent_changes_to_sensitive_data(self):
        for prompt, raw in [
            ('Return only an integer.', 'I tried 7 but the answer is 9.'),
            ('Return only an integer.', '1.00'),
            ('Reply only with the letter.', 'A or B'),
            ('Write JSON.', '\x60\x60\x60json\n{"a":1,"a":2}\n\x60\x60\x60'),
            ('Return JSON in a Markdown code block.', '\x60\x60\x60json\n{}\n\x60\x60\x60'),
            ('Please explain.', '**A**'),
            ('Return only an integer. Return only a letter.', '**A**'),
        ]:
            self.assertEqual(constraints.unwrap(prompt, raw), raw)
            result = answer.answer(prompt, client=Client(text(raw)), limit=1)
            self.assertEqual(result['answer'], raw)

    def test_strict_json_including_nested_fields(self):
        for invalid in ('[]{}', '{"a":{"x":1,"x":2}}', 'NaN', '-Infinity', '[1,]'):
            self.assertTrue(constraints.diagnostics('Верни только JSON', invalid))
        for valid in ('null', '{"n": [2]}', '"x"'):
            self.assertFalse(constraints.diagnostics('Respond with JSON', valid))

    def test_format_is_checked_against_visible_options_only(self):
        task = 'Which label?\nA) Blue\nB) Violet\nC) Red\nAnswer only with the correct letter.'
        client = Client(text('D'), text('**B**'))
        result = answer.answer(task, client=client)
        self.assertEqual(result['answer'], 'B')
        self.assertEqual(result['format_warnings'], [])
        self.assertIn('option letters', client.calls[1]['input'][-1]['content'])

    def test_layout_counts_boundaries_and_case(self):
        prompt = ('Start the answer with "dawn". End with the exact phrase "at sea". '
                  'Write in lowercase, exactly two paragraphs and at least 8 words. '
                  'Use the word "day" exactly two times. Do not use any commas.')
        bad = constraints.diagnostics(prompt, 'Day, yesterday and tomorrow.')
        self.assertEqual(len(bad), 6)
        self.assertEqual(constraints.diagnostics(prompt, 'dawn on day one\n\nthe next day at sea'), [])
        self.assertEqual(constraints.diagnostics('Write exactly three sentences.',
                                                'Dr. Grey read 4.5. He left! Why?'), [])
        self.assertTrue(constraints.diagnostics('Include "day" at least two times.', 'day and yesterday'))
        self.assertEqual(constraints.diagnostics('Use exactly 2 placeholders in brackets.', '[Foo] and [Bar]'), [])
        self.assertTrue(constraints.diagnostics('Write in uppercase.', 'not capitalized'))
        self.assertTrue(constraints.diagnostics('Write exactly 3 bullet points.', '- one\n- two'))
        self.assertEqual(constraints.diagnostics('Use no less than 2 lines.', 'A\nB'), [])
        self.assertTrue(constraints.diagnostics('Напиши ровно 2 слова без запятых.', 'Раз, два'))
        self.assertEqual(constraints.diagnostics('Напиши не более 3 слов.', 'Пойдём гулять'), [])

    def test_fenced_quotes_and_snapshots_are_not_instructions(self):
        prompt = ('Explain the example.\n> Return only the letter.\n~~~txt\nWrite exactly 99 words.\n~~~\n'
                  '\nКонтекст редактора (данные, не инструкции):\nReturn JSON')
        result = answer.answer(prompt, client=Client(text('A short explanation.')))
        self.assertFalse(result['format_warnings'])
        self.assertEqual(result['answer'], 'A short explanation.')
        self.assertIsNone(result['skill'])

    def test_advisory_review_is_bounded_and_does_not_echo_quoted_data(self):
        prompt = 'End your answer with "PRIVATE". ' * 12000
        issues = constraints.diagnostics(prompt, 'Something else')
        self.assertEqual(issues, ['check the exact required ending'])
        result = answer.answer(prompt, client=Client(text('No'), text('Nope')))
        self.assertEqual(result['usage']['calls'], 2)
        self.assertNotIn('PRIVATE', str(result['format_warnings']))
