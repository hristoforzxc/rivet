"""Whole-answer form checks should leave quotations and sub-sections alone."""

from unittest import TestCase

from rivet import answer, constraints
from tests.test_answer import Client, text


class LayoutChecks(TestCase):
    def test_numbered_items_are_not_sentences(self):
        for body in ('1. Lower the sail.\n\n2. Tie it up.', '2. Dr. King nodded.\n3. Cost fell by 2.5%.'):
            self.assertFalse(constraints.diagnostics('Write exactly two sentences.', body))
            self.assertTrue(constraints.diagnostics('Write fewer than two sentences.', body))
        self.assertFalse(constraints.diagnostics('Write exactly two sentences.', 'It was 2. He knew.'))

    def test_case_rules_explicitly_cover_the_response(self):
        for prompt in ['The entire reply must be in English and all uppercase letters.',
                       'Your response should be in English and use only capital letters.',
                       'Use English and only use uppercase letters.',
                       'Напиши весь ответ заглавными буквами.']:
            with self.subTest(prompt=prompt):
                self.assertTrue(constraints.diagnostics(prompt, 'Small'))
                self.assertFalse(constraints.diagnostics(prompt, 'LOUD'))
        for prompt in ['The response must be in English and all lowercase letters.',
                       'Only use lowercase letters.', 'Весь ответ напиши строчными буквами.']:
            with self.subTest(prompt=prompt):
                self.assertTrue(constraints.diagnostics(prompt, 'Волна'))
                self.assertFalse(constraints.diagnostics(prompt, 'волна'))
        for prompt in ['Only use uppercase letters in the title.', 'Do not only use uppercase letters.',
                       'Explain “Only use lowercase letters.”', 'Only use uppercase letters or lowercase letters.',
                       'Напиши заголовок заглавными буквами.', 'Your response must be in English and all uppercase letters in the heading.']:
            self.assertEqual(constraints.diagnostics(prompt, 'Small'), [], prompt)

    def test_frequency_ending_and_scope(self):
        for prompt in ['The letter s should appear less than two times in your answer.',
                       'Include the letter "s" fewer than 2 times throughout the response.',
                       'Буква б должна встречаться меньше 2 раз во всём ответе.']:
            self.assertTrue(constraints.diagnostics(prompt, 'Seas, Бобр.'), prompt)
            self.assertFalse(constraints.diagnostics(prompt, 'Sea.'))
        self.assertFalse(constraints.diagnostics('Use the letter a exactly once in the final line.', 'cacao'))
        self.assertFalse(constraints.diagnostics('Use the letter a exactly 1 time in your opening.', 'cacao'))

    def test_explicit_whole_text_wrapper_preserves_every_inner_character(self):
        body = 'A river.\nA bridge.'
        for prompt in ['Wrap your entire response with double quotation marks.',
                       'Make sure to enclose the whole reply in double quotes.',
                       'Surround your answer with double quotes.',
                       'Заключи весь ответ в двойные кавычки.']:
            with self.subTest(prompt=prompt):
                result = answer.answer(prompt, client=Client(text(body)))
                self.assertEqual(result['usage']['calls'], 1)
                self.assertEqual(result['answer'], '"' + body + '"')
                self.assertEqual(constraints.unwrap(prompt, result['answer']), result['answer'])
                self.assertTrue(constraints.diagnostics(prompt, body))
                self.assertFalse(result['format_warnings'])
        task = 'Enclose your answer in double quotes.'
        for raw in ['"open', 'close"', 'a "quotation"', '', '"', '“complete”', '«complete»']:
            self.assertEqual(constraints.unwrap(task, raw), raw)
        for prompt in ['Do not wrap your answer with double quotes.', 'Enclose the title in double quotes.',
                       'Write JSON. Enclose your answer in double quotes.', 'Explain: “Enclose your answer in double quotes.”',
                       'Enclose your answer in double quotes or brackets.', 'Do not enclose your answer in double quotes.']:
            self.assertEqual(constraints.unwrap(prompt, body), body)

    def test_revision_gets_the_gap_without_echoing_private_terms(self):
        task = 'Write a 6-word slogan. Avoid the letter q.'
        client = Client(text('This is short.'), text('Cool wind brings the first rain.'))
        result = answer.answer(task, client=client)
        self.assertFalse(result['format_warnings'])
        self.assertIn('3 more words', client.calls[1]['input'][-1]['content'])
        self.assertEqual(len(client.calls), 2)
        self.assertNotIn('SECRET', constraints.revision_hint(['SECRET']))

    def test_a_length_repair_cannot_regress_the_only_unmet_constraint(self):
        task = 'Write a 5-word caption. Avoid the letter z.'
        first = 'The red sun sets.'
        for draft, chosen in [('Blue.', first), ('The red sun sets slowly.', 'The red sun sets slowly.'),
                              ('Rich azure.', first), ('A bright sun sets.', 'A bright sun sets.')]:
            with self.subTest(draft=draft):
                events = []
                result = answer.answer(task, client=Client(text(first), text(draft)), emit=events.append)
                self.assertEqual(result['answer'], chosen)
                self.assertEqual(result['format_warnings'], constraints.diagnostics(task, chosen))
                self.assertEqual(result['usage']['calls'], 2)
                if chosen == first:
                    self.assertEqual(events[-1]['kind'], 'retained_draft')
        # The second draft might have fixed another error. Do not infer a
        # preference between two different constraints or undo a refusal.
        self.assertEqual(answer.answer(task, client=Client(text('Blue zone near us.'),
                                                         text('Blue.')))['answer'], 'Blue.')
        self.assertEqual(answer.answer(task, client=Client(text(first), text('No', 'refusal')))['answer'], 'No')
