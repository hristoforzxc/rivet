"""An exact echo of one option has already identified the choice."""
from unittest import TestCase

from rivet import answer, constraints
from tests.test_answer import Client, text


OPTIONS = 'Which name fits?\nOptions:\n(A) Sara\n(B) Asha\n(C) Ivar\n'
FINAL = 'Give only the final answer.'


class OptionFormatTests(TestCase):
    def test_only_explicit_letter_requests_allow_verbatim_value_lookup(self):
        exact = OPTIONS + 'Return only a letter.'
        for task, raw, label in [(exact, 'Asha', 'B'), (exact, 'Ivar', 'C'),
                                 (exact.replace('Ivar', '17.5'), '17.5', 'C'),
                                 ('А. Тепло\nБ. Холодно\nВ. Сыро\nВерни только букву.', 'Тепло', 'А')]:
            client = Client(text(raw))
            result = answer.answer(task, client=client)
            self.assertEqual(result['answer'], label)
            self.assertEqual(len(client.calls), 1)
            self.assertEqual(result['format_warnings'], [])
        for case, raw in [(OPTIONS + FINAL, 'Asha'), (exact, 'ASHA'), (exact, 'Asha.'),
                          (exact, 'Asha because she called'), (exact.replace('Sara', 'Asha'), 'Asha'),
                          (exact.replace('Sara', 'ASHA'), 'Asha'), (exact.replace('Sara', 'C'), 'C'),
                          (exact.replace('Ivar', '(A) Ivar'), '(A) Ivar'), (exact, '(Z) Ivar'),
                          (exact + ' Explain.', 'Asha'), (exact.replace('(B)', 'B.'), 'Asha')]:
            self.assertEqual(constraints.unwrap(case, raw), raw)

    def test_single_choice_guidance_respects_other_formats_and_omits_option_text(self):
        task = 'Which caption is funniest?\n(A) SECRET1\n(B) SECRET2\n(C) SECRET3\n' + FINAL
        client = Client(text('(B)'), text('B'))
        result = answer.answer(task, client=client, compute=True)
        self.assertEqual(result['answer'], '(B)')
        self.assertEqual(len(client.calls), 2)
        for body in client.calls:
            self.assertIn('parenthesized label', body['instructions'])
            self.assertNotIn('SECRET', body['instructions'])
        for extra in ['Return the text.', 'Write the name.', 'Explain your choice.', 'Use Markdown.',
                      'Choose two answers.', 'Select all that apply.', 'Write in words.', 'Use JSON.',
                      'Give the answer as a number.', 'Напиши ответ словами.', 'Return only the letter.']:
            self.assertFalse(constraints.choice_hint(task + ' ' + extra), extra)
        for change in [task.replace(FINAL, ''), task.replace(FINAL, '"' + FINAL + '"'),
                       task.replace('(C)', '(A)'), task.replace('(B)', 'B.'),
                       task.replace('SECRET2', 'SECRET2\nextra'), OPTIONS.replace('Ivar', FINAL)]:
            self.assertFalse(constraints.choice_hint(change))

    def test_a_single_label_with_the_matching_option_is_unambiguous(self):
        for key, raw in [('A', '(A) Sara'), ('B', '(B) Asha'), ('C', '(C) Ivar')]:
            for instruction in ['Reply only with the correct letter.', 'Output just a single letter.']:
                self.assertEqual(constraints.unwrap(OPTIONS + instruction, raw), key)
            client = Client(text(raw))
            result = answer.answer(OPTIONS + FINAL, client=client)
            self.assertEqual(result['answer'], '(' + key + ')')
            self.assertEqual(len(client.calls), 1)
        self.assertEqual(constraints.unwrap(OPTIONS + 'Return only a letter.', '(A)'), 'A')
        self.assertEqual(constraints.unwrap(OPTIONS + 'Return only a letter.', 'B.'), 'B')
        self.assertEqual(constraints.unwrap(OPTIONS + FINAL, '(A)'), '(A)')

    def test_cyrillic_labels_and_numeric_choices(self):
        request = 'Выбери значение.\nА. +4\nБ. -4\nВ. 0\nУкажи только букву.'
        self.assertEqual(constraints.unwrap(request, 'А. +4'), 'А')
        self.assertEqual(constraints.unwrap(request, 'Б. +4'), 'Б. +4')
        self.assertEqual(constraints.unwrap(request, 'A. +4'), 'A. +4')
        prompt = 'Select the best set.\n(A) 4, 1\n(B) 2, 3\n(C) 5, 6\n' + FINAL
        self.assertEqual(constraints.unwrap(prompt, '(B) 2, 3'), '(B)')

    def test_explanations_conflicting_choices_and_unsupported_forms_survive(self):
        for raw in ['(A) Ivar', '(A) Sara because of her age.', '(Z) Asha', '(a) Sara', 'A',
                    'Sara', '(A) Sara\n(B) Asha', 'Maybe (A) Sara', '(A) Sara.', '(A) SARA']:
            self.assertEqual(constraints.unwrap(OPTIONS + FINAL, raw), raw)
        for prefix in ['Explain your answer.', 'Select all that apply.', 'Use the full text.',
                       'Choose two options.', 'Return a JSON object.', 'Include the option text.',
                       'Return a concatenation of all correct labels.', 'Поясни выбор.',
                       'List the names.', 'Provide the value, not the letter.', 'Use Markdown.']:
            self.assertEqual(constraints.unwrap(OPTIONS + prefix + ' ' + FINAL, '(A) Sara'), '(A) Sara', prefix)
        for task in [OPTIONS, OPTIONS + '(A) Adam\n' + FINAL, OPTIONS.replace('(B)', 'B.') + FINAL,
                     OPTIONS.replace('(B) Asha', 'Asha') + FINAL,
                     OPTIONS.replace('(A) Sara', '(A) Sara\n    Smith') + FINAL]:
            self.assertEqual(constraints.unwrap(task, '(A) Sara'), '(A) Sara')

    def test_only_one_format_correction_and_no_correction_on_a_refusal(self):
        prompt = OPTIONS + 'Reply only with the correct letter.'
        client = Client(text('(A) Ivar'), text('(C) Ivar'))
        r = answer.answer(prompt, client=client)
        self.assertEqual(r['answer'], 'C')
        self.assertEqual(r['usage']['calls'], 2)
        self.assertEqual(answer.answer(prompt, client=Client(text('(A) Sara', 'refusal')))['answer'], '(A) Sara')
