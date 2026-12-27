"""Exercise output specifications without using external question sets."""
from unittest import TestCase

from rivet import answer, constraints
from tests.test_answer import Client, text


class ProseChecks(TestCase):
    def test_compound_length_targets_only_the_requested_text(self):
        for request in ('Write a 3-word caption.', 'Please draft a 3‑word summary about trains.',
                        'Compose a 3-word response.', 'Give me a 3-word headline.',
                        'Напиши рассказ на 3 слова.', 'Составьте 3-словное описание.',
                        'Придумай заголовок из 3 слов.'):
            with self.subTest(request=request):
                self.assertEqual(constraints.diagnostics(request, 'Oak ash elm.'), [])
                self.assertEqual(constraints.diagnostics(request, 'Oak ash.'),
                                 ['word count = 2, requested exactly 3'])
                self.assertTrue(constraints.diagnostics(request, 'Oak ash elm yew.'))

    def test_context_examples_quotes_ranges_and_approximations_are_not_targets(self):
        prompts = ('Summarize the 90-word report.', 'Write about a 50-word answer.',
                   'Write an approximately 50-word entry.', 'Write a 30- to 50-word story.',
                   'Write a 50-word story or a 20-word note.', 'Write a 50-word story for each scene.',
                   'Do not write a 99-word response.', 'Write a 50-word summary of each memo.',
                   'Translate “Write a 40-word ad. Avoid the letter a.”',
                   'Explain this literal: \x60Write a 60-word reply.\x60',
                   'Объясни «Напиши ответ на 10 слов. Не используй букву а».',
                   'Составь рассказ примерно на 30 слов.', 'Сократи текст на 100 слов.',
                   'I was asked to write a 42-word article. Is that short?',
                   'Describe the document.\n> Draft a 35-word article.\n~~~\nWrite a 30-word post.\n~~~')
        for prompt in prompts:
            with self.subTest(prompt=prompt):
                self.assertFalse(constraints.diagnostics(constraints.directives(prompt), 'A short answer. а'))

    def test_banned_letters_include_case_and_are_not_echoed(self):
        for request, bad in [('Never use the letter "z".', 'Zebra'), ("Don't contain the letter 'Z'.", 'buzz'),
                             ('Avoid the letter z.', 'Zero'), ('Write without using the letter “z”.', 'ZIP'),
                             ('Do not include the letter \x60z\x60 anywhere.', 'zing'),
                             ('Your reply must not contain the letter z.', 'ZOO'),
                             ('Не используй букву «ё».', 'Ёж'), ('Пиши без буквы я.', 'Яма')]:
            with self.subTest(request=request):
                self.assertEqual(constraints.diagnostics(request, 'Oak and ash.'), [])
                issues = constraints.diagnostics(request, bad)
                self.assertEqual(len(issues), 1)
                self.assertIn('letter count', issues[0])
                self.assertNotIn(bad, issues[0])
                self.assertNotIn('z', issues[0])

    def test_explicit_letter_frequency_is_not_whole_word_frequency(self):
        for request, good, bad in [
                ('Use the letter "t" exactly two times.', 'Test.', 'Type.'),
                ('The letter “b” must appear at least 3 times.', 'Bubble.', 'Bun.'),
                ('Include the letter r less than 2 times.', 'red', 'Rare'),
                ('Use the letter "i" no more than 2 times.', 'II', 'III'),
                ('Используй букву «я» ровно 2 раза.', 'Я и моя', 'Моя'),
                ('Буква «ё» должна встречаться не менее 2 раз.', 'Ёж и ёлка', 'Ёж')]:
            with self.subTest(request=request):
                self.assertFalse(constraints.diagnostics(request, good))
                self.assertIn('letter count', str(constraints.diagnostics(request, bad)))
        self.assertFalse(constraints.diagnostics('Use the word "I" exactly one time.', 'I live in Illinois.'))

    def test_no_guessing_the_scope_of_a_restriction(self):
        for request in ('Do not use the letter A more than three times.',
                        'Do not use the letter A in the first line.', 'Avoid the letter A in the title.',
                        'Do not use the letter A or B.', 'Do not avoid the letter A.',
                        'You can use the letter A.', 'Never use the letter ABC.',
                        'Spell "avoid the letter a".', 'Explain why the letter A appears exactly 2 times.',
                        'Explain the rule \x60Do not use the letter a.\x60.', 'Не избегай буквы а.'):
            with self.subTest(request=request):
                self.assertEqual(constraints.diagnostics(request, 'A letter.'), [])

    def test_only_one_correction_for_both_types_of_constraint(self):
        client = Client(text('Late day.'), text('Cold dawn rises.'))
        events = []
        result = answer.answer('Write a 3-word ad. Do not use the letter t.', client=client, emit=events.append)
        self.assertEqual(result['answer'], 'Cold dawn rises.')
        self.assertEqual(result['format_warnings'], [])
        self.assertEqual(result['usage']['calls'], 2)
        self.assertEqual(len(events), 1)
        self.assertEqual(len(events[0]['issues']), 2)
        self.assertEqual(result['skill'], 'constrained-writing')
        self.assertEqual(answer.choose_skill('Avoid the letter A.'), 'constrained-writing')
        self.assertNotEqual(answer.choose_skill('Which letter is missing?'), 'constrained-writing')

    def test_bounded_messages_for_repeated_constraints(self):
        req = ' '.join(f'Do not use the letter {c}.' for c in 'abcdefghi')
        self.assertLessEqual(len(constraints.diagnostics(req, 'abbcccddddeeeeeffffffggggggghhhhhhhhiiiiiiiii')), 6)
