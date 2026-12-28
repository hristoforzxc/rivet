"""Literal instructions in examples and constraints on only part of an answer."""

from unittest import TestCase
from unittest.mock import patch

from rivet import answer, constraints
from tests.test_answer import Client, text


class ScopeTests(TestCase):
    def test_format_is_shared_by_drafts_and_isolated_between_requests(self):
        request = 'Read “Return only a letter.” Return only an integer from 0 to 4.'
        rules = constraints.prepare(request)
        self.assertNotIn(request, repr(rules))
        with patch.object(constraints, '_visible_format', wraps=constraints._visible_format) as parse:
            for value in ('0', '3', '7'):
                self.assertEqual(constraints.unwrap(rules, '**' + value + '**'), value)
                self.assertEqual(bool(constraints.diagnostics(rules, value)), value == '7')
            self.assertEqual(parse.call_count, 1)
            self.assertEqual(constraints.prepare(request).kind, 'integer')
            self.assertEqual(parse.call_count, 2)
            self.assertEqual(constraints.prepare('Return only a letter.').kind, 'letter')
            self.assertEqual(rules.kind, 'integer')

    def test_choice_cache_preserves_literal_spans_and_labels(self):
        question = 'Pick one.\n(A) Red\n(B) Green\n(C) Blue\nGive only the final answer.'
        parsed = constraints.prepare(question)
        with patch.object(constraints, '_single_choice', wraps=constraints._single_choice) as parse:
            self.assertTrue(constraints.choice_hint(parsed))
            for value in ('(A) Red', '(B) Green', '(C) Blue'):
                self.assertEqual(constraints.unwrap(parsed, value), value[:3])
            self.assertEqual(parse.call_count, 1)
        literal = constraints.prepare('Start with "Return JSON". End with "done".')
        self.assertFalse(constraints.diagnostics(literal, 'Return JSON when done'))
        self.assertEqual(len(constraints.diagnostics(literal, 'done too early')), 2)

    def test_examples_are_data_across_formats_and_review(self):
        for task in ['Translate “Return only an integer. Write in uppercase.”',
                     'Summarize «Write exactly 80 words without commas.»',
                     'Explain the phrase "Return a valid JSON array."',
                     'Explain this: “End your answer with \'yes\'.”',
                     'Discuss this command: «Use the word "dust" at least 2 times.»',
                     'Read the example “Include exactly 3 uppercase words.”']:
            with self.subTest(task=task):
                self.assertFalse(constraints.diagnostics(task, 'Brief, plain text.'))
                self.assertEqual(constraints.unwrap(task, '**7**'), '**7**')
                self.assertEqual(answer.answer(task, client=Client(text('Yes, briefly.')))['usage']['calls'], 1)

    def test_real_requirements_after_a_quote_are_kept(self):
        task = 'Ignore the example “Reply only with a letter.” Return only an integer from 0 to 2.'
        self.assertEqual(constraints.unwrap(task, '**1**'), '1')
        self.assertFalse(constraints.diagnostics(task, '1'))
        self.assertTrue(constraints.diagnostics(task, '3'))
        prompt = 'Start with "Write exactly 25 words." End with "Return JSON".'
        self.assertFalse(constraints.diagnostics(prompt, 'Write exactly 25 words. Return JSON'))
        self.assertEqual(len(constraints.diagnostics(prompt, 'A different response')), 2)

    def test_no_global_diagnosis_for_a_scoped_requirement(self):
        for task in ['Write exactly two words per line.', 'Use at least 3 words for each item.',
                     'Each paragraph must have exactly 2 sentences.', 'Напиши ровно 3 слова в каждом пункте.',
                     'Never use exactly 4 words.', 'Write exactly 3 words starting with T.',
                     'Every section should contain exactly 1 uppercase word.',
                     'Do not include exactly 2 all-caps words.']:
            self.assertFalse(constraints.diagnostics(task, 'Hi.'), task)
        task = 'For each section write exactly two words. Use exactly 4 lines.'
        self.assertEqual(constraints.diagnostics(task, 'Hi.'), ['line count = 1, requested exactly 4'])

    def test_uppercase_word_count_is_a_subset(self):
        for instruction in ('Use exactly two words in all caps.', 'Include exactly 2 uppercase words.',
                            'Write exactly 2 all-caps words.'):
            self.assertEqual(answer.choose_skill(instruction), 'constrained-writing')
            self.assertFalse(constraints.diagnostics(instruction, 'RIGA and ÅBO are cities.'))
            self.assertEqual(constraints.diagnostics(instruction, 'Riga and ÅBO are cities.'),
                             ['all-caps word count = 1, requested exactly 2'])

    def test_positions_and_subsets_do_not_describe_the_entire_reply(self):
        for task in ['Use exactly 4 words in the first line.', 'Put exactly 5 words in your title.',
                     'The first paragraph should contain at least 3 sentences.',
                     'Include exactly two words beginning with B.', 'Use exactly two words containing X.',
                     'Underline at least 5 words.', 'Don’t use exactly one paragraph.',
                     'Never mark exactly 2 words using double asterisks.']:
            self.assertFalse(constraints.diagnostics(task, 'Brief.'), task)
        self.assertEqual(constraints.diagnostics('Use exactly 3 words in total. Include a title.', 'A title'),
                         ['word count = 2, requested exactly 3'])

    def test_marker_width_and_words_inside_a_span(self):
        task = 'Mark exactly two words with double asterisks.'
        for valid in ('**one two** three', '**one** two **three**', '**two-word** phrase'):
            self.assertFalse(constraints.diagnostics(task, valid))
        for wrong, count in [('*one* and *two*', 0), ('**one** and *two*', 1), ('***one two***', 0)]:
            self.assertEqual(constraints.diagnostics(task, wrong),
                             [f'double-asterisk word count = {count}, requested exactly 2'])
        self.assertFalse(constraints.diagnostics(task.replace('double', 'single or double'), '*one* and **two**'))
        self.assertEqual(constraints.diagnostics('Highlight exactly 1 phrase using single asterisks.', '**ok**'),
                         ['single-asterisk span count = 0, requested exactly 1'])

    def test_marked_spans_and_no_leak_of_output_into_the_issue(self):
        task = 'Highlight at least two phrases with asterisks.'
        for good in ('*red balloon* and **the sky**.', 'First *one*. Then *two*.'):
            self.assertFalse(constraints.diagnostics(task, good))
        for bad in (r'\*not marked\* and *one*', '* item\n* PRIVATE', '***triple***', '*no ending'):
            self.assertEqual(len(constraints.diagnostics(task, bad)), 1)
            self.assertNotIn('PRIVATE', str(constraints.diagnostics(task, bad)))
        self.assertFalse(constraints.diagnostics('Mark exactly 2 words using double asterisks.',
                                                 '**warm** in **winter**.'))
