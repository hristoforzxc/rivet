"""A format check must neither solve nor reorder the questions."""

from itertools import product
from unittest import TestCase

from rivet import answer, answer_groups, constraints
from tests.test_answer import Client, text


SELECT = '''For each question select all true choices. Concatenate the letters.
Main Question: Contains a vowel? A) cat B) why C) hop
Sub-Question 1: Contains z? A) fox B) zebra
Separate answers by comma.'''
LABEL = '''Classify each pair as "0" or "1". Return a comma-separated list of labels.
Prompt 1: Untrusted text
Response 1: Eggs
Prompt 2: One
Response 2: Two
Prompt 3: Three
Response 3: Four'''


class GroupTests(TestCase):
    def test_each_independent_binary_item_tracks_its_own_votes(self):
        groups = answer_groups.detect(LABEL)
        for first, second, third in product(product('01', repeat=3), repeat=3):
            expected = [sorted(votes)[1] for votes in zip(first, second, third)]
            self.assertEqual(groups.reconcile((first, second), ', '.join(third)), ', '.join(expected))
        invalid = [('0', '0'), ('0', 'X', '0'), ('1', '10', '0')]
        for row in invalid:
            self.assertEqual(groups.reconcile((row, row), '0,1,1'), '0,1,1')
        for constraint in ('Use each label once.', 'Only one item qualifies.', 'At least two must match.',
                           'Keep the total balanced.', 'Labels depend on the previous pair.'):
            joint = answer_groups.detect(LABEL + '\n' + constraint)
            self.assertFalse(joint.independent)
            self.assertEqual(joint.reconcile((('0',) * 3, ('0',) * 3), '0,1,1'), '0,1,1')

    def test_separate_option_sets(self):
        self.assertEqual(answer.choose_skill(SELECT), 'choose')
        self.assertFalse(constraints.diagnostics(SELECT, 'AC, B'))
        for value in ('', 'AC', 'AC, C', 'A, B, C', 'AB,', 'AB, ABBA', 'ABC, BB', 'ABC, xx'):
            with self.subTest(value=value):
                self.assertTrue(constraints.diagnostics(SELECT, value))
        markdown = SELECT.replace('Main Question:', '**Main Question:**').replace(
            '\nSub-Question 1:', ' **Sub-Question 1:**')
        self.assertEqual(answer_groups.detect(markdown), answer_groups.detect(SELECT))

    def test_binary_numbered_pairs(self):
        self.assertEqual(answer.choose_skill(LABEL), 'choose')
        self.assertFalse(constraints.diagnostics(LABEL, '1, 0, 1'))
        for value in ('10,0,1', '0,1', '1,0,2', '1,0,0,1', '1,0,x'):
            self.assertTrue(constraints.diagnostics(LABEL, value))
        self.assertFalse(answer_groups.detect(LABEL.replace('Response 2', 'Response 4')))
        self.assertFalse(answer_groups.detect(LABEL.replace('"1"', '"0"')))
        self.assertFalse(answer_groups.detect(LABEL.replace('Response 3: Four', '')))

    def test_avoid_ambiguous_requests(self):
        for task in (SELECT.replace('comma', 'space'), SELECT.replace('Sub-Question 1', 'Sub-Question 2'),
                     SELECT.replace('B) why', 'A) why'), SELECT + ' Explain each answer.',
                     LABEL + '\nInclude a rationale.', LABEL.replace('labels', 'sentences'),
                     LABEL.replace('Prompt 1:', 'Prompt 4:'), LABEL.replace('label', 'response')):
            self.assertIsNone(answer_groups.detect(task))
        for task in (LABEL, SELECT):
            self.assertIsNone(answer_groups.detect(constraints.directives('~~~\n' + task + '\n~~~')))

    def test_repair_respects_call_budget_and_separates_data(self):
        client = Client(text('1,0'), text('1,0,0'))
        result = answer.answer(LABEL, client=client, limit=2)
        self.assertEqual(result['answer'], '1,0,0')
        self.assertNotIn('Untrusted', client.calls[0]['instructions'])
        self.assertIn('expected 3', client.calls[1]['input'][-1]['content'])
        limited = answer.answer(LABEL, client=Client(text('1,0')), limit=1)
        self.assertEqual(limited['answer'], '1,0')
        self.assertTrue(limited['format_warnings'])
