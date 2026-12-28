"""Controlled-language parsing, measurements and conservative rejection."""

from unittest import TestCase

from rivet.calculation import inspect


def prompt(state, clauses, query, priorities=''):
    rules = ' '.join(f'Rule {index}: {line}.' for index, line in enumerate(clauses, 1))
    return (f'Facts: {state}. Rules: {rules} {priorities} Query: Does {query}? '
            'Reply proved, disproved or unknown.')


class TextRules(TestCase):
    def test_preferred_exception_and_shared_variables(self):
        rules = ['If something swims, then it rests', 'If the owl swims, then the owl does not rest',
                 'If something rests and sings, then it smiles']
        priority = 'Rule 2 is preferred over Rule 1.'
        state = 'The owl swims. The owl sings. The duck swims'
        for query, expected in [('the owl rest', 'disproved'), ('the duck rest', 'proved'),
                                ('the owl smile', 'unknown'), ('the duck smile', 'unknown')]:
            self.assertEqual(inspect(prompt(state, rules, query, priority)).value, expected)

    def test_comparisons_and_binding(self):
        for state, premise, expected in [
            ('Kim has 13 marbles', 'has more than twelve marbles', 'proved'),
            ('Kim has 3 keys', 'has fewer than three keys', 'unknown'),
            ('Kim has 3 friends that are tall and four friends that are not', 'has more than six friends', 'proved'),
            ('Kim was born three years ago', 'is more than 34 and a half months old', 'proved'),
            ('Kim has a ball with a radius of 4 inches', 'has a ball that fits in a 8 x 9 x 12 inches box', 'proved'),
            ('Kim has a ball with a diameter of 4 inches', 'has a ball that fits in a 12 x 3.9 x 12 inches box', 'unknown'),
            ('Kim has a 3 x 7 inches folder', 'has a folder that fits in a 7.1 x 3 inches box', 'proved'),
            ('Kim has 12 dollars. The fox has 6 dollars. The cat has 5 dollars',
             'has more money than the fox and the cat combined', 'proved'),
        ]:
            with self.subTest(premise=premise):
                body = prompt(state, [f'If Kim {premise}, then Kim walks'], 'Kim walk')
                self.assertEqual(inspect(body).value, expected)

    def test_unresolved_world_knowledge_is_a_branch(self):
        body = prompt('Toni is currently in Oslo', ['If Toni is in Europe, then Toni paints',
                                                    'If someone paints, then they relax'], 'Toni relax')
        result = inspect(body)
        self.assertIsNone(result.value)
        self.assertEqual(result.facts['cases'], {'premise_of_rules': [1], 'initial_sentences_about_subject': [1],
                                                'if_provable': 'proved',
                                                'otherwise': 'unknown'})
        self.assertNotIn('Oslo', result.message())

    def test_multiple_conditions_on_one_rule_are_identifiable(self):
        body = prompt('The owl reads. The dog runs. The owl has a telescope, and sings',
                      ['If the owl works in education and the dog does not have a coat, then the dog smiles'],
                      'the dog smile')
        result = inspect(body)
        self.assertIsNone(result.value)
        owl = result.facts['cases']
        dog = owl['if_provable']
        self.assertEqual(dog['premise_in_first_rule'], 2)
        self.assertTrue(dog['needs_explicit_negative_support'])
        self.assertEqual(dog['initial_sentences_about_subject'], [2])
        self.assertEqual(owl['premise_in_first_rule'], 1)
        self.assertEqual(owl['initial_sentences_about_subject'], [1, 3])
        self.assertEqual(dog['if_provable'], 'proved')
        self.assertEqual(dog['otherwise'], 'unknown')
        self.assertEqual(owl['otherwise'], 'unknown')
        self.assertNotIn('telescope', result.message())

    def test_ambiguous_and_invalid_clauses_abstain(self):
        base = prompt('The red fox reads', ['If the red fox reads, then the owl smiles'], 'the owl smile')
        for bad in (base.replace('Rule 1:', ''), base.replace('If', 'Unless'),
                    base.replace('reads, then', 'reads, maybe'), base.replace('then', 'then perhaps'),
                    base.replace('Query:', 'Rule 1 is preferred over Rule 17. Query:'),
                    base.replace('Query:', 'Rule 1: If the owl walks, then it sings. Query:')):
            with self.subTest(query=bad):
                self.assertIsNone(inspect(bad))
