"""Only stated observations can establish a more general fact."""

from unittest import TestCase

from rivet import calculation
from rivet.rule_text import _age, _compare_age
from test_rule_text import prompt


def infer(start, premise, *, only=False):
    text = prompt(start, [f'If {premise}, then Dana plays'], 'Dana play')
    return calculation.inspect(text + (' Use only the stated facts.' if only else ''))


class Support(TestCase):
    def test_positive_observations_generalize_in_one_direction(self):
        for specific, general in [('is a teacher', 'works in education'), ('is a surgeon', 'works in healthcare'),
                                  ('has some spinach', 'has a leafy green vegetable'),
                                  ('has a viola', 'has a musical instrument'), ('has a kiwi', 'has a fruit'),
                                  ('has a donkey', 'has an animal'), ('has an automobile', 'has a car'),
                                  ('assassinated the ruler', 'killed the ruler'),
                                  ('reduced her work hours recently', 'works fewer hours than before')]:
            self.assertEqual(infer('Kim ' + specific, 'Kim ' + general).value, 'proved', specific)
            self.assertNotEqual(infer('Pat ' + specific, 'Kim ' + general).value, 'proved', specific)
            self.assertNotEqual(infer('Kim ' + general, 'Kim ' + specific).value, 'proved', specific)

    def test_no_converse_negation_or_quoted_object(self):
        for fact in ('has a toy harp', 'has a picture of a guitar', 'has a keyboard',
                     'does not have a banjo', 'has a violin case'):
            self.assertIsNone(infer('Kim ' + fact, 'Kim has a musical instrument').value)
        self.assertIsNone(infer('Kim has a harp. Kim does not have a musical instrument',
                                'Kim has a musical instrument'))
        self.assertEqual(infer('Kim has a harp', 'Kim does not have a musical instrument').value, 'unknown')

    def test_both_signs_need_support(self):
        for phrase in ('has', 'does not have'):
            query = 'Kim ' + phrase + ' a card whose color starts with the letter "g"'
            self.assertEqual(infer('Kim sings', query, only=True).value, 'unknown')
            self.assertIsNone(infer('Kim sings', query).value)
            self.assertIsNone(infer('Kim draws a card', query, only=True).value)
        self.assertEqual(infer('Kim has a card that is green in color', query, only=True).value, 'unknown')

    def test_variable_conjunction_checks_both_negations(self):
        clause = 'If something does not swim and additionally not sing, then, inevitably, it rests'
        for noun, verdict in [('fox', 'proved'), ('bear', 'unknown')]:
            facts = f'The fox does not swim. The {noun} does not sing'
            self.assertEqual(calculation.inspect(prompt(facts, [clause], 'the fox rest')).value, verdict)
        clause = ('For the seal, if the belief is that the fox sings and the dog dances, then you can '
                  'add that "the seal is not going to swim" to your conclusions')
        self.assertEqual(calculation.inspect(prompt('The fox sings. The dog dances', [clause],
                                                    'the seal swim')).value, 'disproved')

    def test_cross_unit_ages_keep_calendar_uncertainty(self):
        for days in range(80):
            for months in (1, 2):
                expected = True if days > 31*months else False if days < 28*months else None
                a, b = _age(f'{days} days'), _age(f'{months} months')
                self.assertIs(_compare_age(a, b, 'more'), expected)
                self.assertIs(_compare_age(b, a, 'less'), expected)
        self.assertEqual(infer('Kim was born nine and a half weeks ago', 'Kim is less than three months old').value,
                         'proved')
        self.assertIsNone(infer('Kim was born 30 days ago', 'Kim is less than one month old').value)
