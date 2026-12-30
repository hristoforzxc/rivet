"""Only stated observations can establish a more general fact."""

from unittest import TestCase

from rivet import calculation
from rivet.rule_text import _age, _compare_age
from test_rule_text import prompt


def infer(start, premise, *, only=False):
    text = prompt(start, [f'If {premise}, then Dana plays'], 'Dana play')
    return calculation.inspect(text + (' Use only the stated facts.' if only else ''))


class Support(TestCase):
    def test_a_similar_conclusion_does_not_mask_independent_evidence(self):
        for owner in ('Kim', 'Mira'):
            other = f'If Mira sings, then {owner} has at least three books'
            body = prompt('Kim has five books. Mira draws',
                          [other, 'If Kim has at least three books, then Dana plays'], 'Dana play')
            self.assertEqual(calculation.inspect(body).value, 'proved')
        body = prompt('Kim has five books. Mira draws',
                      ['If Mira sings, then Mira has three books',
                       'If Kim owns a house, then Kim has a garden',
                       'If Mira has a garden, then Dana plays'], 'Dana play')
        self.assertIsNone(calculation.inspect(body).value)

    def test_named_comparisons_are_valid_queries_with_or_without_a_rule(self):
        for name, result in [('Amy', 'proved'), ('May', 'disproved')]:
            state = 'The bear is named Asa. The otter is named ' + name
            test = "the otter have a name whose first letter is the same as the first letter of the bear's name"
            self.assertEqual(calculation.inspect(prompt(state, ['If Kim plays, then Kim sings'], test)).value, result)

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

    def test_missing_context_needs_support_from_the_correct_owner(self):
        for condition, evidence in [
            ('works in education', 'is a museum curator'),
            ('is in Europe at the moment', 'is currently in Bergen'),
            ('owns a car', 'bought a sedan'),
            ('has a high salary', 'earns 8000 dollars'),
            ('has more money than the cat', 'has ten euros'),
            ("has a name whose first letter is the same as the first letter of the cat's name", 'is called Penny'),
            ('works fewer hours than before', 'works six hours per day'),
        ]:
            with self.subTest(condition=condition):
                other = 'Kim sings. Pat ' + evidence + '. The cat is named Pat. The cat has 3 dollars'
                self.assertIsNone(infer(other, 'Kim ' + condition).value)
                self.assertEqual(infer(other, 'Kim ' + condition, only=True).value, 'unknown')
                self.assertIsNone(infer(other + '. Kim ' + evidence, 'Kim ' + condition, only=True).value)

    def test_two_named_subjects_have_decidable_initials(self):
        query = "Kim has a name whose first letter is the same as the first letter of the cat's name"
        for name, verdict in [('Penny', 'proved'), ('Dana', 'unknown')]:
            self.assertEqual(infer('The cat is named Pat. Kim is named ' + name, query, only=True).value, verdict)

    def test_a_related_consequence_blocks_premature_closure_only_for_its_owner(self):
        for owner, verdict in [('Kim', None), ('Pat', 'unknown')]:
            clauses = [f'If Kim sings, then {owner} bought a sailboat', 'If Kim owns a boat, then Dana plays']
            task = prompt('Kim sings', clauses, 'Dana play') + ' Use only the stated facts.'
            self.assertEqual(calculation.inspect(task).value, verdict)

    def test_missing_support_does_not_create_negated_evidence_or_erase_exception(self):
        for condition in ['does not own a vehicle', 'does not work in healthcare', 'is not in France at the moment']:
            self.assertEqual(infer('Kim sings', 'Kim ' + condition, only=True).value, 'unknown')
        rules = ['If Kim sings, then Kim plays', 'If Kim owns a boat, then Kim does not play']
        priority = 'Rule 2 is preferred over Rule 1.'

        def decision(state):
            return calculation.inspect(prompt(state, rules, 'Kim play', priority) + ' Use only the stated facts.')

        self.assertEqual(decision('Kim sings').value, 'proved')
        self.assertEqual(decision('Kim sings. Kim owns a boat').value, 'disproved')
        self.assertIsNone(decision('Kim sings. Kim bought a sailboat').value)

    def test_equivalent_locations_keep_time_and_negation(self):
        self.assertEqual(infer('Kim is currently in Turin', 'Kim is in Turin at the moment').value, 'proved')
        self.assertEqual(infer('Kim is not currently in Turin', 'Kim is in Turin at the moment').value, 'unknown')
        self.assertIsNone(infer('Kim was in Turin last week', 'Kim is in Turin at the moment').value)
        self.assertIsNone(infer('Kim is in Turin at the moment', 'Kim is currently in Italy').value)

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
