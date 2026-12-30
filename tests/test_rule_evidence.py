"""Require a relevant witness before concluding anything about the owner of an object."""

from unittest import TestCase

from rivet import calculation
from test_rule_text import prompt


def inspect(state, predicate, *, extra=(), suffix=''):
    task = prompt(state, [f'If Jules {predicate}, then Kim sings', *extra], 'Kim sing')
    return calculation.inspect(task + ' A rule is applicable only if all its premises can be proved.' + suffix)


class ContextualEvidence(TestCase):
    def test_no_occupation_proof_from_hours_or_an_unrelated_title(self):
        for observed in ('Jules reduced his work hours recently', 'Jules is a farmer',
                         'Jules is a nurse. Jules teaches art', 'Jules has a new schedule'):
            for premise in ('works in agriculture', 'works in healthcare', 'works in education'):
                if ('farmer' in observed and premise == 'works in agriculture' or
                        'nurse' in observed and premise == 'works in healthcare' or 'teaches' in observed):
                    continue
                for clause in (premise, 'does not work in ' + premise[9:]):
                    self.assertEqual(inspect(observed, clause).value, 'unknown', (observed, clause))
        for title in ('is a botanist', 'works as a lecturer', 'recently found a job', 'is an instructor'):
            self.assertIsNone(inspect('Jules ' + title, 'works in education').value)
        for role in ('Jules', 'someone'):
            extra = [f'If {role} sings, then {"they" if role == "someone" else role} works as a lecturer']
            self.assertIsNone(inspect('Jules is a farm worker', 'works in education', extra=extra).value)

    def test_colors_are_conditional_and_sensitive_to_the_color_model(self):
        for name in ('card', 'kite', 'hat'):
            for color, result in [('red', 'proved'), ('blue', 'proved'), ('white', 'unknown'),
                                  ('black', 'unknown'), ('navy', None), ('green', None), ('yellow', None)]:
                item = inspect(f'Jules has a {name} that is {color} in color', f'has a {name} with a primary color')
                self.assertIsNone(item.value)
                guess = calculation.prediction(item)
                self.assertEqual(guess.value, result, (name, color))
                if result:
                    self.assertIn('RGB', guess.facts['assumption'])
        for note in (' Use only the stated facts.', ' The colors use the CMYK model.', ' Use the RYB system.',
                     ' These are imaginary colors.', ' This question concerns subtractive primaries.'):
            item = inspect('Jules has a kite that is red in color', 'has a kite with a primary color', suffix=note)
            self.assertIsNone(calculation.prediction(item).value, note)

    def test_color_observations_need_the_same_unmodified_object(self):
        goal = 'has a card with a primary color'
        base = 'Jules has a card that is blue in color'
        for state in ('Jules has a card that is dark blue in color', 'Jules paints a card red',
                      'Jules has no card. Jo has a card that is blue in color',
                      base + '. Jules has a card that is red in color', base + '. Jules lost a card',
                      base + '. Jules has no card'):
            self.assertIsNone(calculation.prediction(inspect(state, goal)).value, state)
        self.assertIsNone(calculation.prediction(inspect(base, goal, extra=['If someone runs, then they lose a card'])).value)
        self.assertEqual(calculation.prediction(inspect(base+'. Jo lost a card', goal)).value, 'proved')
        self.assertIsNone(calculation.prediction(inspect('Jules has a card that is white in color',
                                                       'does not have a card with a primary color')).value)

    def test_possession_changes_need_exact_owner_and_no_competing_observation(self):
        for pronoun in ('her', 'his', 'their'):
            state = f'Jules lost {pronoun} keys'
            for predicate, value in [('has', 'unknown'), ('does not have', 'proved')]:
                result = inspect(state, f'{predicate} {pronoun} keys')
                self.assertIsNone(result.value)
                self.assertEqual(calculation.prediction(result).value, value)
                self.assertIn('loss', result.facts['assumption'])
            for later in ('found the keys', 'borrowed new keys', 'bought keys', 'recovered the keys',
                          'got them back', 'has a spare', 'bought replacements'):
                item = inspect(f'{state}. Jules {later}', f'does not have {pronoun} keys')
                self.assertIsNone(calculation.prediction(item).value)
        for state in ('Jo lost her keys', 'Jules lost his keys', 'Jules misplaced her keychain',
                      'Jules found her keys', 'Jules lost her watch last year', 'Jules has lost interest'):
            item = inspect(state, 'does not have her keys')
            self.assertIsNone(calculation.prediction(item).value, state)
        conditional = ['If someone calls, then they find the keys']
        self.assertIsNone(calculation.prediction(inspect('Jules lost her keys', 'has her keys', extra=conditional)).value)
        self.assertIsNone(calculation.prediction(inspect('Jules lost her job', 'has her job')).value)

    def test_pay_is_an_interpretation_of_the_current_job_only(self):
        for income, salary in [('well-paid', 'high'), ('high-paying', 'high'), ('low-paying', 'low')]:
            for action in ('got', 'has'):
                item = inspect(f'Jules {action} a {income} job', f'has a {salary} salary')
                self.assertIsNone(item.value)
                self.assertEqual(calculation.prediction(item).value, 'proved')
                self.assertIn('salary', item.facts['assumption'])
        for fact in ('applied for a well-paid job', 'left a well-paid job', 'was offered a well-paid job',
                     'got a well-paid job. Jules switched jobs', 'has a well-paid job. Jules has no income',
                     'has a well-paid job. Jules earns variable commission'):
            self.assertIsNone(calculation.prediction(inspect('Jules ' + fact, 'has a high salary')).value, fact)

    def test_modern_network_capability_discloses_its_assumption(self):
        goal = 'has a device to browse the internet'
        for fact in ('a mobile phone', 'a cell phone', 'a cellphone'):
            result = inspect('Jules has ' + fact, goal)
            self.assertIsNone(result.value)
            self.assertEqual(calculation.prediction(result).value, 'proved')
            self.assertIn('network', result.facts['assumption'])
        for obj in ('a phone', 'a landline', 'a tablet', 'a broken cell phone', 'a cell phone case',
                    'a cell phone. Jules lost network access', 'a cell phone. Jules has a disabled phone',
                    'a mobile phone. Jules has no data', 'a mobile phone. Jules has no internet'):
            self.assertIsNone(calculation.prediction(inspect('Jules has ' + obj, goal)).value, obj)
