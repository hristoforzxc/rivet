"""Object uses are hypotheses. A history of acquiring something is not evidence of keeping it."""
from unittest import TestCase

from rivet import calculation
from test_rule_text import prompt


def rule(state, premise, *, support=False, extra=None):
    rules = [f'If Kim {premise}, then Pat reads']
    if extra:
        rules.append(extra)
    body = prompt(state, rules, 'Pat read')
    if support:
        body += ' A rule is applicable only if all its premises can be proved.'
    return calculation.inspect(body)


class ObjectEvidence(TestCase):
    def test_positive_observations_support_a_use_only_in_inductive_mode(self):
        for own, use in [('a basket', 'something to carry peaches and plums'),
                         ('a tote bag', 'a container to carry books'),
                         ('a flashlight', 'something to illuminate a room'),
                         ('a pen', 'something to write with'),
                         ('a raincoat', 'something to keep dry in the rain'),
                         ('a screwdriver', 'a tool to tighten a screw'),
                         ('a laptop', 'a device to connect to the internet'),
                         ('a pair of scissors', 'something to cut paper with'),
                         ('some tea', 'something to drink')]:
            with self.subTest(own=own):
                item = rule('Kim has ' + own, 'has ' + use)
                self.assertIsNone(item.value)
                result = calculation.prediction(item)
                self.assertEqual(result.value, 'proved')
                self.assertIn('ordinary', result.facts['assumption'])
                self.assertIsNone(calculation.prediction(rule('Lee has ' + own, 'has ' + use)).value)
                self.assertIsNone(calculation.prediction(rule('Kim has ' + use, 'has ' + own)).value)

    def test_exclusions_must_lead_to_abstention(self):
        for fact in ('Kim sold a basket', 'Kim has a broken basket', 'Kim has a toy basket',
                     'Kim had a basket', 'Kim bought a basket', 'Kim does not have a basket',
                     'Kim has a picture of a basket', 'Kim has a basket. Kim lost her basket',
                     'Kim has a basket. Kim says the basket is broken',
                     'Kim has a basket. Kim has no basket'):
            item = rule(fact, 'has something to carry apples')
            self.assertFalse(item and calculation.prediction(item).value, fact)
        for load in ('rocks and boulders', 'a car', 'a book and a piano', 'water', 'every book', '200 oranges'):
            item = rule('Kim has a basket', 'has something to carry ' + load)
            self.assertIsNone(calculation.prediction(item).value, load)
        item = rule('Kim has a bag', 'has something to carry apples', extra='If Kim sings, then Kim drops the bag')
        self.assertIsNone(calculation.prediction(item).value)
        task = prompt('Kim has a bag', ['If Kim has something to carry fruit, then Pat reads'], 'Pat read')
        for directive in ('Use only the stated facts.', 'Assume no outside knowledge.'):
            self.assertIsNone(calculation.prediction(calculation.inspect(task + ' ' + directive)).value)

    def test_purchase_needs_its_own_evidence_and_a_matching_object(self):
        for predicate in ('bought a bicycle', 'purchased a bicycle'):
            for fact in ('Kim bought a bicycle', 'Kim purchased a bicycle'):
                self.assertEqual(rule(fact, predicate).value, 'proved')
            for fact in ('Kim invented a bicycle', 'Kim made a bicycle', 'Kim owns a bicycle',
                         'Kim borrowed a bicycle', 'Kim has a bicycle', 'Kim bought a car',
                         'Kim found a bicycle', 'Lee bought a bicycle'):
                self.assertIsNone(rule(fact, predicate).value)
                self.assertEqual(rule(fact, predicate, support=True).value, 'unknown', fact)
                self.assertEqual(rule(fact, 'did not buy a bicycle', support=True).value, 'unknown')
        self.assertIsNone(rule('Kim paid for a bicycle', 'purchased a bicycle', support=True).value)
        for question in ('has a bicycle', 'owns a bicycle'):
            self.assertIsNone(rule('Kim purchased a bicycle', question).value)

    def test_secondary_arguments_need_separate_evidence(self):
        test = "has a name whose first letter is the same as the first letter of the otter's name"
        observation = 'Kim is named Sammy. The otter likes grapes'
        self.assertEqual(rule(observation, test, support=True).value, 'unknown')
        self.assertIsNone(rule(observation, test).value)
        self.assertIsNone(rule(observation + '. The otter is called Sandra', test, support=True).value)
        self.assertIsNone(rule(observation, test, support=True,
                               extra='If Kim dances, then the otter is named Sam').value)
        self.assertEqual(rule('Kim has 15 dollars', 'has more money than the owl', support=True).value, 'unknown')
        self.assertEqual(rule('Kim has 15 dollars. The owl has 1 dollar',
                              'has more money than the owl and the dog combined', support=True).value, 'unknown')
        self.assertIsNone(rule('Kim has 15 dollars. The owl has 1 euro', 'has more money than the owl', support=True).value)

    def test_color_does_not_locate_its_owner(self):
        for fact in ('Kim has a hat that is green in color', 'Kim has a card that is red in color'):
            self.assertEqual(rule(fact, 'is currently in Spain', support=True).value, 'unknown')
            self.assertIsNone(rule(fact + '. Kim is in Europe', 'is currently in Spain', support=True).value)

    def test_object_location_and_description_are_not_evidence_about_the_owner(self):
        for action in ('owns a shop near the beach', 'paints a house in Berlin',
                       'calls the office at the airport', 'buys a gift from the market'):
            for fact, extra in (('Kim ' + action, None), ('Kim sings', 'If someone rests, then they ' + action)):
                item = rule(fact, 'is currently in France', support=True, extra=extra)
                self.assertEqual(item.value, 'unknown', action)
        for action in ('is in Berlin', 'has been to Berlin', 'stays at the hotel', 'works in the office',
                       'walks near the beach', 'lives in New York', 'is currently in Nice'):
            self.assertIsNone(rule('Kim ' + action, 'is currently in France', support=True).value, action)
        for action in ('has a boat that is green in color', 'has 4 dollars', 'has three friends'):
            self.assertEqual(rule('Kim ' + action, 'owns a motorcycle', support=True).value, 'unknown')
        for action in ('has a bicycle that is blue in color', 'has a vehicle', 'bought a bike'):
            self.assertIsNone(rule('Kim ' + action, 'owns a bicycle', support=True).value)

    def test_purchase_and_its_explicit_negative_can_conflict(self):
        self.assertIsNone(rule('Kim did not purchase a bicycle. Kim bought a bicycle', 'purchased a bicycle'))
        self.assertEqual(rule('Kim did not purchase a bicycle', 'did not buy a bicycle').value, 'proved')
        self.assertEqual(rule('Kim bought a bicycle', 'did not buy a bicycle').value, 'unknown')
        self.assertIsNone(rule('Kim bought a bicycle or a car', 'purchased a bicycle'))

    def test_joint_assumptions_stay_conditional_and_keep_unrelated_branches_open(self):
        state = 'The cat has a backpack. The fox is currently in Vienna'
        clauses = ['If the cat has something to carry books and the fox is currently in Austria, then Pat reads']
        task = prompt(state, clauses, 'Pat read')
        proof = calculation.inspect(task)
        self.assertIsNone(proof.value)
        answer = calculation.prediction(proof)
        self.assertEqual(answer.value, 'proved')
        self.assertIn('Natural Earth', answer.facts['assumption'])
        self.assertIn('ordinary', answer.facts['assumption'])
        self.assertIsNone(calculation.prediction(calculation.inspect(task.replace('Austria', 'Atlantis'))).value)
