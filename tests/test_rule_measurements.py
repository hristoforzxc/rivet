"""Exact implications from counts and dimensions, checked against finite enumeration."""

from itertools import product
from operator import eq, ge, gt, le, lt
from unittest import TestCase

from rivet.calculation import for_prompt
from rivet.rulebook import Fact
from rivet.rule_text import _compare_bounds, _observations
from tests.test_rule_text import prompt


def decision(state, premise, *, only=False):
    task = prompt(state, [f'If {premise}, then Kim walks'], 'Kim walk')
    return for_prompt(('Use only the stated facts. ' if only else '') + task)


class Limits(TestCase):
    def test_all_pairs_of_inequalities_on_integer_counts(self):
        ops = {'at least': ge, 'at most': le, 'over': gt, 'under': lt, 'exactly': eq}
        # Six is beyond every queried threshold, so it represents the whole unbounded tail.
        for source, goal, n, m in product(ops, ops, range(1, 6), range(1, 6)):
            facts = {Fact('sam', f'have {source} {n} badges')}
            truth = {ops[goal](x, m) for x in range(7) if ops[source](x, n)}
            expected = truth.pop() if len(truth) == 1 else None
            actual = _compare_bounds(_observations(facts), 'sam', f'have {goal} {m} badges')
            self.assertIs(actual, expected, (source, goal, n, m))

    def test_conversion_and_open_endpoints(self):
        for state, premise, value in [
            ('weighs 1.5 kg', 'weighs at most 1500 g', 'proved'),
            ('weighs 3/2 kg', 'weighs over 1500 g', 'unknown'),
            ('lasts 30 minutes', 'lasts exactly 1/2 hour', 'proved'),
            ('is 3 feet tall', 'is under 915 mm tall', 'proved'),
            ('measures at least 12 inches', 'measures over 1 ft', None),
            ('measures over 1 ft', 'measures at least 12 inches', 'proved'),
            ('weighs 15 g', 'weighs at most 1 kg', 'proved'),
            ('is 8 cm tall', 'is less than 1 m wide', None),
            ('is 5 minutes long', 'is under 2 feet long', None),
            ('lasts over 3 seconds', 'lasts at least 4 seconds', None),
            ('has over 3 tickets', 'has at least 4 tickets', 'proved'),
            ('has one ticket', 'has fewer than 2 tickets', 'proved'),
            ('has no tokens', 'has exactly 0 tokens', 'proved'),
            ('has 4 cards', 'does not have more than four cards', 'proved'),
        ]:
            with self.subTest(premise=premise):
                self.assertEqual(decision('Kim ' + state, 'Kim ' + premise).value, value)

    def test_combine_bounds_on_one_subject_only(self):
        lower = 'Kim has at least 3 coins'
        goal = 'Kim has exactly three coins'
        self.assertEqual(decision(lower + ', and has fewer than 4 coins', goal).value, 'proved')
        self.assertIsNone(decision(lower + '. Pat has fewer than 4 coins', goal).value)
        self.assertIsNone(decision(lower + ', and has fewer than 4 stars', goal).value)
        self.assertIsNone(decision(lower + ', and has fewer than 3 coins', goal))

    def test_inconsistent_observations_do_not_become_axioms(self):
        for source, other in [('has at least 3 coins', 'has fewer than 3 coins'),
                              ('weighs 120 g', 'weighs 0.121 kg'),
                              ('has two stamps', 'does not have exactly 2 stamps'),
                              ('has at most 0 bags', 'does not have zero bags'),
                              ('measures at least 1 m', 'does not measure at least 100 cm')]:
            with self.subTest(other=other):
                state = f'Kim {source}. Kim {other}'
                self.assertIsNone(decision(state, f'Kim {source}'))
                universal = prompt(state, [f'If something {source}, then it walks'], 'Kim walk')
                self.assertIsNone(for_prompt(universal))

    def test_negative_bounds_and_holes_are_not_missing_observations(self):
        for state, premise, verdict in [
            ('does not have fewer than 2 slots', 'has at least two slots', 'proved'),
            ('does not have more than 0 bags', 'has no bags', 'proved'),
            ('does not have exactly 2 bags', 'has over 2 bags', None),
            ('does not weigh at most 3 kg', 'weighs more than 3000 g', 'proved'),
            ('does not weigh exactly 3 kg', 'weighs more than 3000 g', None),
            ('has under 3 pins, and does not have 1 pin, and does not have 0 pins',
             'has exactly 2 pins', 'proved'),
        ]:
            with self.subTest(state=state):
                self.assertEqual(decision('Kim ' + state, 'Kim ' + premise).value, verdict)

    def test_measurement_queries_include_strictly_disproved_claims(self):
        for query, expected in [('weigh 1 kg', 'proved'), ('weigh under 1 kg', 'disproved'),
                                ('not weigh 1 kg', 'disproved'), ('have two seats', 'unknown')]:
            task = prompt('Kim weighs 1000 grams', ['If Kim swims, then Kim walks'], 'Kim ' + query)
            self.assertEqual(for_prompt(task).value, expected)

    def test_declensions_keep_distinct_quantities_separate(self):
        for singular, plural in [('box', 'boxes'), ('bus', 'buses'), ('badge', 'badges'),
                                 ('pony', 'ponies'), ('key', 'keys'), ('person', 'people'),
                                 ('fox', 'foxes'), ('species', 'species'), ('class', 'classes'),
                                 ('glass', 'glasses')]:
            self.assertEqual(decision('Kim has one ' + singular, 'Kim has under 2 ' + plural).value,
                             'proved', plural)
        for singular, plural in [('ax', 'axes'), ('axe', 'axes'), ('axis', 'axes'), ('specie', 'species'),
                                 ('new', 'news'), ('bu', 'bus'), ('serie', 'series')]:
            self.assertIsNone(decision('Kim has one ' + singular, 'Kim has under 2 ' + plural).value, plural)

    def test_signed_intersections_match_finite_sets(self):
        ops = {'at least': ge, 'at most': le, 'over': gt, 'under': lt, 'exactly': eq}
        claims = [(Fact('sam', f'have {op} {n} stamps', sign),
                   {x for x in range(5) if fn(x, n) == sign})
                  for op, fn in ops.items() for n in range(4) for sign in (True, False)]
        for (left, a), (right, b) in product(claims, repeat=2):
            facts = {left, right}
            if not a & b:
                with self.assertRaises(ValueError):
                    _observations(facts)
                continue
            index = _observations(facts)
            for question, c in claims[::2]:
                expected = True if a & b <= c else None if a & b & c else False
                self.assertIs(_compare_bounds(index, 'sam', question.predicate), expected,
                              (left, right, question))

    def test_universal_rules_bind_physical_and_discrete_conditions_to_the_same_item(self):
        rule = 'If something weighs less than 2 kg and has at least three tags, then it passes'
        for owner, value in [('parcel', 'proved'), ('suitcase', 'unknown')]:
            state = f'The parcel weighs 1950 g. The {owner} has more than two tags'
            self.assertEqual(for_prompt(prompt(state, [rule], 'the parcel pass')).value, value)

    def test_unmentioned_counts_never_become_zero_or_negated_evidence(self):
        for premise in ('Kim has fewer than 5 pins', 'Kim does not have more than 5 pins'):
            self.assertIsNone(decision('Kim swims', premise).value)
            self.assertEqual(decision('Kim swims', premise, only=True).value, 'unknown')
            self.assertIsNone(decision('Kim collects pins', premise, only=True).value)
