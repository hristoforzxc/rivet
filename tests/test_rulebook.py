"""Logical entailment tests built independently of the example corpora."""

from itertools import product
from unittest import TestCase

from rivet.rulebook import Fact, Rule, resolve


A = Fact('jane', 'sings')
B = Fact('jane', 'dances')
C = Fact('jane', 'travels')
GOAL = Fact('band', 'tours')


class ProofTests(TestCase):
    def test_dependencies_include_counterproofs_and_existential_witnesses(self):
        who = Fact('*', 'sings')
        related = [Rule(1, (who,), Fact('*', 'dances')), Rule(2, (Fact('*', 'dances'),), GOAL),
                   Rule(3, (C,), GOAL.opposite()), Rule(4, (GOAL,), A)]
        unused = [Rule(5, (Fact('jim', 'travels'),), GOAL), Rule(6, (A,), Fact('jim', 'smiles'))]
        for facts in ({A}, {Fact('jim', 'sings')}):
            used = set()
            verdict = resolve(facts, related + unused, {(3, 2)}, GOAL, {C}, used)
            self.assertEqual(used, {1, 2, 3, 4})
            self.assertEqual(verdict, (C, 'disproved', 'proved'))
            self.assertEqual(resolve(facts, related, {(3, 2)}, GOAL, {C}), verdict)

    def test_grounds_one_subject_per_conjunction(self):
        do = Fact('*', 'sings')
        move = Fact('*', 'dances')
        rules = [Rule(1, (do, move), GOAL)]
        self.assertEqual(resolve({A, B}, rules, set(), GOAL), 'proved')
        self.assertEqual(resolve({A, Fact('jim', 'dances')}, rules, set(), GOAL), 'unknown')
        self.assertEqual(resolve({A}, [Rule(3, (do,), move)], set(), B.opposite()), 'disproved')

    def test_late_blocker_retracts_a_derivation_and_its_children(self):
        clauses = [Rule(3, (B,), GOAL), Rule(8, (A,), B), Rule(5, (A,), C), Rule(1, (C,), B.opposite())]
        self.assertEqual(resolve({A}, clauses, {(1, 8)}, GOAL), 'unknown')
        self.assertEqual(resolve({A}, clauses[::-1], {(1, 8)}, B), 'disproved')
        self.assertEqual(resolve({A}, clauses, {(8, 1)}, GOAL), 'proved')
        self.assertEqual(resolve({A, B}, clauses, {(1, 8)}, GOAL), 'proved')

    def test_symbolic_conditions_match_separate_runs(self):
        clauses = [Rule(1, (A, B), GOAL), Rule(2, (C,), GOAL.opposite())]
        priorities = {(1, 2)}
        tree = resolve(set(), clauses, priorities, GOAL, {A, B, C})
        for assignment in product((True, False), repeat=3):
            facts = {x for x, yes in zip((A, B, C), assignment) if yes}
            expected = 'proved' if {A, B} <= facts else 'disproved' if C in facts else 'unknown'
            self.assertEqual(resolve(facts, clauses, priorities, GOAL), expected)
            result = tree
            while isinstance(result, tuple):
                result = result[1 if result[0] in facts else 2]
            self.assertEqual(result, expected)

    def test_unmentioned_subjects_dont_create_facts(self):
        cyclic = [Rule(1, (A,), B), Rule(2, (B,), A)]
        self.assertEqual(resolve(set(), cyclic, set(), A), 'unknown')
        self.assertEqual(resolve({A}, cyclic, set(), B), 'proved')
        self.assertEqual(resolve(set(), cyclic, set(), A, {Fact(str(i), 'extra') for i in range(80)}), 'unknown')

    def test_bad_inputs_and_unstable_priorities(self):
        rules = [Rule(1, (A,), B), Rule(2, (B,), B.opposite())]
        for bad in ([(1, 1)], [(2, 1), (1, 2)], [(3, 2)], [(2, 1)]):
            with self.assertRaises(ValueError):
                resolve({A}, rules, set(bad), B)
        for bad in (rules * 2, [Rule(5, (), GOAL)], [Rule(2, (B,), Fact('*', 'a'))]):
            with self.assertRaises(ValueError):
                resolve(set(), bad, set(), B)
        with self.assertRaises(ValueError):
            resolve({A, A.opposite()}, [], set(), A)
