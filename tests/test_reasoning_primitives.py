"""Independent invariants for finite-domain proofs, expressions, traces and orders."""

from fractions import Fraction
from itertools import product, permutations
import operator
import random
from unittest import TestCase

from rivet import calculation, deduction, domains, formulas, precedence, sequences
from tests.test_calculation import TRACE


class FiniteDomains(TestCase):
    def test_masks_match_the_cartesian_product(self):
        for n in range(10):
            full, masks = domains.truth_masks(range(n))
            self.assertEqual(full.bit_count(), 1 << n)
            for case in range(1 << n):
                self.assertEqual([mask >> case & 1 for mask in masks.values()],
                                 [case >> i & 1 for i in range(n)])
        for labels in ('aa', range(15)):
            with self.assertRaises(ValueError):
                domains.truth_masks(labels)

    def test_permutation_support_against_exhaustive_assignments(self):
        rng = random.Random(18935)
        for n in range(2, 7):
            for _ in range(15):
                masks = [rng.randrange(1, 2**n) for _ in range(n)]
                support = [0] * n
                for row in permutations([1 << i for i in range(n)]):
                    if all(a & b for a, b in zip(row, masks)):
                        for k, bit in enumerate(row):
                            support[k] |= bit
                self.assertEqual(domains._permutation(masks), support)

    def test_relations_match_exhaustive_witnesses(self):
        rng = random.Random(2281)
        for _ in range(50):
            db = domains.Domains(3)
            for name in 'abc':
                db.var(name)
            constraints = [(rng.randrange(3), rng.randrange(3), rng.choice([operator.le, operator.ne, operator.gt]))
                           for _ in range(4)]
            for i, j, op in constraints:
                db.relation(('abc'[i], 'abc'[j]), op)
            witnesses = [row for row in product(range(3), repeat=3)
                         if all(test(row[i], row[j]) for i, j, test in constraints)]
            if not witnesses:
                with self.assertRaises(ValueError):
                    db.possibilities('abc')
            else:
                self.assertEqual(db.possibilities('abc'), [sorted(set(col)) for col in zip(*witnesses)])

    def test_incomplete_search_and_impossible_constraints_do_not_prove_answers(self):
        for kwargs in [dict(nodes=0), dict(seconds=0)]:
            db = domains.Domains(4, **kwargs)
            db.permutation('abcd')
            with self.assertRaises(ValueError):
                db.possibilities('a')
        db = domains.Domains(2)
        with self.assertRaises(ValueError):
            db.permutation('aa')
        with self.assertRaises(ValueError):
            db.restrict('a', [2])
        with self.assertRaises(ValueError):
            db.possibilities(['not present'])
        with self.assertRaises(ValueError):
            domains.Domains(10)
        with self.assertRaises(ValueError):
            domains.Domains(9).relation('abcd', lambda *x: True)

    def test_forced_ambiguous_and_contradictory_speakers(self):
        pre = 'Each person either always tells the truth or always lies. '
        q = pre + 'Ada lies. Bea says Ada lies. Cy says Bea lies. Do Ada, Bea and Cy tell the truth?'
        self.assertEqual(deduction.truth(q).value, 'no, yes, no')
        q = pre + 'Lina says Omar lies. Omar says Lina lies. Does Lina tell the truth?'
        self.assertEqual(deduction.truth(q).value, 'unknown')
        self.assertIsNone(calculation.inspect(pre + 'Ada says Ada lies. Does Ada tell the truth?'))
        self.assertIsNone(calculation.inspect(pre + 'Ada lies. Ada tells the truth. Does Ada tell the truth?'))
        self.assertIsNone(calculation.inspect(pre + 'Ada lies. Does Max tell the truth?'))

    def test_majority_and_locations(self):
        q = ('Each person either always tells the truth or always lies. Ada is at the desk. '
             'The person at the desk lies. Bea tells the truth. Cy lies. '
             'Eli says exactly two of Ada, Bea and Cy lie. Does Eli tell the truth?')
        self.assertEqual(calculation.inspect(q).value, 'yes')
        self.assertIsNone(calculation.inspect(q.replace('Ada is', 'Cy is at the desk. Ada is')))

    def test_position_query_checks_every_clue(self):
        q = ('Everyone likes a different drink: tea, coffee, water.\n'
             'Everyone has a different name: ana, ben, chris.\n'
             'Clue 1: Ana is at the 2nd position.\nClue 2: Tea is immediately to the right of Ana.\n'
             'What position is tea at?')
        self.assertEqual(calculation.inspect(q).value, '3')
        multi = calculation.inspect(q.replace('immediately to the right of', 'next to'))
        self.assertIsNone(multi.value)
        self.assertEqual(multi.facts['feasible_positions'], [1, 3])
        for bad in ('Tea is never early.', 'Tea is at the 1st position.', 'Tea is not tea.'):
            self.assertIsNone(calculation.inspect(q + '\nClue 3: ' + bad))


class Arithmetic(TestCase):
    def eval_expr(self, text):
        ev = formulas._Evaluator()
        return ev.run(ev.read(text), {'True': True, 'False': False})

    def test_exact_division_precedence_and_comparisons(self):
        for expr, expected in [('5 / 3 - 4 / 3', Fraction(1, 3)), ('2 × (7 − 3) + 1', 9),
                               ('max(2, 3) * -4 + abs(-3)', -9), ('gcd(14, 21)', 7),
                               ('not (2 > 1 and 8 < 5) and prime(13)', True),
                               ('prime(1) or prime(-20)', False), ('one + three', 4)]:
            self.assertEqual(self.eval_expr(expr), expected)

    def test_reject_unsupported_syntax_excess_work_and_type_coercions(self):
        for expr in ('sum(1,2)', '3**4', 'x[0]', 'x.y', 'abs()', 'True + 3', '1 and 0', '3/0',
                     '2 < 3 < 4', '2 (4)', 'prime(1000000007)', '1'*49, '('*120+'4'+')'*120,
                     ' + '.join('1' for _ in range(130)), ' * '.join(['9'*35] * 12)):
            with self.subTest(expr=expr), self.assertRaises((ValueError, ArithmeticError)):
                self.eval_expr(expr)

    def test_custom_operator_does_not_recurse_or_shadow(self):
        rule = '$a @ b$ equals $a + b$ if $a > b$ and $a - b$ otherwise.'
        q = rule + '\nLet X = $8 @ 5$.\nCalculate $X @ 14$.'
        self.assertEqual(calculation.inspect(q).value, '-1')
        chained = rule + '\nApply operators from left to right with the same right operand.\nCompute $5 @@ 2$.'
        self.assertEqual(calculation.inspect(chained).value, '9')
        for bad in (rule+'\n'+q, q.replace('@', '+'), q.replace('a + b', 'a @ b'),
                    q.replace('X @ 14', 'Unbound @ 14'), q.replace('8 @ 5', '8 / 0')):
            self.assertIsNone(calculation.inspect(bad))

    def test_intermediate_divisibility_never_turns_an_inconclusive_check_into_true(self):
        rng = random.Random(83)
        for i in range(2, 33):
            n = rng.randint(10**9, 10**12)
            self.assertIs(self.eval_expr(f'prime({i} * {n})'), False)
        for expr in ('prime(1000000007)', 'prime(1000000007 * 97)', 'prime(10 * 1000000000000000000)'):
            with self.assertRaises(ValueError):
                self.eval_expr(expr)
        q = ('$a @ b$ equals $1$ if $prime(a)$ and $b$ otherwise.\n'
             'Let A = $31 * 40000000$.\nCalculate $A @ 9$.')
        self.assertEqual(calculation.inspect(q).value, '9')
        self.assertIsNone(calculation.inspect(q.replace('31 * 40000000', '1000000007')))

    def test_symbolic_propositions_remain_open_until_forced(self):
        q = 'Only one is true.\n(A) False and (The branch is open.)\n(B) True or (It might rain.)'
        self.assertEqual(calculation.inspect(q).value, '(B)')
        q = q.replace('False and', 'True and').replace('True or', 'True and')
        result = calculation.inspect(q)
        self.assertIsNone(result.value)
        self.assertEqual(len(result.facts['unknown']), 2)
        self.assertIsNone(calculation.inspect(q.replace('(It might rain.)', 'P1')))

    def test_shared_facts_avoid_impossible_unique_answers(self):
        q = ('Only one is true.\n(A) not not not not (It is raining.)\n'
             '(B) (It is raining.)\n(C) (It is cold.)')
        result = calculation.inspect(q)
        self.assertEqual(result.facts['truth'], {'A': 'P1', 'B': 'P1', 'C': 'P2'})
        self.assertEqual(result.facts['possible_sole_true'], ['C'])
        self.assertEqual(result.value, '(C)')
        self.assertIsNone(calculation.inspect(q.replace('Only one', 'Not only one')).value)
        self.assertIsNone(calculation.inspect(q.replace('It is cold.', 'It is raining.')).value)
        self.assertIsNone(calculation.inspect(q + '\n(D)'))

    def test_tautology_and_contradiction_eliminate_only_irrelevant_unknowns(self):
        p, q = '(There is a train.)', '(There is rain.)'
        task = (f'Exactly one is true.\n(A) ({p} or {q}) and not {p} and not {q}\n'
                f'(B) not {p} or {p}\n(C) not not not {q}')
        result = calculation.inspect(task)
        self.assertEqual(result.facts['truth'], {'A': False, 'B': True, 'C': 'not P2'})
        self.assertEqual(result.facts['unknown'], {'P2': 'There is rain.'})
        self.assertEqual(result.value, '(B)')

    def test_possibilities_against_enumerated_valuations(self):
        rng = random.Random(65251)
        labels = ['P' + str(i) for i in range(4)]
        assignments = [dict(zip(labels, v)) for v in product((True, False), repeat=len(labels))]
        for _ in range(50):
            def term(depth):
                if not depth:
                    x = rng.choice(labels)
                    return x, [a[x] for a in assignments]
                if rng.randrange(3) == 0:
                    x, ys = term(depth - 1)
                    return 'not ' + x, [not y for y in ys]
                a, lhs = term(depth - 1)
                b, rhs = term(depth - 1)
                op, func = rng.choice([('or', operator.or_), ('and', operator.and_)])
                return f'({a} {op} {b})', list(map(func, lhs, rhs))

            choices = {k: term(4) for k in 'ABCDE'}
            unique = [row for row in zip(*(column for _, column in choices.values())) if sum(row) == 1]
            expected = [k for i, k in enumerate(choices) if any(row[i] for row in unique)]
            self.assertEqual(formulas._possibilities({k: t for k, (t, _) in choices.items()}, True), expected)


class OrderAndTraces(TestCase):
    def test_exact_support_counts_include_every_linear_extension(self):
        rng = random.Random(133)
        for n in range(2, 8):
            elements = list(range(n))
            for _ in range(6):
                rules = [sorted(rng.sample(elements, 2)) for _ in range(n)]
                query = rng.sample(elements, min(3, n))
                valid = [seq for seq in permutations(elements) if all(seq.index(a) < seq.index(b) for a, b in rules)]
                certain = [seq for seq in valid if sorted(query, key=seq.index) == query]
                order = precedence.Order(rules)
                self.assertEqual(order.extensions(elements=elements), len(valid))
                self.assertEqual(order.extensions(elements=elements, require=query), len(certain))
        self.assertEqual(precedence.Order([]).extensions(elements=range(12)), 479001600)
        for elements, require in [(range(13), ()), ('ab', 'aa')]:
            with self.assertRaises(ValueError):
                precedence.Order([]).extensions(elements=elements, require=require)

    def test_transitivity_and_inconsistency(self):
        order = precedence.Order(['ax', 'yb', 'xy'])
        self.assertEqual(order.evidence('ab'), (None, []))
        self.assertEqual(order.evidence('ba'), (('a','b'), []))
        self.assertEqual(order.evidence('ac'), (None, [('a', 'c')]))
        for bad in (['ab', 'ba'], ['abc', 'ca'], ['aa']):
            with self.assertRaises(ValueError):
                precedence.Order(bad)

    def test_joint_support_does_not_assume_independent_choices(self):
        order = precedence.Order(['ab', 'c'])
        self.assertEqual(order.answer_counts({'X': 'ab', 'Y': 'ac', 'Z': 'ca', 'W': 'bc'}),
                         {('X', 'Y', 'W'): 1, ('X', 'Y'): 1, ('X', 'Z'): 1})
        self.assertEqual(order.answer_counts({'bad': 'ba'}), {(): 3})
        self.assertIsNone(order.answer_counts({'X': 'ca'}, limit=2))
        with self.assertRaises(ValueError):
            order.answer_counts({'X': 'aca'})

    def test_order_unspecified_is_distinct_from_contradicted(self):
        q = ('These have correct adjective order:\n(1) red large box (2) large old house\n'
             'Which have correct adjective order? Return a concatenation.\n'
             '(A) old red vase\n(B) red old coat\n(C) blue wooden spoon\n(D) None of the above')
        r = calculation.inspect(q)
        self.assertIsNone(r.value)
        self.assertEqual(r.facts['entailed'], ['B'])
        self.assertEqual(r.facts['unresolved_pairs_per_choice'], {'C': 1})
        self.assertEqual(r.facts['compatible_total_orders'], 4)
        self.assertEqual(r.facts['orders_allowing_each_uncertain_choice'], {'C': 3})
        self.assertEqual(r.facts['total_orders_by_answer_set'], {'B': 1, 'BC': 3})
        self.assertEqual(set(r.facts['violated_precedence']), {'A'})
        self.assertEqual(calculation.inspect(q.replace('Return a', 'Return a guaranteed')).value, 'B')
        self.assertEqual(calculation.inspect(q.replace('blue wooden', 'large blue')).value, 'B')
        self.assertIsNone(calculation.inspect(q.replace('blue wooden', 'blue unclassified')))

    def test_custom_sort_works_in_two_languages_and_rejects_outside_alphabet(self):
        for q, expected in [('Алфавит: [бва]\nОтсортируй: ава, баба, ба.', 'ба, баба, ава'),
                            ('Alphabet: [a b]\nSort descending: ba, b, ab, a.', 'ba, b, ab, a'),
                            ('English alphabet, except x and z are swapped.\nSort: xy, zy, y.', 'zy, y, xy')]:
            self.assertEqual(calculation.inspect(q).value, expected)
        for q in ('Alphabet: [a a b]\nSort: a, b.', 'Alphabet: [ab]\nSort: a, c.'):
            self.assertIsNone(calculation.inspect(q))

    def test_replay_all_brackets_or_abstain(self):
        self.assertEqual(sequences.brackets(TRACE).facts['completion'], ')')
        self.assertEqual(sequences.brackets(TRACE.replace('stack: ( [', 'stack: ( (')).value, '2')
        self.assertEqual(sequences.brackets(TRACE.replace('3: ]', '3: )')).value, '3')
        self.assertIsNone(sequences.brackets(TRACE.replace('Step 2:', 'Step 4:')))
        self.assertIsNone(sequences.brackets(TRACE.replace(' ( [ ]', ' ( [ ] (')))
        self.assertIsNone(sequences.brackets(TRACE.split('Write')[0]).value)

    def test_annotated_trace_validates_rank_and_conservation(self):
        q = ('Sort according to the alphabet. List: zoo ant\n'
             'Step 1: First letters: "zoo": "z" (26). "ant": "a" (1).\n'
             'Step 2: Order: (1) "ant" < (26) "zoo"\nStep 3: Final order: ant zoo.\n'
             'Return "clear" if there are no mistakes.')
        self.assertEqual(calculation.inspect(q).value, 'clear')
        for target, replacement, n in [('"z" (26)', '"x" (24)', 1), ('(26) "zoo"', '(27) "zoo"', 2),
                                      ('ant zoo.', 'zoo ant.', 3)]:
            self.assertEqual(calculation.inspect(q.replace(target,replacement)).value, str(n))

    def test_exchange_aliases_are_frozen_and_replayed_in_both_directions(self):
        q = ('Initial: Alex=red, Lee=blue, Jay=green\n'
             'Moves: Alex and Lee swap (Action 1); Lee ↔ Jay; Repeat Action 1\n'
             'What does Alex hold?\n(A) red\n(B) blue\n(C) green')
        result = calculation.inspect(q)
        self.assertEqual(result.value, '(C)')
        self.assertEqual(result.facts['final'], {'Alex':'green', 'Jay':'red', 'Lee':'blue'})
        self.assertIsNone(calculation.inspect(q.replace('Repeat Action 1', 'Repeat Action 5')))
        self.assertIsNone(calculation.inspect(q.replace('Lee ↔ Jay', 'Lee ↔ Kim')))
