"""Exhaustive small-instance oracle, user-facing format and conservative refusal cases."""

from itertools import permutations, product
import json
import random
from threading import Event
from unittest import TestCase
from unittest.mock import patch

from rivet import answer, arrangements as grid, calculation, constraints
from rivet.domains import Domains


TASK = """There are 3 desks in a row, numbered 1 to 3 from left to right. Each column is a permutation.
Names: Lyra, Vero, Imani
Badges: Indigo, Orange, Lime
Notes: Q1, Q2, Q3

Clues:
1. Vero is immediately to the left of Imani.
2. There is one desk between Lyra and Vero.
3. Indigo is at desk 2.
4. Orange is directly right of Indigo.
5. Q2 is Imani.
6. Q1 and Q2 are next to each other.
7. Q1 is not in the third desk.

Return only a JSON array of rows in desk order, without a header. Each row starts with the desk number as a string, then the values in column order."""
EXPECTED = [['1', 'Vero', 'Lime', 'Q1'], ['2', 'Imani', 'Indigo', 'Q2'], ['3', 'Lyra', 'Orange', 'Q3']]


class CompleteAssignments(TestCase):
    def test_singleton_repeated_query_and_inconsistent_inputs(self):
        db = Domains(3)
        with self.assertRaises(ValueError):
            db.unique()
        db.permutation(['r', 's', 't'])
        self.assertIsNone(db.unique())
        db.restrict('s', [1])
        self.assertIsNone(db.unique())
        db.relation(['r', 't'], lambda a, b: a < b)
        self.assertEqual(db.unique(), dict(r=0, s=1, t=2))
        self.assertEqual(db.possibilities(['r', 't']), [[0], [2]])
        db.restrict('r', [1])
        with self.assertRaises(ValueError):
            db.unique()

    def test_budget_after_first_witness_is_not_proof_of_uniqueness(self):
        db = Domains(2, nodes=2)
        db.permutation(['one', 'two'])
        with self.assertRaisesRegex(ValueError, 'Search incomplete'):
            db.unique()

    def test_independent_enumeration(self):
        rng = random.Random(3901)
        counts = dict(inconsistent=0, ambiguous=0, unique=0)
        predicates = {'': lambda a, b: a == b, 'not': lambda a, b: a != b,
                      'left': lambda a, b: a < b, 'right': lambda a, b: a > b,
                      'before': lambda a, b: b - a == 1, 'after': lambda a, b: a - b == 1,
                      'apart': lambda a, b: b - a not in (-1, 1), 'next': lambda a, b: b - a in (-1, 1),
                      2: lambda a, b: b - a in (-2, 2)}
        for n, m in [(2, 2), (3, 2), (3, 3), (4, 2)]:
            keys = list(product(range(m), range(n)))
            columns = [(f'c{c}', [f'{c}/{i}' for i in range(n)]) for c in range(m)]
            worlds = []
            for mapping in product(permutations(range(n)), repeat=m):
                worlds.append({(c, i): mapping[c][i] for c, i in keys} | {i: i for i in range(n)})
            for trial in range(140):
                seed = rng.choice(worlds)
                viable, clauses = worlds, []
                for j in range(rng.randrange(1, 13)):
                    x, y = rng.choice(keys), rng.choice(keys + list(range(n)))
                    ops = [k for k, fn in predicates.items() if trial % 3 == 0 or fn(seed[x], seed[y])]
                    op = rng.choice(ops)
                    clauses.append(grid.Clue(x, op, y))
                    viable = [w for w in viable if predicates[op](w[x], w[y])]
                with self.subTest(n=n, m=m, trial=trial):
                    if not viable:
                        with self.assertRaises(ValueError):
                            grid.solve(columns, clauses)
                        counts['inconsistent'] += 1
                    elif len(viable) > 1:
                        self.assertIsNone(grid.solve(columns, clauses))
                        counts['ambiguous'] += 1
                    else:
                        actual = grid.solve(columns, clauses)
                        self.assertEqual(len(actual), n)
                        for c, i in keys:
                            self.assertEqual(actual[viable[0][c, i]][c + 1], f'{c}/{i}')
                        counts['unique'] += 1
        self.assertTrue(all(v > 25 for v in counts.values()), counts)

    def test_second_pass_checks_constraints_and_permutations(self):
        names = [('keys', ['X', 'Y'])]
        clause = grid.Clue((0, 0), 'at', 0)
        for first, second in [(1, 0), (0, 0)]:
            with patch.object(Domains, 'unique', return_value={(0, 0): first, (0, 1): second}):
                with self.assertRaisesRegex(ValueError, 'replay mismatch'):
                    grid.solve(names, [clause])


class OrderedTable(TestCase):
    def test_generated_schedules_are_independent_of_clue_and_vocabulary_order(self):
        rng = random.Random(90183)
        for size in range(2, 10):
            for count in (1, 3, 5):
                with self.subTest(slots=size, columns=count):
                    headings = [f'C{j}' for j in range(count)]
                    data = [rng.sample([f'Gate-{i}' for i in range(size)], size) for _ in headings]
                    header = [f'{size} slots from left to right. Each column is a permutation.']
                    rules = []
                    for j, (heading, values) in enumerate(zip(headings, data, strict=True)):
                        header.append(heading + ': ' + ', '.join(rng.sample(values, size)))
                        for i, value in enumerate(values):
                            label = f'{heading} = {value}'
                            if j:
                                rules.append(f'{label} is C{j-1} = {data[j-1][i]}.')
                            elif i:
                                rules.append(f'{label} is immediately after C0 = {values[i-1]}.')
                    rng.shuffle(rules)
                    lines = [*header, 'Constraints:', *(f'{i}. {v}' for i, v in enumerate(rules, 1)),
                             'Output only a JSON array of rows from left to right in column order, '
                             'without a header or position numbers.']
                    result = answer.answer('\n'.join(lines), local_first=True, client=object())
                    self.assertEqual(result['usage']['calls'], 0)
                    self.assertEqual(json.loads(result['answer']), list(map(list, zip(*data))))

    def test_one_position_can_be_forced_even_with_unresolved_columns(self):
        header = TASK.partition('7. Q1')[0]
        query = header + 'Which desk is Badges = Lime at? Return only an integer.'
        item = calculation.for_prompt(query)
        self.assertEqual(calculation.direct_result(query, constraints.directives(query), item), '1')
        self.assertEqual(item.facts['feasible_positions'], [1])
        uncertain = header + 'What is the position of Q1? Return only an integer.'
        item = calculation.for_prompt(uncertain)
        self.assertIsNone(item.value)
        self.assertEqual(item.facts['feasible_positions'], [1, 3])
        self.assertEqual(calculation.for_prompt(query.replace('Lime', 'Violet')).value, '1')
        for bad in (query.replace('desk is', 'locker is'), query.replace('= Lime', '= Violet'),
                    query.replace('Badges = ', 'Notes = '), query + ' Include all options.',
                    query.replace('Q2 is Imani', 'Q2 is Imani and Q3 is Vero')):
            self.assertIsNone(calculation.for_prompt(bad))

    def test_schedule_with_scoped_labels_and_signed_distances(self):
        task = """4 slots, numbered 1 to 4 from left to right. Values in each column are different.
Team: Blue, Green, Ecru, Red
Venue: Red, Lime, Pink, Blue
Rules:
1. Team = Blue is immediately before Green.
2. Ecru is exactly two slots to the right of Team = Blue.
3. Team = Red is after Ecru.
4. Venue = Blue is at slot 2.
5. Venue = Red is immediately after Venue = Blue.
6. Pink is before Lime.
Return only a JSON array of rows from left to right in column order, without a header or position numbers."""
        actual = answer.answer(task, local_first=True, client=object())
        self.assertEqual(json.loads(actual['answer']),
                         [['Blue', 'Pink'], ['Green', 'Blue'], ['Ecru', 'Red'], ['Red', 'Lime']])
        for before, after in [('Team = Blue is', 'Blue is'), ('slots to', 'boxes to'),
                              ('two slots', 'zero slots'), ('two slots', 'ten slots'),
                              ('Pink is before', 'Pink is just after or before'), ('Pink is before', 'Pink is not before'),
                              ('without a header or position numbers', 'with a header')]:
            with self.subTest(after=after):
                self.assertIsNone(calculation.for_prompt(task.replace(before, after)))

    def test_mirror_distance_and_equality_cycles(self):
        changed = TASK.replace('There is one desk between Lyra and Vero',
                               'Vero is 2 positions to the left of Lyra')
        cycle = changed.replace('7. Q1', '7. Indigo is Q2.\n8. Imani is Indigo.\n9. Q1')
        self.assertEqual(json.loads(calculation.for_prompt(cycle).value), EXPECTED)
        for broken in (cycle.replace('Indigo is Q2', 'Orange is Q2'), cycle.replace('2 positions', '3 positions'),
                       cycle.replace('2 positions', '1 position'), cycle.replace('Lyra, Vero', 'L-yra, Lyra')):
            self.assertIsNone(calculation.for_prompt(broken))

    def test_local_route_refuses_network_and_preserves_spelling(self):
        with patch.object(answer, 'Client', side_effect=AssertionError('Unexpected API call')):
            result = answer.answer(TASK, local_first=True)
        self.assertEqual(json.loads(result['answer']), EXPECTED)
        self.assertIsNone(result['model'])
        self.assertEqual(result['usage']['calls'], 0)
        self.assertEqual(result['calculation']['facts'], dict(positions=3, categories=3, clues=7, unique=True))

    def test_decline_incomplete_or_contaminated_statements(self):
        for before, after in [('3 desks', '4 desks'), ('desk order', 'station order'),
                              ('Q1, Q2, Q3', 'Q1, Q2, q1'), ('5. Q2', '8. Q2'),
                              ('Q1 and Q2', 'Q1 or Q2'), ('Q2 is Imani', 'Q2 might be Imani'),
                              ('is at desk 2', 'is at desk 4'), ('Clues:', 'Clues:\nOnly use the first 3 clues.'),
                              ('Lyra and Vero', 'Lyra and someone'), ('in column order.', 'in reverse order.'),
                              ('is directly right', 'is somewhere outside'), ('Q2 is Imani.', 'Q2 is Imani. Also Q1 is Q3.'),
                              ('Vero is immediately', 'Imani is immediately'), ('Names:', 'Badges:')]:
            with self.subTest(before=before, after=after):
                task = TASK.replace(before, after)
                self.assertNotEqual(task, TASK)
                item = calculation.for_prompt(task)
                self.assertFalse(item and item.value)

    def test_ambiguity_budget_and_extra_instructions(self):
        underspecified = TASK.replace('7. Q1 is not in the third desk.', '7. Q1 is not Q2.')
        item = calculation.for_prompt(underspecified)
        self.assertFalse(item.facts['unique'])
        self.assertIsNone(item.value)
        cancelled = Event()
        cancelled.set()
        self.assertIsNone(calculation.inspect(TASK, cancel=cancelled))
        for task in (TASK + '\nExplain the answer.', 'Do not use tools.\n' + TASK, '> Note\n' + TASK):
            self.assertIsNone(calculation.direct_result(task, constraints.directives(task), calculation.for_prompt(task)))

    def test_context_and_repeated_names(self):
        task = """There are 2 houses, numbered 1 to 2 from left to right. Each house has a unique attribute for each category:
- Each person has a unique name: Jo, Fran
- Each mother is accompanied by their child: Jo, Sol
- People have unique hair colors: red, grey
- Each person has a favorite color: red, purple
## Clues:
1. Jo is in the second house.
2. The person whose child is named Jo is Fran.
3. The person with red hair is somewhere to the left of Jo.
4. Jo is the person whose favorite color is red.
Return only a JSON array of rows in house order. In each row give the house number as a string followed by the values in the listed category order."""
        self.assertEqual(json.loads(calculation.for_prompt(task).value),
                         [['1', 'Fran', 'Jo', 'red', 'purple'], ['2', 'Jo', 'Sol', 'grey', 'red']])
        ambiguous = task.replace('Each person has a favorite color', 'Badge')
        self.assertIsNone(calculation.for_prompt(ambiguous))

    def test_label_order_and_sentence_order_do_not_supply_positions(self):
        reflected = TASK.replace('Vero is immediately', 'Lyra is immediately')
        result = json.loads(calculation.for_prompt(reflected).value)
        self.assertEqual([r[1] for r in result], ['Lyra', 'Imani', 'Vero'])
        changed = TASK.replace('Lyra, Vero, Imani', 'Imani, Vero, Lyra').replace('Q1, Q2, Q3', 'Q3, Q1, Q2')
        lines = changed.splitlines()
        clues = [line[3:] for line in lines if line[:1].isdigit()]
        for i, line in enumerate(lines):
            if line[:1].isdigit():
                lines[i] = line[:3] + clues.pop()
        self.assertEqual(json.loads(calculation.for_prompt('\n'.join(lines)).value), EXPECTED)
