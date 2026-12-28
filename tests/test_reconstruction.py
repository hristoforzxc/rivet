"""Round-trip transposed damage lists and arbitrary walks around partially known rings."""

from collections import deque
from random import Random
from unittest import TestCase

from rivet import calculation, constraints, tables
from tools.reasoning_route import NeedsModel, route


class MatrixRepair(TestCase):
    def test_column_and_row_major_replacement_round_trip(self):
        rng = Random(83)
        for _ in range(65):
            height, width = rng.randint(2, 14), rng.randint(2, 10)
            data = [[rng.choice([str(i * width + j)]*4 + ['null']) for j in range(width)] for i in range(height)]
            broken = [row[:] for row in data]
            broken[0][0] = broken[-1][-1] = 'ERROR'
            for _ in range(rng.randrange(1, height * width)):
                broken[rng.randrange(height)][rng.randrange(width)] = 'ERROR'
            header = [[f'x{i}' for i in range(width)], ['---'] * width]
            body = '\n'.join('|'+'|'.join(row)+'|' for row in header + broken)
            for order in ('row', 'column'):
                raw, corrupt = (data, broken) if order == 'row' else (zip(*data), zip(*broken))
                cells = [x for a, b in zip(raw, corrupt) for x, y in zip(a, b) if y == 'ERROR']
                prompt = (f'Table with {height+1} rows (including header) and {width} columns.\n{body}\n'
                          f'Restore cells marked "ERROR" in {order}-order: [{", ".join(cells)}]')
                self.assertEqual(tables.restore(prompt).data, data)
                for damaged in (prompt.replace(']', ', 1]'), prompt.replace(']', ',]'),
                                prompt + ' column-order row-order', prompt.replace('[', '[ERROR, '),
                                prompt.replace('in ', 'not in '), prompt.replace(f'{order}-order', 'reverse order')):
                    with self.assertRaises(ValueError):
                        tables.restore(damaged)


class RingWalk(TestCase):
    prefix = ('A circular grid consisting of {} connected dots. Initially, you are positioned at the top, '
              'where you find a tree. ')
    suffix = '. What will you find? If you have not seen the object, answer "unknown".'

    def test_landmarks_match_rotation_oracle(self):
        rng = Random(515)
        for _ in range(128):
            size = rng.randint(3, 50)
            circle = deque(['tree'] + [f'item-{j}' for j in range(size-1)])
            seen, moves = {'tree'}, []
            for i in range(rng.randint(3, 40)):
                hops, sign = rng.randint(1, 2000), rng.choice([1, -1])
                circle.rotate(-sign * hops)
                direction = 'clockwise' if sign > 0 else 'counter-clockwise'
                line = f'You move around the ring by {hops} steps in a {direction} direction'
                if rng.randrange(3) == 0:
                    seen.add(circle[0])
                    line += ', where you find a ' + circle[0]
                moves.append(line)
            item = calculation.inspect(self.prefix.format(size) + '. '.join(moves) + self.suffix)
            self.assertEqual(item.value, circle[0] if circle[0] in seen else 'unknown')

    def test_contradiction_unsupported_move_and_implicit_unknown(self):
        line = self.prefix.format(6) + 'You move around the ring by 6 steps in a clockwise direction'
        self.assertIsNone(calculation.inspect(line + ', where you see a rock' + self.suffix))
        self.assertIsNone(calculation.inspect(line + '. Then turn left' + self.suffix))
        self.assertIsNone(calculation.inspect(line + self.suffix + line + self.suffix))
        self.assertIsNone(calculation.inspect(line.replace('Initially', 'The ring changes after each step. Initially')
                                              + self.suffix))
        self.assertIsNone(calculation.inspect(line.replace('by 6', 'by 5') + '. What will you find?').value)


class CrossingConventions(TestCase):
    query = ('SVG path element: M 0 0 L 3 0 L 3 3 L 0 3 Z M -1 1 L 4 1 . Select the shapes:\n'
             '1. square\n2. rectangle that is not a square\n3. right triangle\n(A) only 1\n(B) only 3')

    def test_choice_helps_predict_but_does_not_prove_a_convention(self):
        q = self.query + '\nGive only the final answer.'
        item = calculation.for_prompt(q)
        self.assertIsNone(item.value)
        self.assertIn('assumption', item.facts)
        self.assertEqual(route(q), '(A)')
        self.assertEqual(calculation.direct_result(q, constraints.directives(q), item), route(q))
        for extra in ['(C) none of the above', '(C) only 1', 'Consider intersections carefully.',
                      'Do not ignore crossings.', 'Ignore crossings. Count crossings as vertices.',
                      'Explain your choice.']:
            with self.subTest(extra=extra), self.assertRaises(NeedsModel):
                route(self.query + '\n' + extra + '\nGive only the final answer.')

    def test_explicit_junction_instructions_and_exhausted_choices(self):
        q = self.query + '\n(C) none of the above'
        for instruction, expected in [('Join only at shared endpoints.', '(A)'),
                                      ('Count all crossings as vertices.', '(C)')]:
            self.assertEqual(calculation.inspect(q + '\n' + instruction).value, expected)
        self.assertEqual(calculation.inspect(q.replace('only 1', '1 and 3')).value, '(C)')
        self.assertIsNone(calculation.inspect(q + '\n(D) none of the above'))
