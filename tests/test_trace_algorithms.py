"""Cross-check common data algorithms without executing prompt text."""

from random import Random
from unittest import TestCase

from tests.test_trace_collections import trace


class AlgorithmPrograms(TestCase):
    def test_infinite_sentinels_are_allowed_only_inside_the_computation(self):
        self.assertEqual(trace('from math import inf\nreturn min([inf] + a), max([-inf] + a)', [9, 4]), '(4, 9)')
        self.assertEqual(trace('import math\nreturn math.isinf(float("-Infinity")), math.isfinite(a)', 2), '(True, True)')
        self.assertEqual(trace('return "empty" if not a else max(float("-inf"), *a)', [-7, -3]), '-3')
        for expr in ('a', '[a]', '{0: a}', '{a: 1}', '({a},)', 'a - a', 'a * 0', 'float("nan")'):
            with self.subTest(expr=expr):
                self.assertIsNone(trace('a = float("inf")\nreturn ' + expr, 0))
        self.assertIsNone(trace('a = float("nan")\nreturn a != a', 0))

    def test_path_costs_against_exhaustive_walks_on_small_grids(self):
        body = '''from math import inf
n, m = len(a), len(a[0])
cost = [inf] * (m + 1)
cost[1] = 0
for row in a:
    for j, weight in enumerate(row, 1):
        cost[j] = min(cost[j-1], cost[j]) + weight
return cost[-1]'''
        rng = Random(792433)
        for _ in range(120):
            n, m = rng.randint(1, 6), rng.randint(1, 6)
            grid = [[rng.randint(-9, 17) for _ in range(m)] for _ in range(n)]

            def walks(i, j):
                if (i, j) == (0, 0):
                    yield grid[0][0]
                if i:
                    yield from (x + grid[i][j] for x in walks(i-1, j))
                if j:
                    yield from (x + grid[i][j] for x in walks(i, j-1))

            self.assertEqual(trace(body, grid), str(min(walks(n-1, m-1))))

    def test_missing_keys_in_updates_and_deletes_are_lookup_errors(self):
        body = '''counts = {}
for k in a:
    try:
        counts[k] += 1
    except KeyError:
        counts[k] = 1
try:
    del counts['x']
except LookupError:
    counts['skipped'] = True
return counts'''
        self.assertEqual(trace(body, 'caca'), "{'c': 2, 'a': 2, 'skipped': True}")
        self.assertEqual(trace(body, 'xyxx'), "{'y': 1}")
        for action in ('del a[unknown]', 'a[unknown] += 3', 'a[0] += missing', 'del missing[0]'):
            with self.subTest(action=action):
                self.assertIsNone(trace('try: ' + action + '\nexcept KeyError: return 12', {0: 2}))

    def test_unpack_failure_consumes_the_same_prefix_as_python(self):
        body = '''it = iter(a)
try:
    x, y = it
except ValueError:
    return list(it)
return x + y'''
        self.assertEqual(trace(body, [3, 1, 4, 1, 5, 9]), '[1, 5, 9]')
        self.assertEqual(trace(body, [1]), '[]')
        self.assertEqual(trace(body, [1, 5]), '6')
        self.assertEqual(trace(body.replace('x, y', 'x, *_, y'), [1]), '[]')
        self.assertEqual(trace(body.replace('x, y', 'x, *_, y'), [1, 2, 6]), '7')
        self.assertEqual(trace('from itertools import count\nit = count()\ntry: x, y = it\n'
                               'except ValueError: return next(it)', None), '3')
        self.assertIsNone(trace('from itertools import count\ntry: x, *y = count()\n'
                                'except ValueError: return 3', None))
