"""Check local expression bindings, lazy sentinel loops and curried calls."""

from random import Random
from unittest import TestCase

from tests.test_trace_collections import trace


class ExpressionBindings(TestCase):
    def test_assignment_expression_tracks_only_reached_paths(self):
        body = '''out = []
it = iter(a)
while (n := next(it, None)) is not None:
    if n and (k := n % 3):
        out.append((n, k))
return out, n'''
        self.assertEqual(trace(body, [0, 4, 3, 5]), '([(4, 1), (5, 2)], None)')
        self.assertEqual(trace('n = 2\nif False and (n := a): pass\nreturn n', [0]), '2')
        self.assertIsNone(trace('n = 7\ndef f():\n    return n + (n := 6)\nreturn f()', []))

    def test_comprehension_assignment_shares_its_containing_function(self):
        body = '''i = 60
n = 0
table = [[(n := n + i) for i in row if i] for row in a]
return table, n, i'''
        rng = Random(3508)
        for _ in range(70):
            data = [[rng.randrange(-4, 6) for _ in range(rng.randrange(7))] for _ in range(5)]
            n = 0
            expected = [[(n := n + i) for i in row if i] for row in data]
            self.assertEqual(trace(body, data), repr((expected, n, 60)))

    def test_suspended_comprehension_and_nonlocal_assignment(self):
        body = '''total = 5
def prefixes():
    nonlocal total
    return ((total := total + x) for x in a)
it = prefixes()
first = next(it)
after = total
return first, after, list(it), total'''
        self.assertEqual(trace(body, [1, 2, 3]), '(6, 6, [8, 11], 11)')
        self.assertEqual(trace('n = 9\nreturn [(lambda: (n := 1))() for i in a], n', [2]), '([1], 9)')

    def test_reject_invalid_bindings_and_assignment_in_defaults(self):
        for body in ('return [(i := 1) for i in a]', 'return [i for i in (data := a)]',
                     'return [[(j := 1) for i in a] for j in a]',
                     'return [(n := x) for x in a for n in a]',
                     'def f(x=(k := 2)): return k\nreturn f()',
                     'return [i for i in a if (v := i)] or v'):
            with self.subTest(body=body):
                self.assertIsNone(trace(body, []))


class LazyCalls(TestCase):
    def test_iter_with_a_sentinel_does_not_consume_the_tail(self):
        body = '''it = iter(a)
read = lambda: next(it)
before = iter(read, 0)
return list(before), list(before), list(it)'''
        for values, expected in [([1, 2, 0, 4], ([1,2], [], [4])), ([9, 6], ([9,6], [], [])), ([], ([], [], []))]:
            self.assertEqual(trace(body, values), repr(expected))
        self.assertEqual(trace('return list(iter(a.pop, 0)), a', [5, 0, 4, 8]), '([8, 4], [5])')

    def test_partial_binds_arguments_once_and_allows_keyword_override(self):
        body = '''from functools import partial
def emit(out, x, scale=2, shift=0):
    out.append(x * scale + shift)
    return len(out)
out = []
add = partial(emit, out, shift=3)
count = partial(add, scale=5)
return list(map(count, a)), count(7, shift=-1), out'''
        self.assertEqual(trace(body, [2, 5]), '([1, 2], 3, [13, 28, 34])')
        self.assertEqual(trace('from functools import partial\nit = iter(a)\nreturn list(iter(partial(next, it, 0), 0))',
                               [1,2,3]), '[1, 2, 3]')

    def test_reject_unbounded_consumption_or_escape_of_a_callable(self):
        for body in ('return list(iter(lambda: 1, 9))', 'return list(iter(3, 4))',
                     'return partial(len, a)', 'return partial(len, a).func', 'return list(iter(len, None))',
                     'return partial(4)()', 'return partial(open, "file")()', 'return iter(lambda: 7, 0)'):
            self.assertIsNone(trace(body, [], 'from functools import partial\n'))
