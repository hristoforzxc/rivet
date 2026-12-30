"""Lexical assignments must be isolated between calls and between requests."""

from itertools import accumulate
from random import Random
from unittest import TestCase

from tests.test_trace_collections import trace


class LexicalStorage(TestCase):
    def test_nonlocal_rebinding_and_deletion(self):
        body = '''def split():
    nonlocal a
    first, *a = a
    return first
def reset():
    nonlocal a
    del a
    a = ['done']
left = split()
right = split()
before = a
reset()
return left, right, before, a'''
        self.assertEqual(trace(body, [2, 4, 6]), "(2, 4, [6], ['done'])")

    def test_cells_are_shared_across_siblings_but_private_to_each_factory_call(self):
        body = '''def make(total):
    def add(n):
        nonlocal total
        total += n
        return total
    def report():
        return total
    return add, report
add, first = make(0)
debit, second = make(7)
for n in a:
    add(n)
    debit(-n)
return first(), second()'''
        self.assertEqual(trace(body, [1, 2, 6]), '(9, -2)')

    def test_nested_generators_use_the_nearest_lexical_binding(self):
        body = '''total = -100
def running(xs):
    total = 0
    def middle():
        nonlocal total
        def update(n):
            nonlocal total
            total += n
        for item in xs:
            update(item)
            yield total
    yield from middle()
return list(running(a)), total'''
        rng = Random(6139)
        for _ in range(80):
            data = [rng.randrange(-10, 14) for _ in range(rng.randrange(12))]
            self.assertEqual(trace(body, data), repr((list(accumulate(data)), -100)))

    def test_invalid_or_nonlocal_only_in_a_branch_is_not_a_local_answer(self):
        for body in ('nonlocal a\nreturn a', 'nonlocal examine\nreturn 1',
                     'def f():\n    nonlocal len\n    return 1\nreturn f()',
                     'def f(a):\n    nonlocal a\n    return 1\nreturn f(0)',
                     'def f():\n    a = 1\n    nonlocal a\n    return a\nreturn f()',
                     'def f():\n    nonlocal a\n    a: int = 4\n    return a\nreturn f()',
                     'def f():\n    if a: nonlocal a\n    return 1\nreturn f()',
                     'def f():\n    nonlocal a\n    del a\n    return a\nreturn f()',
                     'def f():\n    global x\n    x = 1\nreturn 1'):
            with self.subTest(body=body):
                self.assertIsNone(trace(body, [1, 2]))


class Consumption(TestCase):
    def test_eager_comprehensions_propagate_next_failure_to_the_call_site(self):
        for expr in ('[next(it) for i in range(4)]', '{next(it) for i in range(4)}',
                     '{i: next(it) for i in range(4)}', '[i for i in range(4) if next(it)]',
                     '[x for i in range(3) for x in [next(it)]]'):
            body = f'it = iter(a)\ntry: return {expr}\nexcept StopIteration: return "short"'
            with self.subTest(expr=expr):
                self.assertEqual(trace(body, [2, 4]), "'short'")

    def test_generator_expression_must_not_turn_runtime_errors_into_answers(self):
        for expr in ('next(it) for i in range(3)', 'i for i in range(3) if next(it)',
                     '[next(it) for _ in range(2)] for i in range(2)'):
            body = f'it = iter(a)\ntry: return list({expr})\nexcept StopIteration: return "short"'
            self.assertIsNone(trace(body, [4]))
