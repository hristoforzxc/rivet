"""Check the observable order of one-shot inputs to the Python tracer."""

import itertools
import random
from unittest import TestCase

from tests.test_trace_collections import trace


class StreamConsumers(TestCase):
    def test_dict_copies_each_pair_at_insertion(self):
        body = '''pair = [0, 0]
def change(x):
    pair[:] = [x, x * 2]
    return pair
return dict(map(change, a))'''
        self.assertEqual(trace(body, [3, 7, 2]), '{3: 6, 7: 14, 2: 4}')
        self.assertEqual(trace('return dict(iter((x,x+1)) for x in a)', [1, 4]), '{1: 2, 4: 5}')
        self.assertIsNone(trace('return dict([iter(a)])', [1, 2, 3]))

    def test_sequence_sum_retains_the_partial_value(self):
        body = '''cell = []
def change(x):
    cell.append(x)
    return cell
return sum(map(change, a), [])'''
        self.assertEqual(trace(body, [1, 3, 6]), '[1, 1, 3, 1, 3, 6]')
        self.assertEqual(trace('return sum((a[:i] for i in range(4)), start=[7])', [2, 4, 8]),
                         '[7, 2, 2, 4, 2, 4, 8]')

    def test_set_update_observes_earlier_writes_and_short_circuit(self):
        body = '''s = set()
s.update(len(s) for _ in a)
t = iter(a)
seen = s.isdisjoint(t)
return sorted(s), seen, list(t)'''
        self.assertEqual(trace(body, [8, 0, 4]), '([0, 1, 2], False, [4])')
        self.assertEqual(trace('s = {1, 2, 3}\ns.difference_update(len(s) for x in a)\nreturn sorted(s)',
                               [0, 0]), '[1]')
        self.assertEqual(trace('t = iter(a)\nreturn {2}.issuperset(t), list(t)', [2, 3, 7]), '(False, [7])')

    def test_zero_product_never_requests_an_item(self):
        body = '''from itertools import product
t = iter(a)
return list(product(t, repeat=0)), list(t)'''
        self.assertEqual(trace(body, [1, 2, 3]), '([()], [1, 2, 3])')

    def test_chain_gets_an_iterator_only_when_the_next_input_is_reached(self):
        body = '''from itertools import chain
table = {1: 3}
items = chain(a, table)
first = next(items)
table[2] = 6
return first, list(items)'''
        self.assertEqual(trace(body, [9, 8]), '(9, [8, 1, 2])')

    def test_finite_consumption_of_cycles_and_shared_streams(self):
        body = '''from itertools import cycle, islice, tee, repeat
left, right = tee(iter(a))
p = list(islice(left, 2))
return p, list(right), list(left), list(islice(cycle(a), 7)), list(zip(a, repeat(8)))'''
        rng = random.Random(48271)
        for _ in range(64):
            data = [rng.randrange(-9, 9) for _ in range(rng.randrange(8))]
            expected = (data[:2], data, data[2:], list(itertools.islice(itertools.cycle(data), 7)),
                        list(zip(data, itertools.repeat(8))))
            self.assertEqual(trace(body, data), repr(expected))

    def test_unbounded_consumption_and_large_fanout_fall_back(self):
        for body in ('return list(repeat(1))', 'return sum(cycle(a))', 'return len(tee(a, 10**9))',
                     'return dict(repeat((1, 2)))', 'return set().union(cycle(a))',
                     'return list(islice(cycle(set(a)), 1))', 'return list(tee(a, -1))'):
            with self.subTest(body=body):
                self.assertIsNone(trace(body, [3, 5], 'from itertools import cycle, islice, tee, repeat\n'))
