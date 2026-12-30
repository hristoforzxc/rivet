"""Check ordered reductions against Python without running code from requests."""

from itertools import accumulate, batched, count, filterfalse, islice
from operator import itemgetter
import random
from statistics import mean, median, multimode
from unittest import TestCase

from tests.test_trace_collections import trace


class Reductions(TestCase):
    def test_itemgetter_orders_records_without_mutation(self):
        data = [('elm', 8), ('fir', 2), ('ash', 2), ('oak', 7), ('gum', 2)]
        body = '''from operator import itemgetter as fields
order = fields(-1, 0)
ordered = sorted(a, key=order)
return list(map(fields(0), ordered)), a'''
        expected = [name for name, n in sorted(data, key=lambda pair: (pair[1], pair[0]))]
        self.assertEqual(trace(body, data), repr((expected, data)))
        self.assertEqual(trace('from operator import itemgetter\nreturn itemgetter("b", "a", "b")(a)',
                               {'a': 12, 'b': 3}), '(3, 12, 3)')
        self.assertEqual(trace('import operator as op\ntry: return op.itemgetter("x")(a)\nexcept KeyError: return -1',
                               {}), '-1')
        self.assertEqual(trace('from collections import defaultdict\nfrom operator import itemgetter\n'
                               'd=defaultdict(list)\nitemgetter(4)(d).extend(a)\nreturn dict(d)', [6]), '{4: [6]}')

    def test_infinite_sources_are_lazy_and_share_a_cursor(self):
        body = '''import itertools as it
current = it.count(start=7, step=-3)
chunk = it.batched(it.islice(current, len(a)), 3)
first = next(chunk)
return first, next(current), list(chunk), next(current)'''
        for size in range(1, 27):
            current = count(start=7, step=-3)
            chunk = batched(islice(current, size), 3)
            self.assertEqual(trace(body, list(range(size))), repr((next(chunk), next(current), list(chunk), next(current))))
        self.assertEqual(trace('from itertools import filterfalse\nreturn list(filterfalse(None, a))',
                               [0, 1, '', True, [], False]), "[0, '', [], False]")
        self.assertEqual(trace('from itertools import count\nreturn next(count(-2))', []), '-2')

    def test_differential_on_fresh_measurements(self):
        rng = random.Random(217414)
        body = '''from statistics import mean, median, multimode
from itertools import accumulate, batched, filterfalse
from operator import itemgetter
series = list(filterfalse(lambda x: x<0, a))
deltas = list(accumulate(series, initial=1))
samples = list(map(itemgetter(0), batched(deltas, 4)))
return samples, mean(a), median(a), multimode(a), sum(set(a))'''
        for i in range(130):
            values = [rng.randint(-5, 20) for _ in range(1+i % 42)]
            series = filterfalse(lambda v: v < 0, values)
            samples = list(map(itemgetter(0), batched(accumulate(series, initial=1), 4)))
            expected = (samples, mean(values), median(values), multimode(values), sum(set(values)))
            self.assertEqual(trace(body, values), repr(expected))

    def test_integer_set_reductions_and_readonly_keys(self):
        body = '''rows = {frozenset(pair): i for i, pair in enumerate(a)}
other = frozenset([4, 3])
return rows[other], sorted(other.union({1})), sum(other), max(other), isinstance(other, frozenset)'''
        self.assertEqual(trace(body, [[1, 2], [3, 4], [4, 3]]), '(2, [1, 3, 4], 7, 4, True)')
        self.assertEqual(trace('return sum(set(a), start=8)', [2, 1, 3, 1, 1]), '14')
        self.assertEqual(trace('return sum(set(a))', []), '0')
        self.assertEqual(trace('return sorted(set(frozenset(a)))', [3, 2, 1, 1]), '[1, 2, 3]')
        self.assertEqual(trace('return frozenset(a).isdisjoint([3, 4])', [1, 2]), 'True')

    def test_declines_unordered_results_unsupported_inputs_and_excess_work(self):
        for body in ('return frozenset(a)', 'return list(frozenset(a))', 'return str(frozenset(a))',
                     'return iter(frozenset(a))', 'return sorted(frozenset(a),key=lambda x:0)',
                     'return sum({1e16, -1e16, 0.5})', 'return sum(set(a), start=0.5)',
                     'from itertools import count\nreturn list(count())',
                     'from itertools import count\nreturn next(count(0, "a"))',
                     'from itertools import batched\nreturn next(batched(a, 10**12))',
                     'from itertools import batched\nreturn next(batched(a, 0))',
                     'import operator\nreturn operator.itemgetter()(a)',
                     'import operator\nreturn operator.itemgetter(0)(operator)',
                     'import operator\nreturn operator.attrgetter("A")(a)',
                     'from statistics import median\nreturn median(set(a))',
                     'from statistics import mean\nreturn mean([None, 1])',
                     'from statistics import mean\nreturn mean(range(10**8))'):
            with self.subTest(body=body):
                self.assertIsNone(trace(body, [1, 2, 3]))
