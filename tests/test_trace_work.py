"""Work limits for indexed scans, sparse writes and repeated aggregation."""

from unittest import TestCase

from rivet.python_trace import Trace
from rivet.trace_values import Limits, MAX_ITEMS, MAX_WEIGHT, Unsupported
from tests.test_trace_collections import trace


class CheckedContainers(TestCase):
    def test_index_reads_charge_the_element(self):
        engine = Trace()
        self.assertEqual(engine.run('''def score(a):
    total = 0
    for i in range(len(a)):
        total += a[i]
    return total
score(list(range(2048)))'''), str(sum(range(2048))))
        self.assertLess(engine.volume, 100 * MAX_ITEMS)

    def test_bounded_updates_and_reductions_at_scale(self):
        for code, result in [('''for i in range(len(a)):
    a[i] += 1
return sum(a)''', sum(range(1, 1501))), ('''d = {}
for i in a:
    d[i] = i + 2
return sum(d.values())''', sum(range(2, 1502))), ('''b = []
for i in a:
    b.append(i)
return len(b)''', 1500)]:
            with self.subTest(body=code):
                self.assertEqual(trace(code, list(range(1500))), str(result))

    def test_subscript_checks_still_bound_every_result(self):
        for body in ('a[0] = a', 'a[0] = [a]', 'a[0] = [[1]*100]*400', 'a[0] = 2**2049',
                     'a[0] = [1]*2049', 'a *= 2000', 'd = {1: a}\na[0] = d',
                     'a.append(1.0e300**3)', 'a[0] = a[1:]\na[0][0] = a'):
            with self.subTest(body=body):
                self.assertIsNone(trace(body+'\nreturn 3', [1,2,3]))

    def test_full_cost_still_applies_to_new_objects(self):
        engine = Limits()
        data = list(range(1024))
        with self.assertRaises(Unsupported):
            for _ in range(5000):
                engine.value(data.copy())
        for data in ([1]*2049, [1]*40 + [1<<5000], [1<<1000]*1500,
                     {i:1<<1000 for i in range(1500)}, {i: i for i in range(2049)},
                     [[1]*300]*120, [1]*100 + [float('nan')]):
            with self.assertRaises(Unsupported):
                Limits().value(data)
        self.assertGreater(MAX_WEIGHT, MAX_ITEMS)
