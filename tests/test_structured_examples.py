"""Check size-coupled probes against separate validators and real drafts."""

import inspect
from pathlib import Path
import tempfile
import unittest

from rivet import evidence, reference, streams
from rivet.workspace import Workspace


def trial(fn, controls, source):
    subject = evidence.Examples('work.py', 'work', fn.__name__,
                                tuple((a, {}, fn(*a)) for a in controls), inspect.signature(fn))
    return reference.predict(subject, source, 5)


class StructuredExamples(unittest.TestCase):
    def test_threshold_search_crosses_observed_values_and_pair_sums(self):
        def count(xs, k):
            return sum(x + y <= k for i, x in enumerate(xs) for y in xs[:i])
        controls = [([2, 9], 7), ([4, 5, 8], 9)]
        code = '''def reference(xs, k):
    return sum(xs[i] + xs[j] <= k for i in range(len(xs)) for j in range(i))
def cases(): yield ([10, 23, 31], 25)
def valid_case(xs, k):
    return 2 <= len(xs) <= 4 and xs == sorted(set(xs)) and min(xs) >= 2 and 5 <= k <= 50'''
        sample = trial(count, controls, code)
        probes = {k for (xs, k), _, _ in sample.cases if xs == [10, 23, 31]}
        self.assertTrue({22, 23, 24, 32, 33, 34} <= probes, probes)
        self.assertTrue(all(count(*a) == y and 5 <= a[1] <= 50 and a[0] == sorted(set(a[0]))
                            for a, _, y in sample.cases))
        with tempfile.TemporaryDirectory() as folder:
            workspace = Workspace(Path(folder))
            workspace.write('work.py', 'def count(xs, k):\n'
                            '    return sum(x + y < k for i, x in enumerate(xs) for y in xs[:i])')
            report = sample.run(workspace, 4)
            self.assertLess(report['passed'], report['total'])

    def test_touching_disjoint_and_overlapping_intervals(self):
        def intersect(a, b, c, d):
            return max(a, c) <= min(b, d)
        code = '''def reference(a, b, c, d): return a <= d and c <= b
def cases(): yield (4, 12, 17, 21)
def valid_case(a, b, c, d): return 0 <= a <= b <= 30 and 0 <= c <= d <= 30'''
        sample = trial(intersect, [(0, 7, 9, 11), (4, 7, 5, 9)], code)
        probes = {a: y for a, _, y in sample.cases}
        for x in (11, 12, 13):
            self.assertIs(probes.get((4, 12, x, 21)), x <= 12)
        self.assertTrue(all(a <= b and c <= d for a, b, c, d in probes))

    def test_permutations_ties_and_periodic_runs_keep_type_and_length(self):
        for values in ([8, 3, 7, 5, 9], (8, 3, 7, 5, 9), 'hcgei'):
            with self.subTest(values=values):
                def rises(values):
                    return sum(a < b for a, b in zip(values, values[1:]))
                code = '''def reference(values):
    return sum(values[i-1] < values[i] for i in range(1, len(values)))
def cases(): yield (SEED,)
def valid_case(values): return len(values) == 5'''.replace('SEED', repr(values))
                controls = [(values[::-1],), (values[2:] + values[:2],)]
                sample = trial(rises, controls, code)
                seqs = [a for (a,), _, _ in sample.cases]
                self.assertTrue(all(type(x) is type(values) and len(x) == 5 for x in seqs))
                self.assertTrue(any(list(x) == sorted(values) for x in seqs))
                self.assertTrue(any(list(x) == sorted(values, reverse=True) for x in seqs))
                self.assertTrue(any(len(set(x)) == 1 for x in seqs))
                self.assertTrue(any(len(set(x)) == 2 and x[:-2] == x[2:] for x in seqs))

    def test_matching_vectors_change_size_together_and_reveal_singleton_failure(self):
        def cost(n, units, rates):
            return sum(x*y for x, y in zip(units, rates, strict=True))
        controls = [(2, [1, 2], (4, 5)), (3, [3, 4, 5], (4, 5, 6))]
        source = '''def reference(n, units, rates):
    return sum(units[i]*rates[i] for i in range(n))
def cases(): yield (3, [2, 4, 7], (1, 3, 8))
def valid_case(n, units, rates):
    return 1 <= n <= 4 and n == len(units) == len(rates) and all(1 <= v < 10 for v in [*units,*rates])'''
        sample = trial(cost, controls, source)
        self.assertEqual(sample.cases[0], ((3, [2, 4, 7], (1, 3, 8)), {}, 70))
        self.assertIn(((1, [2], (1,)), {}, 2), sample.cases)
        self.assertIn(((1, [7], (8,)), {}, 56), sample.cases)
        self.assertEqual({a[0] for a, _, _ in sample.cases}, {1, 2, 3, 4})
        for (n, units, rates), _, expected in sample.cases:
            self.assertIs(type(units), list)
            self.assertIs(type(rates), tuple)
            self.assertEqual((n, n), (len(units), len(rates)))
            self.assertEqual(cost(n, units, rates), expected)
        with tempfile.TemporaryDirectory() as folder:
            workspace = Workspace(Path(folder))
            workspace.write('work.py', 'def cost(n, units, rates):\n'
                            '    return 0 if n == 1 else sum(x*y for x, y in zip(units, rates))\n')
            verified = sample.run(workspace, 5)
            self.assertIn(dict(call='cost(1, [2], (1,))', expected='2', actual='0'), verified['mismatches'])

    def test_matrix_interior_and_coupled_width(self):
        def total(h, w, rows):
            return sum(map(sum, rows))
        controls = [(1, 1, [(8,)]), (2, 2, [(1, 0), (2, 3)])]
        code = '''def reference(h, w, rows): return sum(v for row in rows for v in row)
def cases(): yield (2, 3, [(5, 6, 7), (8, 9, 2)])
def valid_case(h, w, rows):
    return (len(rows) == h and 1 <= h <= 4 and 1 <= w <= 4 and all(len(r) == w for r in rows)
            and all(0 <= x <= 9 for r in rows for x in r))'''
        cases = trial(total, controls, code).cases
        self.assertIn(((2, 1, [(5,), (8,)]), {}, 13), cases)
        self.assertIn(((1, 3, [(8, 9, 2)]), {}, 19), cases)
        self.assertTrue(any(h == 2 and w == 3 and 0 in rows[1] for (h, w, rows), _, _ in cases))
        self.assertTrue(all(len(a[2]) == a[0] and all(len(r) == a[1] for r in a[2])
                            and total(*a) == value for a, _, value in cases))
        self.assertEqual(cases, trial(total, controls, code).cases)

    def test_matrix_with_implicit_square_dimensions(self):
        def diag(rows):
            return sum(row[i] for i, row in enumerate(rows))
        controls = [([[6]],), ([[2, 3], [4, 5]],)]
        code = '''def reference(rows): return sum(rows[i][i] for i in range(len(rows)))
def cases(): yield ([[1, 2], [3, 4]],)
def valid_case(rows): return 1 <= len(rows) <= 3 and all(len(r) == len(rows) for r in rows)'''
        cases = trial(diag, controls, code).cases
        self.assertIn((([[1]],), {}, 1), cases)
        self.assertTrue(any(len(a[0]) == 3 for a, _, _ in cases))

    def test_counted_stdin_vectors_get_new_legal_sizes(self):
        public = streams.Samples('sum.py', (('2\n4 5\n', '9'), ('1\n6\n', '6')))
        code = '''def reference(data): return str(sum(map(int, data.split()[1:])))
def valid_input(data):
    n, *xs = map(int, data.split())
    return 1 <= n <= 4 and n == len(xs) and all(1 <= x <= 9 for x in xs)'''
        cases = streams.predict(public, code, ['3\n3 5 8'], 5).cases
        self.assertEqual(cases[0], ('3\n3 5 8\n', '16'))
        self.assertIn(('1\n3\n', '3'), cases)
        self.assertGreaterEqual(len({int(data.split()[0]) for data, _ in cases}), 3)
        self.assertTrue(all(int(data.split()[0]) == len(data.split())-1 for data, _ in cases))
        self.assertEqual(len(cases), 6)

    def test_rectangular_stdin_and_inline_counts(self):
        cases = streams._proposals(['2 3\n1 2 3\n4 5 6\n'], set())
        self.assertIn('2 1\n1\n4\n', cases[:5])
        self.assertIn('1 3\n1 2 3\n', cases[:5])
        self.assertIn('1 4\n', streams._proposals(['3 4 5 6\n'], set())[:5])
        self.assertIn('1\n1\n8\n', streams._proposals(['1\n3\n8 9 7\n'], set())[:5])
        self.assertIn('1\n3\n5\n', streams._proposals(['3\n3 2 1\n5 4 3\n'], set())[:5])
        self.assertNotIn('1\nred\n', streams._proposals(['3\nred green blue\n'], set()))
