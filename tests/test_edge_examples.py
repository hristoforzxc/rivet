"""Use a separate domain check before adding or deleting edges in stdin."""

from pathlib import Path
import tempfile
import unittest

from rivet import streams
from rivet.workspace import Workspace


REFERENCE = '''def parse(data):
    size, *rows = data.splitlines()
    n, m = map(int, size.split())
    edges = [tuple(map(int, s.split())) for s in rows]
    return n, m, edges

def valid_input(data):
    n, m, edges = parse(data)
    return (1 <= n <= 6 and m == len(set(edges)) == len(edges)
            and all(1 <= a < b <= n for a, b in edges))

def reference(data):
    n, m, edges = parse(data)
    labels = list(range(n+1))
    for a, b in edges:
        if labels[a] == labels[b]: return 'cycle'
        labels = [labels[a] if x == labels[b] else x for x in labels]
    return 'forest'
'''


class EdgeExamples(unittest.TestCase):
    def test_finds_a_cycle_without_a_handwritten_counterexample(self):
        public = streams.Samples('solve.py', (('2 1\n1 2\n', 'forest'), ('1 0\n', 'forest')))
        seed = '4 2\n1 2\n2 3\n'
        cases = streams.predict(public, REFERENCE, [seed], 5)
        self.assertEqual(cases.cases[0], (seed, 'forest'))
        self.assertIn(('4 3\n1 2\n2 3\n1 3\n', 'cycle'), cases.cases)
        self.assertEqual(len(cases.cases), 6)
        self.assertTrue(any(data.startswith('4 1\n') for data, _ in cases.cases))
        for data, label in cases.cases:
            head, *rows = data.splitlines()
            n, m = map(int, head.split())
            self.assertEqual(m, len(rows))
            self.assertEqual(len(rows), len(set(rows)))
            for row in rows:
                a, b = map(int, row.split())
                self.assertTrue(1 <= a < b <= n <= 6)
        with tempfile.TemporaryDirectory() as directory:
            workspace = Workspace(Path(directory))
            workspace.write('solve.py', 'n, m = map(int, input().split())\nprint("cycle" if m >= n else "forest")\n')
            result = cases.run(workspace, 5)
            self.assertLess(result['passed'], result['total'])
            self.assertIn('cycle', [m['expected'] for m in result['mismatches']])

    def test_weighted_zero_based_and_counted_cases(self):
        seed = '1\n5 2\n0 2 -3\n2 4 8\n'
        cases = streams._proposals([seed], {seed})
        self.assertIn('1\n5 1\n0 2 -3\n', cases)
        self.assertIn('1\n5 3\n0 2 -3\n2 4 8\n0 4 -3\n', cases)
        self.assertIn('1\n6 2\n0 2 -3\n2 4 8\n', cases)
        self.assertEqual(cases, streams._proposals([seed], {seed}))

    def test_no_new_cases_without_a_working_validator(self):
        public = streams.Samples('solve.py', (('2 1\n1 2\n', 'forest'), ('1 0\n', 'forest')))
        seed = '4 2\n1 2\n2 3\n'
        for code in (REFERENCE.replace('valid_input', 'not_used'), REFERENCE + '\ndef valid_input(data): return False'):
            self.assertEqual(streams.predict(public, code, [seed], 5).cases, ((seed, 'forest'),))

    def test_an_empty_edge_list_can_acquire_one_edge(self):
        self.assertIn('3 1\n1 2\n', streams._proposals(['3 0\n'], set()))
        self.assertIn('3 1\n0 1\n', streams._proposals(['3 0\n'], set()))
