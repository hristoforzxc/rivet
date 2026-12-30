"""Compare storage identity, copies and per-key factories on hand-written data."""

from collections import defaultdict
from copy import deepcopy
from random import Random
from unittest import TestCase
from unittest.mock import patch

from tests.test_trace_collections import trace


class StoragePrograms(TestCase):
    def test_aliases_survive_deepcopy_but_do_not_point_to_the_original(self):
        body = '''import copy
record = {'left': a, 'right': a}
shallow = copy.copy(record)
deep = copy.deepcopy(record)
deep['left'].append(99)
shallow['right'].append(12)
return (record, deep, shallow is record, shallow['left'] is a,
        deep['left'] is a, deep['left'] is deep['right'])'''
        with (patch('subprocess.Popen', side_effect=AssertionError('No child process')),
              patch('builtins.exec', side_effect=AssertionError('No executable prompt'))):
            result = trace(body, [4])
        self.assertEqual(result, repr(({'left': [4,12], 'right': [4,12]}, {'left': [4,99], 'right': [4,99]},
                                      False, True, False, True)))

    def test_copies_of_collections_keep_their_behavior(self):
        body = '''from copy import deepcopy as clone
from collections import Counter, deque, defaultdict
d = defaultdict(list)
d['first'].append(deque(a, 3))
copy = clone(d)
copy['first'][0].append(0)
copy['other'].append(3)
counts = clone(Counter(a))
return list(d['first'][0]), list(copy['first'][0]), copy['other'], counts[999]'''
        self.assertEqual(trace(body, [6, 4, 5]), '([6, 4, 5], [4, 5, 0], [3], 0)')

    def test_copies_only_accept_plain_bounded_data(self):
        for expr in ('deepcopy(iter(a))', 'deepcopy([iter(a)])', 'copy({}.items())', 'deepcopy({1: a}.keys())',
                     'copy(open)', 'copy(len)', 'deepcopy(a, {})', 'copy(a, a)', 'deepcopy([a] * 2048)'):
            with self.subTest(expr=expr):
                self.assertIsNone(trace(expr+'\nreturn 1', list(range(32)), 'from copy import copy, deepcopy\n'))

    def test_zero_argument_factories_run_lazily_and_share_the_enclosing_scope(self):
        body = '''from collections import defaultdict
seen = []
def make():
    seen.append(len(seen))
    return [x, len(seen)]
groups = defaultdict(make)
x = 2
first = groups.get('first')
groups['x'].append(9)
x += 5
return first, groups['y'], groups['x'], seen'''
        self.assertEqual(trace(body, []), '(None, [7, 2], [2, 1, 9], [0, 1])')
        body = '''from collections import defaultdict, Counter
counts = defaultdict(Counter)
for key, item in a:
    counts[key][item] += 1
return [dict(counts[k]) for k in sorted(counts)]'''
        self.assertEqual(trace(body, [(2,3),(1,4),(1,4)]), '[{4: 2}, {3: 1}]')

    def test_anonymous_factories_and_matrix_copies_against_a_separate_implementation(self):
        rng = Random(325412)
        body = '''from collections import defaultdict
from copy import deepcopy
table = defaultdict(lambda: [0] * 3)
for x, y in a:
    table[x][y] += 1
backup = deepcopy(table)
for x in list(table):
    table[x][0] += 1
backup[7][0] = 2
return dict(table), dict(backup)'''
        for _ in range(90):
            data = [(rng.randrange(5), rng.randrange(3)) for _ in range(rng.randrange(26))]
            table = defaultdict(lambda: [0,0,0])
            for x, y in data:
                table[x][y] += 1
            backup = deepcopy(table)
            for row in table.values():
                row[0] += 1
            backup[7][0] = 2
            self.assertEqual(trace(body, data), repr((dict(table), dict(backup))))

    def test_recursive_and_opaque_results_never_enter_storage(self):
        for body in ('d = defaultdict(lambda: d[0])\nreturn d[0]', 'd = defaultdict(lambda: len)\nd[0]\nreturn 1',
                     'd = defaultdict(lambda: d)\nd[0]\nreturn 1', 'd = defaultdict(lambda: [0]*10**8)\nreturn d[1]',
                     'd = defaultdict(lambda x: 2)\nreturn d[2]', 'd = defaultdict(lambda: sum)\nreturn d[1](a)',
                     'd = defaultdict(lambda: 0)\nreturn d.default_factory()'):
            with self.subTest(body=body):
                self.assertIsNone(trace(body, [1, 2], 'from collections import defaultdict\n'))
