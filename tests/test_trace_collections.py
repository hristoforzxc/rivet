"""Differential tests on small queue, counting and grouping algorithms."""

from collections import Counter, defaultdict, deque
from itertools import groupby
import random
from unittest import TestCase

from rivet import python_trace
from tests.test_python_trace import request


def trace(body, data, prelude=''):
    source = prelude + 'def examine(a):\n    ' + body.replace('\n', '\n    ')
    result = python_trace.check(request(source, f'examine({data!r})'))
    return None if result is None else result.value


class CollectionPrograms(TestCase):
    def test_word_histogram(self):
        body = '''counts = Counter(a)
counts.update(['ash', 'lily'])
counts.subtract({'rose': 2})
return (counts['absent'], counts.most_common(2), counts.total(), sorted(counts.elements()), dict(counts))'''
        words = 'lily rose fig fig'.split()
        counts = Counter(words)
        counts.update(['ash', 'lily'])
        counts.subtract({'rose': 2})
        expect = (counts['absent'], counts.most_common(2), counts.total(), sorted(counts.elements()), dict(counts))
        self.assertEqual(trace(body, words, 'from collections import Counter\n'), repr(expect))

    def test_counter_arithmetic_and_live_views(self):
        body = '''import collections as co
counts = co.Counter(a)
keys = counts.keys()
counts['k'] += 1
counts['z'] -= 1
return list(keys), dict(+counts), dict(counts - co.Counter('ax')), isinstance(counts, dict)'''
        self.assertEqual(trace(body, 'xaxa'), "(['x', 'a', 'k', 'z'], {'x': 2, 'a': 2, 'k': 1}, {'x': 1, 'a': 1, 'k': 1}, True)")

    def test_default_values_are_lazy_and_distinct(self):
        body = '''from collections import defaultdict
pos = defaultdict(list)
for i, x in enumerate(a):
    pos[x].append(i)
pos[7].append(-1)
return pos.get(9), sorted(pos.items()), pos[7] is pos[2]'''
        self.assertEqual(trace(body, [2,3,3,2]), '(None, [(2, [0, 3]), (3, [1, 2]), (7, [-1])], False)')
        self.assertEqual(trace('from collections import defaultdict as D\nd = D(int)\nd[3] += 2\nreturn {**d}', []), '{3: 2}')

    def test_bounded_rotation_and_indexing(self):
        body = '''from collections import deque
q = deque(a, maxlen=4)
q.rotate(-1)
q.extendleft([5,6])
old = q.popleft()
q[1] += q[-1]
return q.maxlen, old, list(q), list(reversed(q))'''
        self.assertEqual(trace(body, [1, 2, 3, 4]), '(4, 6, [5, 5, 3], [3, 5, 5])')
        self.assertEqual(trace('from collections import deque\nd = deque(a)\nd += [5,6]\nreturn list(d)', [7]), '[7, 5, 6]')

    def test_lazy_groups_and_callbacks(self):
        self.assertEqual(trace('from itertools import groupby\nreturn [(k,len(list(g))) for k,g in groupby(a)]', 'aabbcccaa'),
                         "[('a', 2), ('b', 2), ('c', 3), ('a', 2)]")
        body = '''from itertools import groupby
pairs = list(groupby(a, key=lambda x: x % 2))
return [(k, list(g)) for k, g in pairs]'''
        self.assertEqual(trace(body, [1,3,2,4,3,6]), '[(1, []), (0, []), (1, []), (0, [])]')
        self.assertEqual(trace('from itertools import starmap\nreturn list(starmap(pow, a))', [(2, 3), (3, 2)]), '[8, 9]')
        self.assertEqual(trace('import itertools as t\nreturn list(t.compress(a, [0,1,0,1]))', 'abcd'), "['b', 'd']")
        self.assertEqual(trace('import itertools as t\nreturn list(t.dropwhile(lambda x:x<4, a))', [2,4,1]), '[4, 1]')
        self.assertEqual(trace('import itertools as t\nreturn list(t.takewhile(lambda x:x<4, a))', [2,4,1]), '[2]')

    def test_consistent_across_generated_lists(self):
        rng = random.Random(71468)
        for _ in range(100):
            seq = [rng.randrange(8) for _ in range(rng.randrange(0,26))]
            indices = defaultdict(list)
            for i, v in enumerate(seq):
                indices[v].append(i)
            queue = deque(seq, 7)
            queue.extendleft(x for x in seq if x%3)
            queue.rotate(3)
            runs = [(v, list(g)) for v,g in groupby(seq, key=lambda x:x%4)]
            for body, answer in [
                ('return Counter(a).most_common()', Counter(seq).most_common()),
                ('q = deque(a, 7)\nq.extendleft(x for x in a if x%3)\nq.rotate(3)\nreturn list(q)', list(queue)),
                ('d = defaultdict(list)\nfor i,v in enumerate(a): d[v].append(i)\nreturn dict(d)', dict(indices)),
                ('return [(v,list(g)) for v,g in groupby(a, key=lambda x:x%4)]', runs),
            ]:
                header = 'from collections import deque, Counter, defaultdict\nfrom itertools import groupby\n'
                self.assertEqual(trace(body, seq, header), repr(answer), body)

    def test_nonliteral_unordered_and_excessive_work_fall_back(self):
        for body in ('return Counter(a)', 'return deque(a)', 'return defaultdict(int)',
                     'return sorted(Counter(set(a)).keys())', 'return deque(a, maxlen=10**15).maxlen',
                     'return len(deque(a)*10**12)', 'return list(Counter(x=2**64).elements())',
                     'd = defaultdict(list)\nd[0].append(d)\nreturn 1',
                     'd = deque()\nd.appendleft(d)\nreturn 1', 'return list(deque(set(a)))',
                     'return list(defaultdict(lambda: 2).values())', 'return list(deque(range(2048))*2)',
                     'd = defaultdict(list)\nreturn d.default_factory', 'return str(Counter(a))'):
            with self.subTest(body=body):
                self.assertIsNone(trace(body, [1,2], 'from collections import deque, Counter, defaultdict\n'))
        for prefix in ['import os\n', 'print(2)\n', 'N=5\n', 'from collections import *\n']:
            self.assertIsNone(trace('return 2', [], prefix))
