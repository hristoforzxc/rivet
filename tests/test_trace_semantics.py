"""Independent Python examples and small differential checks on data created in this file."""

import random
from unittest import TestCase
from unittest.mock import patch

from rivet import calculation, python_trace
from rivet.trace_values import Limits, Unsupported
from tests.test_python_trace import request


class TraceSemantics(TestCase):
    def evaluate(self, body, params='a', args='[2, 3, 5]'):
        text = request(f'def example({params}):\n    ' + body.replace('\n', '\n    '), f'example({args})')
        item = python_trace.check(text)
        return None if item is None else item.value

    def test_container_identity_and_live_dictionary_views(self):
        for body, expected in [
            ('d = dict.fromkeys(a, [])\nd[2].append(8)\nreturn d[5]', [8]),
            ('d = dict.fromkeys(a, 1)\nv = d.values()\nd[5] = 9\nreturn len(v), sum(v), list(v)', (3, 11, [1,1,9])),
            ('d = {x:x+1 for x in a}\nk = d.keys()\nd[1] = 0\nreturn list(k), list(reversed(k))',
             ([2,3,5,1], [1,5,3,2])),
            ('d = {}\nv = d.items()\nd[4] = 6\nreturn bool(v), list(v), list(v)', (True,[(4,6)],[(4,6)])),
            ('it = iter(a)\nnext(it)\nreturn next(iter(it)), list(it), list(it)', (3, [5], [])),
            ('t = tuple(a)\na[::-1] = t\nreturn a', [5, 3, 2]),
            ('a.extend(x+1 for x in a[:2])\nreturn a', [2, 3, 5, 3, 4]),
            ('a += map(str, a[:])\nreturn a', [2, 3, 5, '2', '3', '5']),
            ('p = a\na *= 2\nreturn p is a, a', (True,[2,3,5,2,3,5])),
            ('a.sort(key=lambda x: x % 2, reverse=True)\nreturn a', [3, 5, 2]),
            ('def record(v, seen=[]):\n    seen.append(v)\n    return seen.copy()\nreturn [record(i) for i in a]',
             [[2],[2,3],[2,3,5]]),
            ('return (None, False, (), (None,), {2}, set(), {})', (None, False, (), (None,), {2}, set(), {})),
            ('a = [1, 2, 3]\nreturn [sum(x+y for y in range(x)) for x in a]', [1, 5, 12]),
            ('return [tuple(x) for x in zip(a, reversed(a))]', [(2, 5), (3, 3), (5, 2)]),
            ('it = iter(a)\nreturn 3 in it, next(it, 99), next(it, 88)', (True,5,88)),
            ('s = ""\nfor i in a:\n    s += "%02d" % i\nreturn s', '020305'),
            ('return "[%s] %s %d %%" % ("ok", "/", 2)', '[ok] / 2 %'),
        ]:
            with self.subTest(body=body):
                self.assertEqual(self.evaluate(body), repr(expected))

    def test_parameters_closures_and_starred_expansion(self):
        self.assertEqual(self.evaluate('return x, y, more, factor, opts', 'x, /, y=4, *more, factor=2, **opts',
                                      '1, 2, *[3, 4], factor=5, **{"x": 7}'), "(1, 2, (3, 4), 5, {'x': 7})")
        self.assertEqual(self.evaluate('def add(x): return x + n\nn = 1\nn += 2\nreturn list(map(add, a))'), '[5, 6, 8]')
        self.assertEqual(self.evaluate('i = 2\nreturn [x+i for x in a if x>2], i'), '([5, 7], 2)')
        self.assertEqual(self.evaluate('b, *c, d = [1, 2]\nreturn [*c, d, b]'), '[2, 1]')
        self.assertEqual(self.evaluate('return sorted({*a, 2})'), '[2, 3, 5]')
        self.assertEqual(self.evaluate('return sorted([*a, 2], key=lambda i: -i)'), '[5, 3, 2, 2]')
        self.assertEqual(self.evaluate('return sum([k for k in a if k % 2])'), '8')

    def test_explicit_abstentions(self):
        rejected = [
            'return [1 for _ in range(2**70)]', 'return (lambda *args: args)(*range(2048))',
            'def fail():\n    return a\n    a = 4\nreturn fail()',
            'return [*set(a)]', 'return next(iter(set(a)))', 'return list({2, 8}.union({4}))',
            'return " ".join({"red", "blue"})', 'return str({2,3})', 'return f"{set(a)}"',
            'a += set(a)\nreturn a', 'return "%800000000s" % ""', 'return "%*d" % (999999999, 5)',
            'return int.from_bytes(bytes(10**9))', 'return b"".decode("unknown-codec")',
            'return "".format.__name__', 'return chr(0xD800).encode()', 'return "a".expandtabs(2**30)',
            'def read(): return x\nx=2\ndel x\nreturn read()', 'a.extend(x for x in a)\nreturn 1',
            'a.append([a])\nreturn 2', 'a = [[0]] * 2000\na[0] *= 2000\nreturn a',
            'a = [a]\na *= 2048\na = [a] * 2048\nreturn a',
            'return sum(2 ** x for x in range(5000))', 'return "{0[0]}".format(a)',
            'return list(map(str, [{2, 3}]))', 'return a.sort.__class__', 'return abs.__module__',
            'return a[1000]', 'return math.sqrt(4)', 'from pathlib import Path\nreturn 0',
            'if False:\n    import os\nreturn 0', 'def x():\n    z = yield 1\nreturn list(x())',
            'try:\n    while True: pass\nexcept:\n    return 1', 'return locals()', 'return repr(str.lower)',
        ]
        for body in rejected:
            with self.subTest(body=body):
                self.assertIsNone(self.evaluate(body))

    def test_local_contract_ignores_extra_prose_and_accepts_windows_line_endings(self):
        text = request('def title(a):\n    return a.strip()', "title(' ok ')").replace('\n', '\r\n')
        item = calculation.for_prompt(text)
        self.assertEqual(item.value, "'ok'")
        for msg in [text + '\nOne sentence.', text.replace('~~~python', '~~~sql'),
                    text.replace('~~~\r', '~~~\r\n~~~python\r\n~~~\r'), 'Example\n' + text]:
            self.assertIsNone(calculation.for_prompt(msg))
        with patch('rivet.calculation.checkpoint', side_effect=TimeoutError):
            self.assertIsNone(calculation.for_prompt(text))

    def test_fixed_seed_differential(self):
        rng = random.Random(214651)
        checks = [
            ('return a[::-2] + a[1:5:2]', lambda a: a[::-2] + a[1:5:2]),
            ('return sorted(set(a))', lambda a: sorted(set(a))),
            ('return {k:[i for i,x in enumerate(a) if x==k] for k in a}',
             lambda a: {k:[i for i,x in enumerate(a) if x==k] for k in a}),
            ('return [x*y for x,y in zip(a, a[1:]) if x > y]', lambda a: [x*y for x,y in zip(a,a[1:]) if x > y]),
            ('return sum((i+1)*x**2 for i,x in enumerate(a))', lambda a: sum((i+1)*x**2 for i,x in enumerate(a))),
            ('return sum(1 for x in a if x%2 and x<7)', lambda a: sum(1 for x in a if x%2 and x<7)),
            ('return tuple(map(abs, filter(lambda v: v < 1, a)))', lambda a: tuple(map(abs, filter(lambda v:v<1,a)))),
            ('return list(dict.fromkeys(reversed(a)))', lambda a: list(dict.fromkeys(reversed(a)))),
        ]
        for _ in range(75):
            data = [rng.randrange(-5, 11) for _ in range(rng.randrange(16))]
            for body, reference in checks:
                prediction = self.evaluate(body, args=repr(data))
                self.assertEqual(prediction, repr(reference(data)), (data, body))

    def test_budget_applies_to_shared_storage_and_is_per_question(self):
        limits = Limits()
        linked = [None] * 200
        with self.assertRaises(Unsupported):
            limits.value([linked] * 200)
        with self.assertRaises(Unsupported):
            limits.value(range(10**10))
        self.assertEqual(self.evaluate('return len(a)'), '3')

    def test_algorithm_helpers(self):
        for body, expected in [
            ('from itertools import accumulate\nreturn list(accumulate(a, initial=1))', [1, 3, 6, 11]),
            ('import itertools as it\nreturn list(it.accumulate(a, lambda x,y:x*y))', [2, 6, 30]),
            ('from itertools import combinations as pairs\nreturn [sum(p) for p in pairs(a, 2)]', [5, 7, 8]),
            ('import itertools\nreturn list(itertools.islice(itertools.permutations(a), 1, 4, 2))',
             [(2, 5, 3), (3, 5, 2)]),
            ('from itertools import product\nreturn list(product(a[:2], repeat=2))', [(2,2),(2,3),(3,2),(3,3)]),
            ('from itertools import chain, repeat\nreturn list(chain(repeat(0, 2), a))', [0,0,2,3,5]),
            ('from itertools import chain\nreturn list(chain.from_iterable([a, [6]]))', [2,3,5,6]),
            ('from itertools import zip_longest\nreturn list(zip_longest(a, [1], fillvalue=-1))',
             [(2,1), (3,-1), (5,-1)]),
            ('from functools import reduce\nfrom operator import mul\nreturn reduce(mul, a, 2)', 60),
            ('import bisect\nbisect.insort(a, 4)\nreturn a, bisect.bisect_right(a, 4)', ([2,3,4,5],3)),
            ('import heapq as h\nh.heapify(a)\nh.heappush(a, 1)\nreturn [h.heappop(a) for _ in range(4)]', [1,2,3,5]),
            ('from heapq import nsmallest\nreturn nsmallest(2, a, key=lambda x:-x)', [5,3]),
        ]:
            with self.subTest(body=body):
                self.assertEqual(self.evaluate(body), repr(expected))

    def test_algorithm_limits(self):
        for body in ['import itertools as it\nreturn list(it.repeat(a, 10**8))',
                     'from itertools import product\nreturn next(product(a, repeat=10**10))',
                     'from itertools import combinations\nreturn list(combinations(a, 999999999))',
                     'from itertools import islice\nreturn list(islice(a, 2**64))',
                     'from itertools import chain\nreturn list(chain.from_iterable([set(a)]))',
                     'from itertools import accumulate\nimport operator\nreturn list(accumulate(["x",10**9],operator.mul))',
                     'import operator\nreturn operator.attrgetter("name")(a)',
                     'from itertools import product\nreturn list(product(set(a), a))',
                     'from heapq import heappush\nheappush(a, a)\nreturn 0']:
            with self.subTest(body=body):
                self.assertIsNone(self.evaluate(body))
