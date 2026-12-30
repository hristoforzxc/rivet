"""Check suspended Python functions using examples independent of evaluation inputs."""

from itertools import islice
from random import Random
from unittest import TestCase
from unittest.mock import patch

from rivet import python_trace
from tests.test_python_trace import request
from tests.test_trace_collections import trace


class GeneratorPrograms(TestCase):
    def test_late_read_early_return_and_interleaving(self):
        body = '''seen = []
def parts(source):
    for x in source:
        if x < 0:
            continue
        if not x:
            return 101
        seen.append(x)
        yield x * k
    else:
        yield None
left, right = parts(a), parts([7,8])
k = 5
first = next(left)
k = 6
second = next(right)
return first, second, list(left), list(right), list(left), seen'''
        with (patch('subprocess.Popen', side_effect=AssertionError('No child process')),
              patch('builtins.exec', side_effect=AssertionError('Do not run input'))):
            self.assertEqual(trace(body, [3,-2,1,0,2]), '(15, 42, [6], [48, None], [], [3, 7, 1, 8])')

    def test_streaming_short_circuits_and_loop_else(self):
        cases = [('def f():\n    yield a\n    yield 1 / 0\nreturn any(f())', 'True'),
                 ('def f():\n    yield\n    yield from a\nreturn list(f())', '[None, 1, 3, 2]'),
                 ('def f():\n    for i in a:\n        yield i\n        if i == 3: break\n    else: yield 0\nreturn list(f())', '[1, 3]'),
                 ('def f():\n    if False: yield 5\n    return 9\nreturn next(f(), 12)', '12'),
                 ('def f(x):\n    while x:\n        yield x\n        x -= 1\n    else: yield 0\nreturn list(f(3))', '[3, 2, 1, 0]'),
                 ('def f():\n    yield from zip(a, a[1:])\nreturn list(f())', '[(1, 3), (3, 2)]')]
        for body, expected in cases:
            with self.subTest(body=body):
                self.assertEqual(trace(body, [1, 3, 2]), expected)

    def test_stop_iteration_and_errors_in_suspended_blocks(self):
        body = '''def read(source):
    it = iter(source)
    while True:
        try:
            value = int(next(it))
        except StopIteration:
            yield -1
            return
        except ValueError:
            yield 0
        else:
            yield value
return list(read(a))'''
        self.assertEqual(trace(body, ['4', '-', '7']), '[4, 0, 7, -1]')
        body = '''def read():
    yield a[0]
    yield a[1]
it = read()
try:
    return list(it)
except IndexError:
    return next(it, 'closed')'''
        self.assertEqual(trace(body, [4]), "'closed'")

    def test_recursive_delegation_and_sliced_unbounded_iterators(self):
        code = '''from itertools import islice
def flat(data):
    if isinstance(data, list):
        for x in data:
            yield from flat(x)
    else:
        yield data
def cycles(seq):
    while True:
        yield from flat(seq)
def start(data, n):
    return list(islice(cycles(data), n))'''
        rng = Random(7162)
        for _ in range(100):
            leaves = [rng.randrange(-9, 9) for _ in range(rng.randint(4,10))]
            data = [[leaves[:2], leaves[2], []], [[], [leaves[3:]]]]
            n = rng.randrange(25)
            expected = list(islice((x for _ in range(7) for x in leaves), n))
            actual = python_trace.check(request(code, f'start({data!r}, {n})'))
            self.assertIsNotNone(actual)
            self.assertEqual(actual.value, repr(expected))

    def test_suspension_does_not_exhaust_call_stack(self):
        self.assertEqual(trace('def it(x): yield x\nseq = [it(i) for i in range(100)]\nreturn sum(map(next, seq))', []), '4950')
        body = '''def it(x):
    yield x
    yield x + 1
streams = [it(i) for i in range(80)]
return sum(map(next, streams)), sum(map(next, streams))'''
        self.assertEqual(trace(body, []), '(3160, 3240)')

    def test_limits_and_unsupported_generator_protocol(self):
        for body in ('def f():\n    while True: yield 7\nreturn list(f())',
                     'def f():\n    while True: yield from []\nreturn next(f())',
                     'def f(): yield from f()\nreturn next(f())',
                     'def f(): yield from set(a)\nreturn list(f())',
                     'def f(): x = yield 3\nreturn next(f())',
                     'def f(): yield 9\nreturn f().send(None)',
                     'def f(): yield len\nreturn next(f())(a)',
                     'def f(): yield next(iter([]))\nreturn list(f())',
                     'def f(): yield a\nreturn f()',
                     'def f(): yield 1\nreturn f().gi_frame',
                     'def f(): yield from range(10**8)\nreturn next(f())'):
            with self.subTest(body=body):
                self.assertIsNone(trace(body, [1,2,3]))
        with patch('rivet.trace_values.checkpoint', side_effect=TimeoutError):
            self.assertIsNone(trace('def f(): yield 5\nreturn list(f())', 0))
