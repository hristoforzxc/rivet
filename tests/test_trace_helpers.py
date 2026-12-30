"""Composed Python functions, annotations and bounded memoization."""

from functools import lru_cache
from unittest import TestCase
from unittest.mock import patch

from rivet import python_trace
from tests.test_python_trace import request


def evaluate(body, call):
    result = python_trace.check(request(body, call))
    return result.value if result else None


class HelperPrograms(TestCase):
    def test_calls_across_functions_with_deferred_annotations(self):
        code = '''from __future__ import annotations
from typing import List, Tuple as Pair
import typing as t
def by_count(rows: List[Pair[str, int]]) -> t.Optional[str]:
    return max(rows, key=score)[0] if rows else None
def score(row):
    return (row[1], row[0])'''
        with (patch('subprocess.Popen', side_effect=AssertionError('no subprocess')),
              patch('builtins.exec', side_effect=AssertionError('no executable input'))):
            self.assertEqual(evaluate(code, "by_count([('a',3),('z',3),('m',1)])"), "'z'")
        self.assertEqual(evaluate(code, 'by_count([])'), 'None')

    def test_shared_cache_actually_avoids_repeated_work(self):
        code = '''from functools import cache as remember
@remember
def count(n):
    if n < 2:
        return n
    return count(n - 1) + count(n - 2)

def report(n):
    return count(n), count(n - 1)'''
        self.assertEqual(evaluate(code, 'report(35)'), '(9227465, 5702887)')
        self.assertEqual(evaluate(code.replace('@remember', ''), 'report(12)'), '(144, 89)')

    def test_nested_cache_lifetime_and_identity(self):
        code = '''import functools
def group(n):
    calls = []
    @functools.lru_cache(maxsize=2, typed=True)
    def seen(x):
        calls.append(x)
        return [len(calls)]
    first = seen(n)
    first.append(7)
    return [seen(x) for x in [n, float(n), n, n+1, n, n+2, float(n)]], calls'''
        self.assertEqual(evaluate(code, 'group(2)'),
                         '([[1, 7], [2], [1, 7], [3], [1, 7], [4], [5]], [2, 2.0, 3, 4, 2.0])')
        self.assertEqual(evaluate(code, 'group(5)'),
                         '([[1, 7], [2], [1, 7], [3], [1, 7], [4], [5]], [5, 5.0, 6, 7, 5.0])')

    def test_eviction_and_keyword_order_match_python(self):
        for size in [0, 1, 2, 3, None, 12]:
            for typed in (True, False):
                calls = []

                @lru_cache(maxsize=size, typed=typed)
                def record(x=2, y=1):
                    calls.append((x, y))
                    return len(calls)

                answers = (record(), record(2), record(2.0), record(x=2, y=1), record(y=1, x=2), record(),
                           record(2), record(2), record(2, 1), record(2, 1.0))
                source = f'''from functools import lru_cache
def test():
    calls = []
    @lru_cache({size}, typed={typed})
    def f(x=2, y=1):
        calls.append((x,y))
        return len(calls)
    return f(), f(2), f(2.0), f(x=2,y=1), f(y=1,x=2), f(), f(2), f(2), f(2,1), f(2,1.0)'''
                self.assertEqual(evaluate(source, 'test()'), repr(answers))

    def test_no_arbitrary_decorators_imports_or_global_statements(self):
        for prefix in ('from typing import NeverSupported', 'from typing import *', 'import os',
                       'from __future__ import division', 'x = 1', 'def f(): return 0',
                       'def outer(): return 2\nfrom __future__ import annotations'):
            with self.subTest(prefix=prefix):
                self.assertIsNone(evaluate(prefix+'\ndef f(x): return x', 'f(1)'))
        for decorator in ('@cache()', '@lru_cache(10**10)', '@lru_cache(999999)', '@cache\n@cache',
                          '@int', '@missing', '@lru_cache(maxsize=5, other=True)', '@lru_cache(2, typed=1)',
                          '@(lambda fn: fn)', '@factory().cache', '@lru_cache(*[1])'):
            with self.subTest(decorator=decorator):
                code = 'from functools import cache, lru_cache\n' + decorator + '\ndef f(n): return n'
                self.assertIsNone(evaluate(code, 'f(1)'))
        self.assertIsNone(evaluate('from functools import cache\n@cache\ndef f(x): return len(x)', 'f([1])'))
        self.assertIsNone(evaluate('def f(x): return x\ndef g(n): return n', 'len([1, 2])'))
        self.assertIsNone(evaluate('from typing import List\ndef f(x): return List(x)', 'f([1])'))
        self.assertIsNone(evaluate('from typing import List\ndef f(x): return bool(List)', 'f(2)'))
