"""Narrow exception semantics, with no way to turn evaluator limits into a value."""

import random
from unittest import TestCase
from unittest.mock import patch

from tests.test_trace_collections import trace


class Handlers(TestCase):
    def test_conversion_and_loop_control(self):
        body = '''out = []
for x in a:
    try:
        n = int(x)
    except ValueError:
        continue
    else:
        out.append(n)
return out'''
        self.assertEqual(trace(body, ['2', '+8', '3.4', 'fish', ' -2 ']), '[2, 8, -2]')

    def test_nested_blocks_match_nearest_handler(self):
        body = '''def ratio(x):
    try:
        return 20 // int(x)
    except ZeroDivisionError:
        return 0
try:
    return [ratio(x) for x in a]
except (IndexError, ValueError):
    return -1'''
        self.assertEqual(trace(body, ['5', '0']), '[4, 0]')
        self.assertEqual(trace(body, ['5', 'zero']), '-1')

    def test_data_lookup_and_iteration(self):
        body = '''out = []
it = iter(a)
while True:
    try:
        key = next(it)
    except StopIteration:
        break
    try:
        out.append({'hi': 1, 'bye': 0}[key])
    except KeyError:
        out.append(None)
return out'''
        self.assertEqual(trace(body, ['hi','a','bye']), '[1, None, 0]')
        self.assertEqual(trace('try: return a[3]\nexcept LookupError: return 8', [1]), '8')
        self.assertEqual(trace('try: return a.pop()\nexcept IndexError: return 7', []), '7')
        self.assertEqual(trace('try: return a.pop(0)\nexcept KeyError: return 9', {}), '9')

    def test_data_dependent_failure_paths_against_a_separate_implementation(self):
        rng = random.Random(50443)
        body = '''try:
    n = int(a[0])
    return 65 // n
except IndexError:
    return 'missing'
except ValueError:
    return 'invalid'
except ArithmeticError:
    return 'undefined' '''
        for _ in range(120):
            data = rng.choice([[], ['0'], ['x'], [str(rng.randint(-45, 45))]])
            expected = ('missing' if not data else 'invalid' if data[0] == 'x' else
                        'undefined' if not int(data[0]) else 65 // int(data[0]))
            self.assertEqual(trace(body, data), repr(expected))

    def test_never_catch_evaluator_rejections_as_data_errors(self):
        for expr, kind in [('a[999]', 'ValueError'), ('a.sort.__class__', 'ValueError'),
                           ('missing', 'KeyError'), ('dict.unknown', 'KeyError'), ('type(iter(a))', 'KeyError'),
                           ('(lambda *, n: n)()', 'KeyError'), ('2**9999999', 'ValueError'),
                           ('list(range(10**8))', 'ValueError'), ('str({2, 1})', 'ValueError'),
                           ('sum(a)', 'Exception'), ('a', 'BaseException'), ('a', 'ValueError as x')]:
            with self.subTest(expr=expr, kind=kind):
                self.assertIsNone(trace(f'try: return {expr}\nexcept {kind}: return 5', [1, 2]))
        for body in ('try: return a\nexcept: return 0', 'try: return a\nfinally: return 4',
                     'ValueError = int\ntry: return int("x")\nexcept ValueError: return 1',
                     'try: return int("x")\nexcept ValueError: return 1\nValueError = int',
                     'try: return 3\nexcept ValueError: return 2\nelse: return 7 / 0\nfinally: return 6',
                     'try: return 4\nexcept* ValueError: pass'):
            with self.subTest(body=body):
                self.assertIsNone(trace(body, []))
        with patch('rivet.trace_values.checkpoint', side_effect=TimeoutError):
            self.assertIsNone(trace('try: return a\nexcept ValueError: return 0', [1]))

    def test_failures_in_else_and_handler_escape(self):
        self.assertIsNone(trace('try: n=1\nexcept ValueError: return 0\nelse: return int("x")', []))
        self.assertIsNone(trace('try: return int("x")\nexcept ValueError: return int("y")', []))
