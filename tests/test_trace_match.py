"""Compare the data-only matcher with independent Python code on ordinary inputs."""

import random
from unittest import TestCase
from unittest.mock import patch

from tests.test_trace_collections import trace
from tests.test_python_trace import request
from tools import reasoning_route


class StructuralMatch(TestCase):
    def test_nested_records_through_the_public_answer_route(self):
        code = '''def order(row):
    match row:
        case {'kind': 'ship' | 'pick', 'bins': [head, *middle, tail], **other} if head < tail:
            return other, middle
        case _:
            return None'''
        text = request(code, "order({'id': 4, 'bins': (2, 3, 7, 8), 'kind': 'pick'})", russian=True)
        with patch('subprocess.Popen', side_effect=AssertionError('must not start Python')):
            self.assertEqual(reasoning_route.route(text), "({'id': 4}, [3, 7])")

    def test_one_subject_evaluation_and_guard_order(self):
        body = '''calls = []
def take():
    calls.append('read')
    return a
match take():
    case [0, x] if calls.append('wrong'):
        return -1
    case [y, 4] if calls.append(y):
        return -2
    case [2, _] if y == 2:
        calls.append('chosen')
    case _ if calls.append('late'):
        return -3
return calls, y'''
        self.assertEqual(trace(body, [2, 4]), "(['read', 2, 'chosen'], 2)")

    def test_captures_preserve_aliases_and_rest_is_a_copy(self):
        body = '''match a:
    case {'items': [item, *extra] as items, **rest} as row:
        item.append(3)
        extra.clear()
        rest.pop('id')
        return items, row is a, a['id'], rest'''
        self.assertEqual(trace(body, {'id': 6, 'items': [[1], 9]}), '([[1, 3], 9], True, 6, {})')

    def test_sequences_exclude_text_and_iterators_and_accept_deques_and_ranges(self):
        body = '''out = []
for value in ('ab', b'ab', iter(a), range(2), deque(a), tuple(a), a):
    match value:
        case [x, *_, y]: out.append(x + y)
        case _: out.append(None)
return out'''
        self.assertEqual(trace(body, [4, 2], 'from collections import deque\n'), '[None, None, None, 1, 6, 6, 6]')

    def test_missing_mapping_fields_do_not_invoke_factories(self):
        body = '''d = defaultdict(list, a)
match d:
    case {'missing': x}: return -1
    case {1: n, **rest}: return n, rest, 'missing' in d
    case _: return None'''
        self.assertEqual(trace(body, {1: 9, 4: 7}, 'from collections import defaultdict\n'), '(9, {4: 7}, False)')

    def test_alternatives_bind_by_name_and_handle_negative_literals(self):
        body = '''match a:
    case [x, -1, y] | [y, -2, x]: return x, y
    case _: return 0'''
        self.assertEqual(trace(body, [3, -1, 9]), '(3, 9)')
        self.assertEqual(trace(body, [3, -2, 9]), '(9, 3)')
        self.assertEqual(trace(body, [3, 0, 9]), '0')

    def test_nonlocal_capture_and_generator_suspension(self):
        body = '''n = 0
def observe():
    nonlocal n
    for item in a:
        match item:
            case [n] if n > 0:
                yield n
            case _:
                continue
values = list(observe())
return values, n'''
        self.assertEqual(trace(body, [[4], 0, [3], [-5]]), '([4, 3], -5)')

    def test_scalar_patterns_against_native_dispatch(self):
        body = '''match a:
    case True: return 'flag'
    case 0: return 'zero'
    case None: return 'empty'
    case int(n) if n < 0: return 'minus', -n
    case str(s) | bytes(s): return 'length', len(s)
    case list([first, *_]): return first
    case _: return 'other' '''
        def expected(value):
            match value:
                case True: return 'flag'
                case 0: return 'zero'
                case None: return 'empty'
                case int(n) if n < 0: return 'minus', -n
                case str(s) | bytes(s): return 'length', len(s)
                case list([first, *_]): return first
                case _: return 'other'
        for value in (None, False, True, 0, 1.0, 1, -8, 'a', b'xyz', [], [2, 3], (3,), {}):
            with self.subTest(value=value):
                self.assertEqual(trace(body, value), repr(expected(value)))

    def test_seeded_sequence_partitions(self):
        rng = random.Random(8220)
        body = '''match a:
    case []: return None
    case [x]: return x
    case [x, *middle, y] if x > y: return middle[::-1]
    case [first, *tail]: return (first, sum(tail))'''
        for _ in range(120):
            values = [rng.randrange(-5, 6) for i in range(rng.randrange(9))]
            result = (None if not values else values[0] if len(values) == 1 else
                      values[1:-1][::-1] if values[0] > values[-1] else (values[0], sum(values[1:])))
            self.assertEqual(trace(body, values), repr(result))

    def test_invalid_patterns_and_untrusted_class_dispatch_abstain(self):
        for pat in ('[x, x]', '[x, *m, *n]', '[x] | [y]', 'x | 1', '{1: x, True: y}',
                    '{"k": x, **x}', 'object()', 'SomeType(x)', 'int(real=x)', 'int(x, y)', 'math.pi'):
            with self.subTest(pattern=pat):
                self.assertIsNone(trace(f'match a:\n    case {pat}: return 3\n    case _: return 4', [1, 2]))
        for body in ('match a:\n    case _: return 0\n    case 1: return 1',
                     'int = str\nmatch a:\n    case int(): return 2\n    case _: return 0',
                     'match a:\n    case [len]: pass\nreturn len(a)'):
            self.assertIsNone(trace(body, []))
