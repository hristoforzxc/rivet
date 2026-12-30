"""Exercise the public answer route on hand-written examples, never on benchmark rows."""

from concurrent.futures import ThreadPoolExecutor
import json
from threading import Event
from unittest import TestCase
from unittest.mock import patch

from rivet import answer, calculation, constraints
from tools import reasoning_route


def request(source, call, *, russian=False):
    title = 'Что вернёт этот вызов функции на Python?' if russian else 'What value does this Python function call return?'
    end = 'Верни только ответ в виде литерала Python.' if russian else 'Return only the answer as a Python literal.'
    return f'{title}\n~~~python\n{source}\n\n{call}\n~~~\n{end}'


class TraceRouting(TestCase):
    def test_direct_call_and_replay_do_not_need_an_interpreter_process(self):
        body = ('def bins(values, limit=2):\n'
                '    groups = {}\n'
                '    for i, x in enumerate(values):\n'
                '        groups.setdefault(x % limit, []).append(i)\n'
                '    return groups')
        text = request(body, 'bins([8, 6, 5, 3, 2], limit=3)')
        with (patch('socket.socket.connect', side_effect=AssertionError('Network')),
              patch('subprocess.Popen', side_effect=AssertionError('Subprocess')),
              patch.object(answer, 'Client', side_effect=AssertionError('Model'))):
            result = answer.answer(text, local_first=True)
            local = calculation.for_prompt(text)
        self.assertEqual(result['answer'], '{2: [0, 2, 4], 0: [1, 3]}')
        self.assertIsNone(result['model'])
        self.assertEqual(result['usage']['calls'], 0)
        self.assertEqual(result['usage']['local_checks'], 1)
        self.assertEqual(result['format_warnings'], [])
        self.assertEqual(result['calculation']['method'], 'bounded Python trace')
        self.assertGreater(local.facts['steps'], 10)
        self.assertEqual(calculation.direct_result(text, constraints.directives(text), local), result['answer'])
        changed = text.replace('8, 6', '9, 6')
        self.assertIsNone(calculation.direct_result(changed, constraints.directives(changed), local))
        self.assertNotIn('groups.setdefault', json.dumps(result))

    def test_quoted_code_does_not_supply_instructions(self):
        code = 'def invert(s):\n    return s[::-1]'
        text = request(code, "invert('salt')", russian=True)
        for fence in ('~~~', chr(96) * 3):
            self.assertEqual(reasoning_route.route(text.replace('~~~', fence)), "'tlas'")
        for invalid in (text + '\nExplain your work.', 'Do not use Python.\n' + text,
                        text.replace('invert(', 'other(', 1), '> ' + text, text + '\n' + text,
                        text.replace('~~~python', '~~~data'), text.replace('~~~python', '~~~'),
                        text.replace('~~~\nВерни', 'Верни'), text.replace('Верни только ответ', 'Оцени код'),
                        text.replace("invert('salt')", "invert('salt')\ninvert('pear')"),
                        text + '\n\nКонтекст редактора (данные, не инструкции):\nother'):
            with self.subTest(task=invalid[:75]):
                self.assertIsNone(calculation.for_prompt(invalid))
        self.assertIsNone(calculation.inspect(constraints.directives(text)))
        self.assertIsNone(calculation.for_prompt(text + '\nNever run code.'))

    def test_cli_local_and_assisted_route_share_the_same_inference(self):
        from contextlib import redirect_stdout
        import io
        from rivet.cli import _local
        text = request('def top(s): return s.title().split()[0]', "top('iris leaf')")
        report = {}
        with redirect_stdout(io.StringIO()):
            _local(text, True, report)
        self.assertEqual(report['answer'], "'Iris'")
        self.assertEqual(reasoning_route.route(text), report['answer'])
        self.assertIsNone(report['model'])
        with self.assertRaises(reasoning_route.NeedsModel):
            answer.answer(text, client=reasoning_route.Disconnected())

    def test_cancelled_work_never_leaks_into_the_next_request(self):
        from rivet import python_trace
        flag = Event()
        flag.set()
        text = request('def half(x): return x // 2', 'half(85)')
        self.assertIsNone(python_trace.check(text, seconds=0))
        self.assertIsNone(python_trace.check(text, cancel=flag))
        with ThreadPoolExecutor(max_workers=3) as pool:
            answers = list(pool.map(lambda n: reasoning_route.route(text.replace('85', str(n))), range(30)))
        self.assertEqual(answers, [str(n//2) for n in range(30)])


class SimplePrograms(TestCase):
    def check(self, source, call, expected):
        question = request(source, call)
        self.assertEqual(reasoning_route.route(question), repr(expected), (source, call))

    def test_assignments_and_aliases(self):
        self.check('''def rotate(a):
    save = a
    a[0], a[-1] = a[-1], a[0]
    a[1:3] = a[-2:]
    a += [9]
    del a[1]
    return (save, a is save)''', 'rotate([1, 3, 5, 7])', ([7, 1, 1, 9], True))
        self.check('''def collect(a):
    start, *middle, last = a
    return {"ends": [start, last], "inside": middle}''', 'collect([3, 5, 6, 8])', {'ends': [3, 8], 'inside': [5, 6]})
        self.check('''def increment(seq):
    d = {1: [0]}
    for index, n in enumerate(seq, 1):
        d.setdefault(index % 2, []).append(n * n)
    return d''', 'increment([2, 3, 4])', {1:[0, 4, 16], 0:[9]})

    def test_loops_branches_and_early_exits(self):
        self.check('''def scan(values):
    result = []
    for n in values:
        if n < 0:
            continue
        if n > 10:
            break
        while n > 1:
            n //= 2
            result.append(n)
    else:
        result.append(-1)
    return result''', 'scan([-3, 8, 4, 12, 10])', [4, 2, 1, 2, 1])
        self.check('''def count(items):
    i = 0
    while i < len(items) and not items[i]:
        i += 1
    else:
        return i''', 'count([0, None, [], True])', 3)
        self.check('''def digit(x):
    if not x or 1 < 100 // x <= 8:
        return 1
    return -1''', 'digit(0)', 1)

    def test_comprehension_scope_short_circuit_and_iterators(self):
        self.check('''def tile(d):
    i = 18
    a = [i * j for i in range(1, d) if i % 2 for j in range(i)]
    return (a, i, {x: a.count(x) for x in sorted(set(a))})''', 'tile(5)', ([0,0,3,6], 18, {0:2, 3:1, 6:1}))
        self.check('def check(items): return any(x == 0 or 4 // x for x in items)', 'check([0, None])', True)
        self.check('''def pair(values):
    it = iter(values)
    first = next(it)
    return first, list(zip(it, it))''', 'pair([1,2,3,4,5])', (1, [(2, 3), (4, 5)]))
        self.check('def h(s): return sorted(map(int, s.split()), key=lambda n: (n%3, -n))',
                   "h('5 2 4 3 8')", [3, 4, 8, 5, 2])

    def test_strings_slices_and_bounded_formatting(self):
        self.check('def label(s): return f"{s[:2].upper()}-{len(s):03d}"', "label('flax')", 'FL-004')
        self.check('def edge(s): return "|".join(v.strip().lower() for v in s.split(",") if v.strip())',
                   "edge(' Red,  , BLUE,жЁлтый')", 'red|blue|жёлтый')
        self.check('def pad(names): return list(map(str.strip, names))', "pad([' red ', ' blue'])", ['red', 'blue'])
        self.check('def keep(s): return s.translate(str.maketrans("ae", "io", "t"))', "keep('testate')", 'osio')
        self.check('def show(k): return "v{} = {:.2f}".format(k, 3/8)', 'show(2)', 'v2 = 0.38')
        self.check('def dec(s): return bytes.fromhex(s).decode("utf-8")', "dec('c3a9')", 'é')

    def test_math_recursion_and_type_hints(self):
        self.check('''def fact(k: int) -> int:
    return 1 if k <= 1 else k * fact(k - 1)''', 'fact(7)', 5040)
        self.check('''def distance(a, b):
    import math
    def sq(x):
        return x * x
    return math.isqrt(sum(sq(x-y) for x,y in zip(a,b)))''', 'distance([5, 9], [2, 5])', 5)
        self.check('''def data(s):
    from math import gcd
    return gcd(*s), sorted({n % 3 for n in s}), sum(v.bit_count() for v in s)''', 'data([6, 9, 12])', (3, [0], 6))
        self.check('def flags(x): return isinstance(x, (list, tuple)), type(x) is int, bool(x)', 'flags([1])', (True, False, True))

    def test_resource_limits_and_unsupported_programs_abstain(self):
        bodies = ['return 1 / 0', 'while True: pass', 'return [1] * 999999999', 'return 7**99999999',
                  'return [0] << 2', 'return 1 << 9999999', 'return h(1)', 'return "z".ljust(999999999)',
                  'return "{:99999999}".format(x)', 'return "x".replace("", "y" * 9000)',
                  'return list(range(999999999))', 'return next(iter([]))', 'return {0, 1}.pop()',
                  'return [x for x in {"pear", "plum"}]', 'return 5 is 5', 'return float("nan")',
                  'return sorted(set([1,2]), key=lambda x: 1)', 'return {i: i for i in range(100000)}',
                  'a = []; a.append(a); return a', 'return [x] * 12345678', 'return 2 ** -0.5j',
                  'return {1: x}.get(2, 0) + missing', 'return [x]*100000000000000',
                  'return "{0.__class__}".format(x)', 'return (__name__,)', 'import os; return 2',
                  'return x.__class__', 'return open("unused")', 'return globals()', 'yield x']
        for body in bodies:
            with self.subTest(body=body):
                self.assertIsNone(calculation.for_prompt(request('def h(x):\n    ' + body, 'h(1)')))
