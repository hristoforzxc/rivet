"""Line-specific scale questions stay distinct from execution and verdicts."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rivet import agent, scaling
from rivet.workspace import Workspace
from test_agent import Script, edit, outputs


SOURCE = '''def locate(text, needle):
    positions = []
    i = text.find(needle)
    while i >= 0:
        positions.append(i)
        i = text.find(needle, i + 1)
    return positions
'''
TASK = ('Create scan.py. Implement this function.\ndef locate(text, needle):\n'
        'Return every starting position of a nonempty pattern in order. Overlaps count.\n'
        'Constraints:\n1 <= len(needle) <= len(text) <= 100000.')


class ScalingQuestions(unittest.TestCase):
    def test_bounds_and_explicit_complexity_only(self):
        for text in ['up to 50,000 items', r'$n \leq 10^{5}$', 'n ≤ 2 × 10^5', 'n <= 10**6', 'n <= 10000.',
                     'n <= 12_300', 'n ≤ 2e5', 'не более 20000 записей', 'Time complexity: linear', 'O(n log n)',
                     'Нужна сложность по времени O(n).', 'c <= 1,000,000', 'до 100000 элементов']:
            with self.subTest(text=text):
                self.assertTrue(scaling.relevant(text))
        for text in ['count 100000 items', 'n <= 9999', 'Costs: 10', 'file 100000.py', 'n <= 10^3', 'n <= 10000.5',
                     'n <= 9_000', 'x <= 10000abc', 'List\n\nКонтекст редактора (данные, не инструкции):\nn <= 20000']:
            with self.subTest(text=text):
                self.assertFalse(scaling.relevant(text))

    def test_scan_in_loop_is_distinguished_from_initial_search(self):
        hit, = scaling.questions(SOURCE)
        self.assertEqual(hit['line'], 6)
        self.assertIn('overlapping', hit['question'])
        self.assertFalse(scaling.questions(SOURCE.replace('needle, i', '"-", i')))
        self.assertFalse(scaling.questions('for x in sorted(items):\n print(x)'))
        self.assertFalse(scaling.questions('for x in items:\n def helper(xs):\n  return sorted(xs)'))
        self.assertFalse(scaling.questions('for x in xs:\n queue.pop()\n queue.insert(2, x)'))
        self.assertFalse(scaling.questions('for x in items:\n print(x)\nelse:\n items.sort()'))

    def test_comprehensions_and_repeated_loop_conditions(self):
        self.assertFalse(scaling.questions('[v for v in sorted(data)]'))
        for expr in ['[sorted(row) for row in data]', '[v for row in data for v in sorted(row)]',
                     '{v: sum(data[:v]) for v in counts}', 'while items.pop(0):\n pass',
                     'while n:\n things.insert(0, n)\n n-=1', 'for i in steps:\n a.sort()']:
            with self.subTest(expr=expr):
                self.assertEqual(len(scaling.questions(expr)), 1)

    def test_bounded_feedback_rejects_invalid_or_long_sources(self):
        self.assertFalse(scaling.questions('def bad('))
        self.assertFalse(scaling.questions(SOURCE + ' '*66000))
        self.assertEqual(len(scaling.questions(SOURCE + '\n'+SOURCE)), 1)
        self.assertEqual(len(scaling.questions('while data:\n data.pop(0)\n data.sort()\n sorted(data)\n sum(data[:2])')), 3)

    def test_storage_questions_require_two_variable_dimensions(self):
        for text in ('Memory limit: 256 MiB', 'Use linear space complexity', 'Ограничение памяти 32 МБ'):
            self.assertTrue(scaling.relevant(text))
        for source in ('a = [[0] * (n + 1) for _ in range(m)]', 'a = [n * [0]] * m',
                       'a = [[f(i, j) for j in cols] for i in rows]',
                       'a = [[None] * len(rows) for _ in range(len(items))]'):
            with self.subTest(source=source):
                hit, = scaling.questions(source)
                self.assertEqual(hit['line'], 1)
                self.assertIn('memory limit', hit['question'])
        for source in ('a = [0] * n', 'a = [[0]*3 for _ in range(n)]', 'a = [[0]*n for _ in range(2)]',
                       'a = [row for row in data]', 'a = [[0]*n for i in range(m) if valid(i)]'):
            self.assertFalse(scaling.questions(source))

    def test_scan_copy_and_membership_costs_only_when_repeated(self):
        for source, word in (('r = [data.count(k) for k in queries]', 'lookup'),
                             ('r = [data.index(k) for k in queries]', 'scan'),
                             ('r = [k for k in words if k not in set(data)]', 'rebuilt'),
                             ('for i in indexes:\n output.append(data[i:])', 'slices'),
                             ('while items:\n items = items[1:]', 'slices')):
            with self.subTest(source=source):
                hit, = scaling.questions(source)
                self.assertIn(word, hit['question'])
        for source in ('k in set(data)', 'data.index(k)', 'for k in keys:\n result = k in seen',
                       'for k in words:\n result = k in set("abc")', '[data[i:i+3] for i in indexes]',
                       'for i in indexes:\n data[i:] = replacement', 'for i in rows:\n total += sum(data[:3])'):
            self.assertFalse(scaling.questions(source))

    def test_advisory_question_enters_fresh_review_but_not_the_independent_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Workspace(Path(tmp))
            client = Script([edit(1, 'scan.py', SOURCE, check='from scan import locate\nassert locate("aaa", "aa")==[0,1]')],
                            'SKIP', 'Done')
            res = agent.solve(ws, TASK, client=client, execute=True)
            self.assertEqual(res['verification'], 'passed')
            first, independent, review = client.requests
            self.assertIn('worst-case work', first['instructions'])
            self.assertNotIn('scaling_questions', str(independent))
            self.assertNotIn('text.find', str(independent))
            self.assertIn('scaling_questions', str(review))
            self.assertIn('overlapping matches', str(review))

    def test_static_review_uses_no_extra_tools_or_execution(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(Workspace, 'check', side_effect=AssertionError):
            for task, expect in [(TASK, True), (TASK.partition('Constraints')[0], False)]:
                client = Script([edit(1, 'scan.py', SOURCE)], 'Done')
                out = agent.solve(Workspace(Path(tmp)), task, execute=False, client=client, limit=2)
                self.assertEqual(out['calls'], 2)
                self.assertEqual(out['verification'], 'disabled')
                tool = outputs(client.requests[-1])['call_1']
                self.assertTrue(tool['ok'])
                self.assertEqual('scaling_questions' in tool, expect)
