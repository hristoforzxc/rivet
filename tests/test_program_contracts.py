"""A callable can belong to a class, or be the entry point of a script."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rivet import agent, evidence
from rivet.workspace import Workspace
from tests.test_agent import Script, edit


METHOD = ('Create a standalone counter.py. Implement the following method.\n'
          'class Tally:\n    def total(self, nums: list[int], start: int = 0) -> int:\n'
          'Example 1:\nInput: nums = [3, 4], start = 2\nOutput: 9\n'
          'Example 2:\nInput: nums = []\nOutput: 0\n')
GOOD = 'class Tally:\n    def total(self, nums, start=0):\n        return sum(nums, start)\n'
SCRIPT = ('Create a standalone tally.py. Read from stdin and write only the sum to stdout.\n'
          'Sample Input 1\n\n3 7\r\n\nSample Output 1\n\n10\r\n\nExplanation here.\n'
          'Sample Input 2\n1\n-4\nSample Output 2\n-3\n')
PROGRAM = 'import sys\nif __name__ == "__main__":\n    print(sum(map(int, sys.stdin.buffer.read().split())))\n'


class Contracts(unittest.TestCase):
    def setUp(self):
        t = TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.work = Workspace(Path(t.name))

    def run_agent(self, task, target, code, *, execute=True, check=None):
        client = Script([edit(1, target, code, check=check)] if check else [edit(1, target, code)], 'Done')
        result = agent.solve(self.work, task, client=client, limit=2, execute=execute)
        self.context = json.dumps(client.requests[-1]['input'])
        return result

    def test_class_signature_and_examples(self):
        r = self.run_agent(METHOD, 'counter.py', GOOD, check='from counter import Tally\nassert Tally().total([1]) == 1')
        self.assertNotIn('contract_issue', r)
        self.assertEqual(r['public_examples'], {'passed': 2, 'total': 2, 'mismatches': []})
        self.assertTrue(r['verified'])

    def test_do_not_accept_global_function_or_wrong_owner(self):
        fn = evidence.declaration(METHOD)
        for code in ['def total(self, nums, start=0): pass', GOOD.replace('Tally', 'Other'),
                     GOOD.replace('total', 'count'), GOOD.replace('start=0', 'start=1'),
                     GOOD.replace('nums', 'values')]:
            with self.subTest(code=code):
                self.assertTrue(agent._signature_issue(fn, code, task=METHOD))
        for code in [GOOD, 'class Tally(Parent): pass', 'from other import Tally',
                     'class Tally:\n    total = delegated']:
            with self.subTest(code=code):
                self.assertFalse(agent._signature_issue(fn, code, task=METHOD))

    def test_ambiguous_method_does_not_create_module_function(self):
        for task in [METHOD.replace('class Tally:\n', ''), METHOD.replace('    def', '    @classmethod\n    def'),
                     METHOD.replace('class Tally:', 'class Tally(Base):'),
                     METHOD + '\nclass Different:\n    def total(self, nums: list[int], start: int = 0) -> int:']:
            with self.subTest(task=task):
                self.assertIsNone(evidence.declaration(task))

    def test_bound_signature_handles_positional_values_and_nonshared_instances(self):
        task = METHOD.partition('Example')[0] + 'total([1], 1) -> 2\ntotal([2]) -> 2'
        draft = GOOD.replace('return sum(nums, start)', 'self.calls = getattr(self, "calls", 0) + 1\n'
                             '        return sum(nums, start) + self.calls - 1')
        r = self.run_agent(task, 'counter.py', draft)
        self.assertEqual(r['public_examples']['passed'], 2)

    def test_bad_method_gives_bound_call_feedback(self):
        r = self.run_agent(METHOD, 'counter.py', GOOD.replace('sum(nums, start)', 'sum(nums)'))
        failure, = r['public_examples']['mismatches']
        self.assertIn('Tally().total(', failure['call'])
        self.assertEqual(failure['actual'], '7')
        self.assertEqual(r['verification'], 'failed')

    def test_script_handles_blank_lines_crlf_multiple_lines_and_entry_point(self):
        r = self.run_agent(SCRIPT, 'tally.py', PROGRAM)
        self.assertEqual(r['public_examples'], {'passed': 2, 'total': 2, 'mismatches': []})
        self.assertFalse(r['verified'])  # Visible samples alone do not prove general correctness.
        self.assertIn('Public examples on the current draft', self.context)
        self.assertFalse((self.work.root / 'tally.py').exists())

    def test_bad_output_and_runtime_error_are_visible_and_independent(self):
        r = self.run_agent(SCRIPT, 'tally.py', 'a, b = map(int, input().split())\nprint(a-b)\n', check='assert True')
        self.assertFalse(r['verified'])
        first, second = r['public_examples']['mismatches']
        self.assertIn('-4', first['actual'])
        self.assertIn('10', first['expected'])
        self.assertIn('ValueError', second['actual'])

    def test_no_script_execution_when_ambiguous_disallowed_or_asked_static(self):
        for task, execute in [(SCRIPT, False), ('Create tally.py. Do not run it. ' + SCRIPT, True),
                              (SCRIPT.replace('stdin', 'a file'), True),
                              (SCRIPT + '\nAny valid answer is accepted.', True),
                              (SCRIPT.replace('Sample Output 1', 'Sample Output 3').split('Sample Input 2')[0], True),
                              (SCRIPT.split('Sample Input 2')[0] + 'Sample Input 2\n3 7\nSample Output 2\n20', True),
                              (SCRIPT.replace('Sample Input', 'Generic Input'), True)]:
            with self.subTest(task=task, execute=execute):
                self.work = Workspace(self.work.root)
                r = self.run_agent(task, 'tally.py', PROGRAM, execute=execute)
                self.assertNotIn('public_examples', r)

    def test_order_of_operations_is_separate_from_order_of_output(self):
        from rivet import streams

        for condition in ('You can apply the operations in any order.',
                          'By performing the following operation one or more times in any order, count the pairs.',
                          'The moves may be performed in any order.', 'Можно выполнять шаги в любом порядке.'):
            task = SCRIPT + '\n' + condition
            self.assertEqual(len(streams.collect(task, 'tally.py').cases), 2)
            for ambiguous in ('Print the steps in any order.', 'You may return any valid solution.',
                              'Выведите операции в любом порядке.', 'Several outputs are possible.'):
                self.assertIsNone(streams.collect(task + ' ' + ambiguous, 'tally.py'))

    def test_fenced_stdio_data_is_never_parsed_as_python(self):
        fence = chr(96) * 3
        data = "x = 'a'\nprint(x)"
        task = (f'Create echo.py. Copy stdin to stdout.\n### Sample Input 1\n{fence}text\n{data}\n{fence}\n'
                f'### Sample Output 1\n{fence}\n{data}\n{fence}\n')
        r = self.run_agent(task, 'echo.py', 'import sys\nsys.stdout.write(sys.stdin.read())\n')
        self.assertEqual(r['public_examples']['passed'], 1)
