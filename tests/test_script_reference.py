"""End-to-end tests for an independent, provisional stdin reference."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rivet import agent, evidence, streams
from rivet.workspace import Workspace
from test_agent import call, edit, outputs, Script
from test_program_contracts import SCRIPT, PROGRAM


SOURCE = ("import sys\n"
          "def total(values):\n    # distinct boundary case for the reader\n"
          "    if len(values) == 1:\n        return 0\n    return sum(values)\n"
          "if __name__ == '__main__':\n"
          "    print(total(list(map(int, sys.stdin.buffer.read().split()))))\n"
          + "# Implementation detail\n" * 5)
REF = 'def reference(data):\n    return str(sum(int(x) for x in data.split()))'
CHECK = 'from tally import total\nassert total([2, 8]) == 10'


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.ws = Workspace(self.tmp)
        self.samples = streams.collect(SCRIPT, 'tally.py')

    def test_disproof_without_showing_the_draft_then_replay_after_repair(self):
        def predict(body):
            self.assertEqual(body['input'], [dict(role='user', content=SCRIPT)])
            self.assertEqual([t['name'] for t in body['tools']], ['examples'])
            self.assertFalse(body['parallel_tool_calls'])
            self.assertNotIn('Implementation detail', str(body))
            return [call(2, 'examples', code=REF, inputs=['6', '4 5 6\n', '3 7\n'])]

        def fix(body):
            trial = outputs(body)['call_2']
            self.assertTrue(trial['advisory'])
            self.assertEqual((trial['passed'], trial['total']), (1, 2))
            self.assertEqual(trial['mismatches'], [dict(stdin='6\n', expected='6', actual='0')])
            self.assertIn('can still be wrong', body['instructions'])
            return [edit(3, 'tally.py', 'return values[0]', 'return 0',
                         check='from tally import total\nassert total([9]) == 9')]

        client = Script([edit(1, 'tally.py', SOURCE, check=CHECK)], predict, fix, 'Fixed')
        result = agent.solve(self.ws, SCRIPT, client=client, execute=True)
        self.assertEqual(result['independent_examples']['passed'], 2)
        self.assertEqual(result['public_examples']['passed'], 2)
        self.assertEqual(result['checks']['passed'], 2)
        self.assertTrue(result['verified'])
        self.assertEqual(result['calls'], 4)
        self.assertFalse((self.tmp / 'tally.py').exists())

    def test_wrong_reference_cannot_override_real_tests(self):
        wrong = REF.replace('str(sum', 'str(1 + sum')
        client = Script([edit(1, 'tally.py', SOURCE, check=CHECK)],
                        [call(2, 'examples', code=wrong, inputs=['6'])], 'Done')
        result = agent.solve(self.ws, SCRIPT, execute=True, client=client)
        self.assertIn('disagrees with public example', outputs(client.requests[-1])['call_2']['error'])
        self.assertNotIn('independent_examples', result)
        self.assertEqual(result['checks']['passed'], 1)
        self.assertEqual(result['checks']['failed'], 0)

    def test_reference_runs_in_empty_copy_and_cannot_observe_project_imports(self):
        (self.tmp / 'local.py').write_bytes(b'RESULT = 8')
        self.ws.write('tally.py', PROGRAM)
        reference = ('from pathlib import Path\nassert not Path("tally.py").exists()\n'
                     'assert not Path("local.py").exists()\nPath("scratch.txt").write_text("data")\n' + REF)
        value = streams.predict(self.samples, reference, ['8', '8\r\n', '-4 1', '3 7'], 5)
        self.assertEqual(value.cases, (('8\n', '8'), ('-4 1\n', '-3')))
        self.assertEqual(value.run(self.ws, 5)['passed'], 2)
        self.assertEqual(self.ws.files(), ['local.py', 'tally.py'])

    def test_ambiguous_invalid_or_excessive_cases_are_not_run(self):
        for cases in ([], [1], [''], ['0'] * 7, ['\0'], ['3 7\n'], 'test', ['2' * 513], ['\ud800']):
            with self.subTest(cases=repr(cases)[:18]), patch.object(Workspace, 'check', side_effect=AssertionError):
                with self.assertRaises(ValueError):
                    streams.predict(self.samples, REF, cases, 1)
        for code in (REF + '\nprint(32)', 'def reference(x): return 2', '1/0', ' ' * 6001,
                     'n=0\ndef reference(data):\n global n\n n += 1\n return str(n)'):
            with self.subTest(code=code[:30]), self.assertRaises(ValueError):
                streams.predict(self.samples, code, ['7'], 3)

    def test_no_new_permission_or_action_when_excluded(self):
        with patch.object(streams, 'predict', side_effect=AssertionError):
            for body, run in ((SCRIPT, False), (SCRIPT + '\nDo not run the code.', True)):
                self.ws = Workspace(self.tmp)
                client = Script([edit(1, 'tally.py', SOURCE)], 'Done')
                result = agent.solve(self.ws, body, client=client, execute=run)
                self.assertNotIn('independent_examples', result)
                self.assertNotIn('examples', [t['name'] for t in client.requests[1]['tools']])

    def test_static_requests_disable_suite_and_tool_execution(self):
        for request in ('Do not run code.', 'Не запускай тесты.', 'Please, do not execute anything.',
                        'Только статический анализ!', 'Never run it.', 'Static review only.'):
            with self.subTest(request=request), patch.object(Workspace, 'check', side_effect=AssertionError):
                client = Script([call(1, 'check', code='print("bad")')], 'Static')
                result = agent.solve(self.ws, request, client=client, execute=True, suite=True, limit=2)
                self.assertEqual(result['verification'], 'disabled')
                self.assertNotIn('suite', result)
                self.assertNotIn('check', [t['name'] for t in client.requests[0]['tools']])
                self.assertFalse(outputs(client.requests[1])['call_1']['ok'])
        for data in ('Do not run out of space.', 'Explain "do not run code."', '> Do not run code.',
                     '~~~text\nNever run it.\n~~~', 'Do not execute the migration on production.'):
            self.assertFalse(evidence.execution_excluded(data))

    def test_original_mismatch_triggers_repair_instead_of_key_error(self):
        client = Script([edit(1, 'tally.py', 'print(0)')], 'Done',
                        [edit(2, 'tally.py', PROGRAM, check='assert True')], 'Fixed')
        result = agent.solve(self.ws, SCRIPT, client=client, execute=True, limit=4)
        self.assertTrue(result['verified'])
        self.assertEqual(result['public_examples']['passed'], 2)
        self.assertEqual(result['calls'], 4)

    def test_without_a_real_check_a_new_prediction_never_certifies_the_draft(self):
        client = Script([edit(1, 'tally.py', SOURCE)],
                        [call(2, 'examples', code=REF, inputs=['2 3 5'])], 'Unverified', 'Unverified')
        result = agent.solve(self.ws, SCRIPT, execute=True, client=client, limit=6)
        self.assertFalse(result['verified'])
        self.assertEqual(result['independent_examples']['passed'], 1)
        self.assertEqual(result['verification'], 'not_run')
