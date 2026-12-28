"""End-to-end tests for an independent, provisional stdin reference."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rivet import agent, evidence, scaling, streams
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

    def test_bounded_reference_uses_only_small_controls_but_draft_runs_every_sample(self):
        task = SCRIPT + '\nSample Input 3\n1 2 3 4 5\nSample Output 3\n15\n'
        bounded = ('# max_input_tokens: 2\ndef reference(data):\n    assert len(data.split()) <= 2\n'
                   '    return str(sum(map(int, data.split())))')
        source = SOURCE.replace('return 0', 'return values[0]')
        calls = Script([edit(1, 'tally.py', source, check=CHECK)],
                       [call(2, 'examples', code=bounded, inputs=['1 4'])], 'Done')
        events = []
        result = agent.solve(self.ws, task, execute=True, client=calls, emit=events.append)
        self.assertEqual(result['public_examples']['passed'], 3)
        report = result['independent_examples']
        self.assertEqual((report['passed'], report['controls_checked'], report['skipped_controls']), (1, 2, [3]))
        self.assertTrue(report['advisory'])
        self.assertNotIn('focused_review', [entry['kind'] for entry in events])
        self.assertIn('skipped_controls', calls.requests[-1]['instructions'])

    def test_size_bounds_never_hide_disagreements_or_admit_large_probes(self):
        samples = streams.Samples('sum.py', (('1 2 3\n', '6'), ('4 5\n', '9'), ('1\n', '1')))
        limited = '# max_input_tokens: 2\n' + REF
        with self.assertRaisesRegex(ValueError, 'two public controls'):
            streams.predict(samples, '# max_input_tokens: 1\n' + REF, ['7'], 3)
        with self.assertRaisesRegex(ValueError, 'exceeds'):
            streams.predict(samples, limited, ['7 8 9'], 3)
        with self.assertRaisesRegex(ValueError, 'disagrees with public example 2'):
            streams.predict(samples, limited.replace('str(sum', 'str(1 + sum'), ['7'], 3)
        probe = streams.predict(samples, limited + '\ndef valid_input(x): return True', ['3 8'], 3)
        self.assertEqual(probe.skipped_controls, (1,))
        self.assertTrue(all(len(data.split()) <= 2 for data, _ in probe.cases))

    def test_tiny_alternating_game_disproves_a_parity_shortcut(self):
        task = ('Create a standalone stones.py. Read the sizes of piles from stdin. Two players take turns '
                'removing one or two stones from a single pile. The player who cannot move loses. '
                'Print 1 if the first player wins, otherwise 0, to stdout.\n'
                'Sample Input 1\n1\nSample Output 1\n1\n\nSample Input 2\n1 1\nSample Output 2\n0\n\n'
                'Sample Input 3\n1 1 1 1 1 1 1 1 1 1\nSample Output 3\n0\n')
        code = ('import sys\n\ndef win(piles):\n    return sum(piles) % 2\n\n'
                'if __name__ == "__main__":\n    print(win(list(map(int,sys.stdin.read().split()))))\n'
                + '# Count the number of moves\n' * 7)
        ref = ('# max_input_tokens: 3\nfrom functools import cache\n@cache\ndef wins(p):\n'
               '    return any(not wins(p[:i]+(v-x,)+p[i+1:]) for i,v in enumerate(p) '
               'for x in (1,2) if x<=v)\ndef reference(s): return str(int(wins(tuple(map(int,s.split())))))')
        def compare(body):
            self.assertIn('memoized search', body['instructions'])
            self.assertNotIn('sum(piles)', str(body))
            return [call(2, 'examples', code=ref, inputs=['2', '3', '1 2 3'])]

        def repair(body):
            observed = outputs(body)['call_2']['mismatches']
            self.assertIn(dict(stdin='2\n', expected='1', actual='0'), observed)
            return [edit(3, 'stones.py', 'from functools import reduce\n    from operator import xor\n'
                         '    return int(reduce(xor,(v%3 for v in piles),0)!=0)', 'return sum(piles) % 2',
                         check='from stones import win\nassert win([2]) == 1')]

        client = Script([edit(1, 'stones.py', code, check='from stones import win\nassert win([1]) == 1')],
                        compare, repair, 'Done')
        result = agent.solve(self.ws, task, client=client, execute=True)
        self.assertEqual(result['public_examples']['passed'], 3)
        self.assertEqual(result['independent_examples']['passed'], 3)
        self.assertEqual(result['independent_examples']['skipped_controls'], [3])
        self.assertTrue(result['verified'])
        self.assertFalse(scaling.alternating_play('Players take turns entering names.'))
        self.assertFalse(scaling.alternating_play('Report the winner of the race.'))
        self.assertTrue(scaling.alternating_play('Игроки ходят по очереди. Кто выиграет?'))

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

    def test_validated_stdin_edits_find_a_failure_and_preserve_handwritten_inputs(self):
        code = REF + '\ndef valid_input(data): return all(-10 <= int(v) <= 10 for v in data.split())'
        self.ws.write('tally.py', SOURCE)
        baseline = streams.predict(self.samples, REF, ['2 8'], 4)
        self.assertEqual(baseline.run(self.ws, 5)['passed'], 1)
        expanded = streams.predict(self.samples, code, ['2 8'], 4)
        self.assertEqual(len(expanded.cases), 6)
        self.assertEqual(expanded.cases[0], baseline.cases[0])
        self.assertEqual(expanded, streams.predict(self.samples, code, ['2 8'], 4))
        result = expanded.run(self.ws, 5)
        self.assertIn(dict(stdin='8\n', expected='8', actual='0'), result['mismatches'])
        self.assertEqual(len(set(expanded.cases)), len(expanded.cases))

    def test_preserve_counts_domains_and_six_case_cap(self):
        public = streams.Samples('sum.py', (('2\n4 5\n', '9'), ('1\n6\n', '6')))
        code = ('def reference(data): return str(sum(map(int, data.split()[1:])))\n'
                'def valid_input(data):\n'
                '    n, *nums = map(int, data.split())\n'
                '    return len(nums) == n and n == len(set(nums)) and all(1 <= v <= 9 for v in nums)')
        check = streams.predict(public, code, ['2\n6 7', '3\n1 2 3'], 4)
        self.assertEqual(len(check.cases), 6)
        for data, expected in check.cases:
            n, *nums = map(int, data.split())
            self.assertEqual((n, n), (len(nums), len(set(nums))))
            self.assertTrue(all(1 <= v <= 9 for v in nums))
            self.assertEqual(str(sum(nums)), expected)
        self.assertFalse(set(check.cases) & set(public.cases))
        for clause in ('return 1', 'return False', 'return len(data.split()) == 3', 'raise ValueError'):
            bad = REF + '\ndef valid_input(data): ' + clause
            self.assertEqual(streams.predict(self.samples, bad, ['2 4 5'], 3).cases, (('2 4 5\n', '11'),))
        self.assertEqual(streams._proposals(['a\n'] * 6, set()), [])
        self.assertLessEqual(len(streams._proposals([' '.join(map(str, range(32)))], set())), 64)
        self.assertEqual(list(streams._alternatives('x y\n1.2\n')), [])

    def test_malformed_reference_selection_cannot_introduce_arbitrary_stdin(self):
        for output in ('null', '12', '[[], [true]]', '[[], [-1]]', '[[], [1, 1]]', '[[], [10, 1]]'):
            with self.subTest(output=output), patch.object(Workspace, 'check', return_value={'ok': True, 'output': output}):
                with self.assertRaises(ValueError):
                    streams.predict(self.samples, REF + '\ndef valid_input(data): return True', ['1 4'], 4)

    def test_extra_stdin_failure_preserves_all_original_samples(self):
        check = REF.replace('    return', '    if data.split() == ["8", "2"]: raise ValueError\n    return')
        expected = streams.predict(self.samples, check, ['2 8'], 3)
        extra = check + '\ndef valid_input(data): return True'
        self.assertEqual(streams.predict(self.samples, extra, ['2 8'], 3), expected)

    def test_invalid_expansion_cannot_replace_an_original_stdin_answer(self):
        initial = [v for _, v in self.samples.cases] + ['10']
        first = dict(ok=True, output=json.dumps([initial, []]))
        other = dict(ok=True, output=json.dumps([initial[:-1] + ['-10', '10'], [0]]))
        for extra in (other, dict(ok=False, output='timeout'), dict(ok=True, output='!')):
            with (self.subTest(extra=extra), patch.object(Workspace, 'check', side_effect=[first, extra]) as run,
                  patch.object(streams, 'monotonic', side_effect=[10, 11])):
                trial = streams.predict(self.samples, REF + '\ndef valid_input(data): return True', ['2 8'], 3)
                self.assertEqual(trial.cases, (('2 8\n', '10'),))
                self.assertEqual(run.call_count, 2)
                self.assertEqual(run.call_args.kwargs['timeout'], 2)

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
