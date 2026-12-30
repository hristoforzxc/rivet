"""Check constructive output by a relation, including collisions and multiple witnesses."""
import json
from pathlib import Path
import tempfile
from threading import Event
from time import monotonic
import unittest
from unittest.mock import patch

from rivet import agent, streams
from rivet.workspace import Workspace
from test_agent import Script, call, edit, outputs


TASK = ('Create pair.py. Read an integer n >= 2 from stdin. Print two positive integers that '
        'sum to n to stdout. If there are multiple solutions, print any one of them.\n'
        'Sample Input 1\n6\nSample Output 1\n2 4\n\nSample Input 2\n9\nSample Output 2\n4 5\n')
VALIDATOR = '''def accepts(data, output):
    try:
        a, b = map(int, output.split())
        return min(a,b) > 0 and a + b == int(data)
    except ValueError:
        return False
'''
CASES = [dict(stdin='2', valid='1 1', invalid='0 2'),dict(stdin='100\n',valid='2 98',invalid='2 99')]
PROGRAM = 'n=int(input())\nprint(n-1,1)\n'
BAD = 'n=int(input())\nprint(n-2,2)\n'


def challenge(code=VALIDATOR, cases=CASES):
    return [call(2, 'examples', code=code, cases=cases)]


class WitnessChecks(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.workspace = Workspace(self.root)

    def run_agent(self, *turns, execute=True, task=TASK):
        self.client = Script(*turns)
        return agent.solve(self.workspace, task, execute=execute, client=self.client, limit=7)

    def test_alternative_witness_retains_verification_without_a_false_sample_error(self):
        result = self.run_agent([edit(1,'pair.py',PROGRAM,check='assert True')], challenge(), 'Ready')
        self.assertTrue(result['verified'], result)
        self.assertNotIn('public_examples',result)
        report = result['independent_examples']
        self.assertTrue(report['advisory'])
        self.assertEqual((report['passed'],report['total'],report['public']), (4,4,2))
        self.assertEqual(report['mismatches'],[])
        probe = self.client.requests[1]
        self.assertEqual([tool['name'] for tool in probe['tools']],['examples'])
        self.assertIn('accepts',probe['instructions'])
        self.assertEqual(probe['input'],[self.client.requests[0]['input'][-1]])
        self.assertNotIn('n-1',str(probe))
        self.assertIn('multiple', self.client.requests[2]['instructions'].lower())
        self.assertFalse((self.root/'pair.py').exists())

    def test_failed_witness_is_advisory_and_replayed_after_repair(self):
        result = self.run_agent([edit(1,'pair.py',BAD,check='assert True')],challenge(),
                                [edit(3,'pair.py',PROGRAM,check='assert True')], 'Ready')
        prior = outputs(self.client.requests[2])['call_2']
        self.assertEqual(prior['passed'],3)
        self.assertEqual(prior['mismatches'][0]['stdin'], '2\n')
        self.assertEqual(prior['mismatches'][0]['actual'], '0 2')
        self.assertNotIn('expected', prior['mismatches'][0])
        self.assertEqual(result['independent_examples']['passed'],4)
        self.assertTrue(result['verified'])

    def test_validator_cannot_certify_draft_or_hide_solver_failure(self):
        for check in (None, 'assert False'):
            with self.subTest(check=check):
                self.workspace = Workspace(self.root)
                result = self.run_agent([edit(1,'pair.py',PROGRAM,check=check)], challenge(), 'Done', 'Done')
                self.assertEqual(result['independent_examples']['passed'], 4)
                self.assertFalse(result['verified'])

    def test_reject_bad_controls_before_running_a_draft(self):
        examples = streams.witnesses(TASK,'pair.py')
        for code in ('def accepts(data, output): return True', 'def accepts(data, output): return bool(output)',
                     VALIDATOR.replace('min(a,b) > 0','min(a,b) >= 0'),
                     VALIDATOR.replace('min(a,b) > 0','a == 1'), 'print(42)\n'+VALIDATOR,
                     'def accepts(data, output): return 1', 'def accepts(data, output): return False',
                     VALIDATOR + '\nraise SystemExit(0)', VALIDATOR.replace('a, b =', 'a, b, *_ =')):
            with self.subTest(code=code[:56]), self.assertRaises(ValueError):
                streams.validate_witnesses(examples, code, CASES, 3.)

    def test_only_new_bounded_and_well_formed_cases(self):
        examples = streams.witnesses(TASK,'pair.py')
        for cases in ([], CASES*3, CASES[:1]*2, [dict(CASES[0],stdin='6\r\n')], [dict(CASES[0],valid='')],
                      [dict(CASES[0],invalid='1 1')], [dict(CASES[0],stdin='2'*513)], [dict(CASES[0],more=4)],
                      [{'stdin': '3'}], [dict(CASES[0], stdin=2)], [None], [dict(CASES[1],stdin='3\x00')]):
            with self.subTest(cases=str(cases)[:36]), patch.object(Workspace,'check') as check, self.assertRaises(ValueError):
                streams.validate_witnesses(examples, VALIDATOR, cases, 3.)
            check.assert_not_called()

    def test_require_explicit_non_unique_output_and_user_authorization(self):
        for task in [TASK.replace('multiple solutions, print any one of them','questions, print zero'),
                     TASK.replace('stdin','the database'), TASK+'\nDo not run code.',
                     TASK+'\nThis is an interactive problem.', TASK+'\nAllow relative error 0.001.']:
            self.assertIsNone(streams.witnesses(task, 'pair.py'), task)
        for clause in ('Any valid answer is accepted.', 'You can output any valid pair.',
                       'If there are several possible outputs, return any of them.',
                       'Выведите любой допустимый ответ.'):
            task = TASK.replace('If there are multiple solutions, print any one of them.',clause)
            self.assertEqual(len(streams.witnesses(task,'pair.py').cases),2)
            self.assertIsNone(streams.collect(task,'pair.py'))
        with patch.object(Workspace,'check') as check:
            self.run_agent([edit(1,'pair.py',PROGRAM)],'Ready',execute=False)
        check.assert_not_called()

    def test_no_project_or_implementation_in_validator_environment(self):
        (self.root/'side.txt').write_text('project')
        code = ('from pathlib import Path\nassert not Path("side.txt").exists()\n'
                'assert not Path("pair.py").exists()\n'+VALIDATOR)
        self.workspace.write('pair.py', PROGRAM)
        trial = streams.validate_witnesses(streams.witnesses(TASK,'pair.py'),code,CASES,3.)
        versions = {}
        self.assertEqual(trial.run(self.workspace,5.,versions=versions)['passed'],4)
        self.assertEqual(set(versions),{'side.txt','pair.py'})

    def test_interpreter_failure_is_distinguishable_from_rejected_output(self):
        self.workspace.write('pair.py', 'print(1,int(input())-1)\nraise SystemExit(2)')
        trial = streams.validate_witnesses(streams.witnesses(TASK,'pair.py'),VALIDATOR,CASES,3.)
        report = trial.run(self.workspace,5.)
        self.assertEqual(report['passed'],0)
        self.assertEqual(report['mismatches'][0]['reason'],'execution failed')
        self.assertLess(len(json.dumps(report)),2200)

    def test_discard_incomplete_results_when_project_changes(self):
        self.workspace.write('pair.py', PROGRAM)
        trial = streams.validate_witnesses(streams.witnesses(TASK, 'pair.py'), VALIDATOR, CASES, 3.)
        for change_at in (1, len(trial.inputs)):
            with self.subTest(change_at=change_at):
                versions = {}
                check = self.workspace.check
                calls = 0

                def editing(*args, **kwargs):
                    nonlocal calls
                    report = check(*args, **kwargs)
                    calls += 1
                    if calls == change_at:
                        (self.root / 'external.py').write_text(f'x={change_at}')
                    return report

                with patch.object(self.workspace, 'check', editing):
                    report = trial.run(self.workspace, 6., versions=versions)
                self.assertIn('error', report)
                self.assertEqual(report['passed'], 0)
                self.assertFalse(report['mismatches'])
                self.assertFalse(versions)

    def test_cancellation_between_examples_stops_subprocesses(self):
        self.workspace.write('pair.py', PROGRAM)
        cancel = Event()
        run = agent._Run(self.workspace, True, lambda event: None, cancel, monotonic() + 60)
        run.predictions = streams.validate_witnesses(streams.witnesses(TASK, 'pair.py'), VALIDATOR, CASES, 3.)
        check = self.workspace.check

        def stopping(*args, **kwargs):
            result = check(*args, **kwargs)
            cancel.set()
            return result

        with patch.object(self.workspace, 'check', side_effect=stopping) as invoke:
            with self.assertRaisesRegex(agent.Failure, 'cancelled'):
                run._predict_examples()
        self.assertEqual(invoke.call_count, 1)
        self.assertFalse(run.independent)

    def test_deadline_is_inconclusive_and_uses_no_more_checks(self):
        self.workspace.write('pair.py', PROGRAM)
        trial = streams.validate_witnesses(streams.witnesses(TASK, 'pair.py'), VALIDATOR, CASES, 3.)
        versions = {}
        with patch.object(self.workspace, 'check') as check:
            self.assertIn('error', trial.run(self.workspace, 0., versions=versions))
            check.assert_not_called()
        self.assertFalse(versions)
        self.workspace.write('pair.py', 'while True: pass')
        report = trial.run(self.workspace, .4, versions=versions)
        self.assertIn('error', report)
        self.assertFalse(report['mismatches'])
        self.assertFalse(versions)

    def test_equivalent_wording_and_limits(self):
        for clause in ('There can be multiple solutions. You may print any one of them.',
                       'If more than one solution exists, output any of them.',
                       'If multiple answers exist, print any one.',
                       'If multiple choices are allowed, you may output any valid pair.',
                       'Если решений несколько, выведите любое из них.'):
            task = TASK.replace('If there are multiple solutions, print any one of them.', clause)
            self.assertIsNotNone(streams.witnesses(task, 'pair.py'), clause)
            self.assertIsNone(streams.collect(task, 'pair.py'), clause)
        for clause in ('Do not output any pair. Return the smallest sum.',
                       'If there are multiple solutions, choose the smallest one.',
                       'Count how many solutions exist. If there is any solution, print YES.',
                       'Print any pair with absolute or relative error below 0.01.'):
            task = TASK.replace('If there are multiple solutions, print any one of them.', clause)
            self.assertIsNone(streams.witnesses(task, 'pair.py'), clause)
