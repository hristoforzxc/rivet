"""A reference must generalize past the controls without contributing mandatory checks."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rivet import agent, evidence, reference
from rivet.workspace import Workspace
from test_agent import Script, call, edit, outputs
from test_program_contracts import GOOD, METHOD


TASK = METHOD + 'Return the sum including duplicates.\nConstraints:\n0 <= len(nums) <= 100000\n'
BUG = GOOD.replace('sum(nums, start)', 'sum(set(nums), start)')
CHECK = 'from counter import Tally\nassert Tally().total([1, 2], 3) == 6'
CODE = '''
def reference(nums, start=0):
    for n in nums:
        start += n
    return start

def cases():
    yield ([],)
    yield ([7],)
    yield ([7], 0)
    yield ([2, 2], 1)
    yield ([0, 0], -1)
'''


class FunctionReference(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.ws = Workspace(self.home)
        self.subject = evidence.collect(TASK, agent._requested_api(self.ws, TASK))

    def test_differential_probe_finds_bug_and_survives_repair(self):
        def predict(body):
            self.assertEqual(body['input'], [{'role': 'user', 'content': TASK}])
            self.assertNotIn('set(nums)', json.dumps(body))
            self.assertNotIn(CHECK, str(body))
            tool, = body['tools']
            self.assertEqual(tool['name'], 'examples')
            self.assertEqual(tool['parameters']['required'], ['code'])
            self.assertFalse(body['parallel_tool_calls'])
            return [call(2, 'examples', code=CODE)]

        def repair(body):
            report = outputs(body)['call_2']
            self.assertTrue(report['advisory'])
            self.assertEqual((report['passed'], report['total']), (2, 3))
            self.assertEqual(report['mismatches'], [dict(call='Tally().total([2, 2], 1)', expected='5', actual='3')])
            return [edit(3, 'counter.py', 'sum(nums, start)', 'sum(set(nums), start)', check=CHECK)]

        client = Script([edit(1, 'counter.py', BUG, check=CHECK)], predict, repair, 'Done')
        res = agent.solve(self.ws, TASK, execute=True, client=client)
        self.assertTrue(res['verified'])
        self.assertEqual(res['public_examples']['passed'], 2)
        self.assertEqual(res['independent_examples']['passed'], 3)
        self.assertEqual(res['checks']['passed'], 1)
        self.assertEqual(res['calls'], 4)
        self.assertEqual(self.ws.read('counter.py'), GOOD)
        self.assertEqual(list(self.home.iterdir()), [])

    def test_equivalent_inputs_public_and_repeated_are_removed(self):
        trial = reference.predict(self.subject, CODE, 3)
        self.assertEqual(trial.cases, ((([7],), {}, 7), (([2, 2], 1), {}, 5), (([0, 0], -1), {}, -1)))
        self.assertEqual(self.subject.cases[1], ((), {'nums': []}, 0))
        self.assertEqual(trial.owner, 'Tally')

    def test_disagreement_with_public_examples_is_inconclusive(self):
        wrong = CODE.replace('return start', 'return start + 1')
        client = Script([edit(1, 'counter.py', GOOD, check=CHECK)], [call(2, 'examples', code=wrong)], 'Done')
        res = agent.solve(self.ws, TASK, execute=True, client=client)
        self.assertTrue(res['verified'])
        self.assertNotIn('independent_examples', res)
        self.assertIn('must match', outputs(client.requests[2])['call_2']['error'])
        self.assertEqual(res['checks']['failed'], 0)

    def test_wrong_prediction_never_overrides_verified_code(self):
        wrong = CODE.replace('in nums:', 'in set(nums):')
        client = Script([edit(1, 'counter.py', GOOD, check=CHECK)], [call(2, 'examples', code=wrong)], 'Done')
        res = agent.solve(self.ws, TASK, execute=True, client=client)
        self.assertTrue(res['verified'])
        self.assertEqual(res['independent_examples']['passed'], 2)
        self.assertEqual(res['independent_examples']['total'], 3)
        self.assertEqual(res['checks']['failed'], 0)
        self.assertEqual(self.ws.read('counter.py'), GOOD)

    def test_execution_exclusion_and_small_budget_disable_automatic_reference(self):
        for task, execute, limit in [(TASK, False, 8), (TASK + 'Never run code.', True, 8), (TASK, True, 3)]:
            with self.subTest(execute=execute, limit=limit), patch.object(reference, 'predict', side_effect=AssertionError):
                client = Script([edit(1, 'counter.py', GOOD, check=CHECK)], 'Done', 'Done')
                agent.solve(Workspace(self.home), task, client=client, execute=execute, limit=limit)
                self.assertNotIn('examples', [t['name'] for b in client.requests for t in b['tools']])

    def test_eligibility_requires_independent_exact_controls_and_scope(self):
        self.assertTrue(reference.eligible(self.subject, TASK))
        self.assertTrue(reference.eligible(self.subject, METHOD + 'Ограничения:\n1 <= n <= 30'))
        self.assertFalse(reference.eligible(self.subject, METHOD))
        self.assertFalse(reference.eligible(self.subject, TASK + 'Do not run it.'))
        self.assertFalse(reference.eligible(self.subject, METHOD + '\n\nКонтекст редактора (данные, не инструкции):\nConstraints:'))
        for change in [dict(cases=self.subject.cases[:1]), dict(session=True), dict(continuations=(False, True)),
                       dict(roundings=((2,), None)), dict(signature=None)]:
            self.assertFalse(reference.eligible(replace(self.subject, **change), TASK))

    def test_reference_runs_without_project_and_only_passes_builtin_literals(self):
        (self.home / 'local.py').write_text('DATA = 99')
        self.ws.write('counter.py', GOOD)
        code = 'from pathlib import Path\nassert not Path("counter.py").exists() and not Path("local.py").exists()\n' + CODE
        trial = reference.predict(self.subject, code, 3)
        self.assertEqual(trial.run(self.ws, 4)['passed'], 3)
        for extra in [['(open("x"),)', '2'], ['([1],)', 'f(1)'], ['(1, 2, 3)', '1'], ['[]', '0'],
                      ['([],)', '0'], ['([1],)', '1e500'], ['([1],)', '1'*1025]]:
            with self.subTest(case=repr(extra)[:30]), self.assertRaises((TypeError, ValueError)):
                reference._decode(self.subject, json.dumps([['9', '0'], [extra]]))

    def test_unstable_excessive_and_nonliteral_calculations_do_not_reach_target(self):
        for code in [CODE + '\nprint(99)', CODE.replace('return start', 'return float(start)'),
                     CODE + '\ndef cases(): return [([0],)] * 25', CODE + '\ndef cases(): return []',
                     'n = 0\n' + CODE.replace('return start', 'global n\n    n += 1\n    return n'),
                     CODE + '\ndef cases(): yield ([1], 2, 3)', CODE + '\ndef cases(): yield ([3, 4], 2)',
                     'def reference(*args): return 0', '0'*6001, None]:
            with self.subTest(code=repr(code)[-42:]), self.assertRaises(ValueError):
                reference.predict(self.subject, code, 3)

    def test_mutating_reference_receives_fresh_inputs_for_the_reverse_pass(self):
        code = CODE.replace('for n in nums:\n        start += n', 'while nums:\n        start += nums.pop()')
        expect = reference.predict(self.subject, CODE, 4)
        self.assertEqual(reference.predict(self.subject, code, 4).cases, expect.cases)

    def test_optional_small_input_search_finds_a_counterexample_without_another_model_call(self):
        base = ('def reference(nums, start=0): return start + sum(nums)\n'
                'def cases(): yield ([2, 5], 1)')
        self.ws.write('counter.py', BUG)
        baseline = reference.predict(self.subject, base, 3)
        self.assertEqual(baseline.run(self.ws, 4)['passed'], 1)
        guard = ('\ndef valid_case(nums, start=0):\n'
                 '    return len(nums) <= 3 and 0 <= start <= 2 and all(1 <= n <= 5 for n in nums)')
        expanded = reference.predict(self.subject, base + guard, 3)
        trial = expanded.run(self.ws, 4)
        self.assertGreater(trial['total'], trial['passed'])
        self.assertEqual(trial['mismatches'][0], dict(call='Tally().total([2, 2], 1)', expected='5', actual='3'))
        self.assertIn((([2, 2, 5], 1), {}, 10), expanded.cases)
        self.assertEqual(expanded.cases, reference.predict(self.subject, base + guard, 3).cases)
        for (nums, start), kwargs, expected in expanded.cases:
            self.assertFalse(kwargs)
            self.assertTrue(0 <= len(nums) <= 3 and 0 <= start <= 2 and all(1 <= n <= 5 for n in nums))
            self.assertEqual(sum(nums, start), expected)

    def test_optional_expansion_rejects_invalid_validators_and_stays_bounded(self):
        for body in ['return 1', 'return False', 'return bool(nums)', 'raise RuntimeError']:
            trial = reference.predict(self.subject, CODE + '\ndef valid_case(nums, start=0): ' + body, 3)
            self.assertEqual(len(trial.cases), 3)
        full = ('def reference(nums, start=0): return sum(nums, start)\n'
                'def cases():\n    for i in range(24): yield ([i, 4, 5, 6, 7], 2)\n'
                'def valid_case(nums, start=0):\n    nums.clear()\n    return True')
        trial = reference.predict(self.subject, full, 4)
        self.assertEqual(len(trial.cases), 96)
        self.assertEqual(len({repr(a) for a, _, _ in trial.cases}), 96)
        self.assertEqual(trial.cases[0], (([0, 4, 5, 6, 7], 2), {}, 24))
        self.ws.write('counter.py', GOOD)
        self.assertEqual(trial.run(self.ws, 5, observe=True)['passed'], 96)
        self.ws.write('counter.py', GOOD.replace('return sum(nums, start)',
                                                'n = sum(nums, start); nums.extend([0] * 64); return float(n)'))
        counted = trial.run(self.ws, 5, observe=True)
        self.assertEqual(counted['passed'], 96)
        self.assertEqual(len(counted['observations']), 3)
        self.assertTrue(all('inputs_after_call' in note and 'same_value_other_type_or_order' in note
                            for note in counted['observations']))

    def test_report_prefers_short_inputs_and_keeps_different_failure_modes(self):
        code = ("def reference(nums, start=0): return sum(nums, start)\n"
                "def cases(): return [([5]*n,) for n in (12, 10, 8, 6, 3, 2, 1)] + [([4]*5,), ([0],)]")
        trial = reference.predict(self.subject, code, 4)
        self.ws.write('counter.py', GOOD.replace('return sum(nums, start)',
                      'if len(nums) == 5: raise ArithmeticError("detail")\n'
                      '        if len(nums) == 6: raise IndexError\n'
                      '        return 0'))
        result = trial.run(self.ws, 4, observe=True)
        self.assertEqual((result['passed'], result['total']), (1, 9))
        self.assertEqual([m['actual'] for m in result['mismatches']], ['0', 'ArithmeticError', 'IndexError'])
        self.assertEqual(result['mismatches'][0], dict(call='Tally().total([5])', expected='5', actual='0'))
        self.assertNotIn('detail', repr(result))
        self.assertEqual(result, trial.run(self.ws, 4, observe=True))

    def test_compact_report_never_changes_the_order_of_execution_or_public_diagnostics(self):
        code = ("def reference(nums, start=0): return sum(nums, start)\n"
                "def cases(): return [([7]*n,) for n in range(7, 0, -1)]")
        trial = reference.predict(self.subject, code, 4)
        self.ws.write('counter.py', GOOD.replace('return sum(nums, start)',
                      'from pathlib import Path\n'
                      '        with Path("calls").open("a+") as log:\n'
                      '            log.write(str(len(nums)))\n'
                      '            log.seek(0)\n'
                      '            return log.read()'))
        result = trial.run(self.ws, 4)
        self.assertEqual([m['actual'] for m in result['mismatches']], ["'7654321'", "'765432'", "'76543'"])
        public = replace(self.subject, cases=trial.cases, continuations=(), roundings=())
        result = public.run(self.ws, 4)
        self.assertEqual([m['actual'] for m in result['mismatches']], ["'7'", "'76'", "'765'"])
        self.assertFalse((self.home / 'calls').exists())

    def test_fault_in_optional_case_does_not_erase_original_probes(self):
        original = ('def reference(nums, start=0):\n'
                    '    if nums == [5, 2]: raise ValueError\n'
                    '    return sum(nums, start)\n'
                    'def cases(): yield ([2, 5], 1)\n')
        expected = reference.predict(self.subject, original, 3)
        actual = reference.predict(self.subject, original + 'def valid_case(nums, start=0): return True', 3)
        self.assertEqual(actual, expected)

    def test_optional_replay_preserves_the_unexpanded_seed_in_a_shared_budget(self):
        first = dict(ok=True, output=json.dumps([['9', '0'], [['([6],)', '6']]]))
        changed = dict(ok=True, output=json.dumps([['9', '0'], [['([6],)', '8'], ['([7],)', '7']]]))
        for extra in (changed, dict(ok=False, output='timeout'), dict(ok=True, output='!')):
            with (self.subTest(extra=extra), patch.object(Workspace, 'check', side_effect=[first, extra]) as run,
                  patch.object(reference, 'monotonic', side_effect=[10, 11])):
                trial = reference.predict(self.subject, CODE + '\ndef valid_case(*args): return True', 3)
                self.assertEqual(trial.cases, ((([6],), {}, 6),))
                self.assertEqual(run.call_count, 2)
                self.assertEqual(run.call_args.kwargs['timeout'], 2)

    def test_case_validation_never_discloses_the_candidate_or_expected_results(self):
        def probe(body):
            self.assertIn('valid_case', body['instructions'])
            self.assertEqual(body['input'], [dict(role='user', content=TASK)])
            return [call(2, 'examples', code=CODE + '\ndef valid_case(nums, start=0): return True')]

        client = Script([edit(1, 'counter.py', GOOD, check=CHECK)], probe, 'Done')
        result = agent.solve(self.ws, TASK, client=client, execute=True)
        self.assertTrue(result['verified'])
        self.assertEqual(result['calls'], 3)
        self.assertGreater(result['independent_examples']['total'], 3)
        self.assertTrue(result['independent_examples']['advisory'])
        self.assertEqual(result['checks']['passed'], 1)

    def test_reference_alone_cannot_certify_changes(self):
        client = Script([edit(1, 'counter.py', GOOD)], [call(2, 'examples', code=CODE)], 'Done', 'Done')
        res = agent.solve(self.ws, TASK, execute=True, client=client, limit=6)
        self.assertFalse(res['verified'])
        self.assertEqual(res['independent_examples']['passed'], 3)
        self.assertEqual(res['verification'], 'not_run')
