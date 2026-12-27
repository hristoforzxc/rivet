"""A caller predicts exact return values before the driver exposes the staged behavior."""
from pathlib import Path
import json
import tempfile
import unittest
from rivet.agent import solve
from rivet.workspace import Workspace
from test_agent import Script, edit, call, outputs

TASK = ('Create values.py. Implement this importable function.\ndef merge(a, b):\n'
        'Combine two sequences into one sequence of their elements, in order.')
CODE = 'def merge(a, b): return (a,b)'
GOOD = 'def merge(a, b): return tuple(a)+tuple(b)'
CHECK = 'from values import merge\nassert len(merge((1,), (2,))) == 2'
PREDICTION = dict(call='merge((1, 2), (3,))',expected='(1, 2, 3)')


def challenge(*cases):
    return call(2,'examples',reason='Elements remain in order, no grouping.',cases=list(cases))


class IndependentCases(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)

    def run_code(self, proposal, *steps, source=CODE, task=TASK, limit=8):
        self.workspace=Workspace(self.root)
        self.client=Script([edit(1,'values.py',source,check=CHECK)],[proposal],*steps,'Done')
        self.events=[]
        return solve(self.workspace,task,client=self.client,execute=True,limit=limit,emit=self.events.append)

    def test_shape_prediction_reaches_reviewer_and_is_repeated_after_repair(self):
        result=self.run_code(challenge(PREDICTION),[edit(3,'values.py',GOOD,check=CHECK)])
        self.assertEqual(result['answer'],'Done')
        self.assertTrue(result['verified'])
        first, blind, review, final=self.client.requests
        self.assertEqual([t['name'] for t in blind['tools']], ['examples'])
        self.assertNotIn('return (a,b)',str(blind))
        self.assertNotIn('len(merge',str(blind))
        self.assertEqual(blind['input'][-1]['content'],TASK)
        self.assertNotIn('examples',[t['name'] for t in first['tools']])
        mismatch=outputs(review)['call_2']
        self.assertEqual(mismatch.get('passed'),0)
        self.assertEqual(mismatch['mismatches'][0]['actual'],'((1, 2), (3,))')
        self.assertEqual(result['independent_examples']['passed'],1)
        self.assertIn('independent_examples',json.dumps(final['input']))
        self.assertEqual(sum(e['kind']=='independent_examples' for e in self.events),2)
        self.assertEqual(self.workspace.read('values.py'),GOOD)

    def test_untrusted_suggestion_does_not_count_as_required_failure_or_confirmation(self):
        result=self.run_code(challenge(dict(call='merge((1,), (2,))', expected='[1,2]')),source=GOOD)
        self.assertTrue(result['verified'])
        self.assertEqual(result['checks']['failed'],0)
        self.assertEqual(result.get('independent_examples',{}).get('passed'),0)
        self.assertNotIn('public_examples',result)
        self.assertEqual(result['calls'],3)

    def test_ignore_unsafe_or_mismatched_requests_instead_of_running_them(self):
        for args in ([dict(call='other((1,), (2,))',expected='3')],
                     [dict(call='merge(open("data"), (2,))',expected='3')],
                     [dict(call='merge(1, 2)',expected='print(2)')],
                     [dict(call='merge(1, 2)',expected='0; print(2)')], [PREDICTION]*5, []):
            with self.subTest(cases=args):
                result=self.run_code(challenge(*args))
                self.assertNotIn('independent_examples',result)
                self.assertFalse(outputs(self.client.requests[2]).get('call_2',{}).get('ok',True))
                self.assertTrue(result['verified'])

    def test_blind_cases_are_unavailable_as_ordinary_tool_calls(self):
        ws=Workspace(self.root)
        client=Script([challenge(PREDICTION)],'Done')
        out=solve(ws,TASK,client=client,limit=2,execute=True)
        self.assertFalse(outputs(client.requests[1])['call_2']['ok'])
        self.assertFalse(out['verified'])

    def test_prediction_fields_are_separate_literals_and_calls(self):
        for expr in ('merge(1,2) == 42 #', 'assert merge(1,2)', '>>> merge(1,2)'):
            with self.subTest(expr=expr):
                result = self.run_code(challenge(dict(call=expr, expected='3')))
                self.assertNotIn('independent_examples', result)
                self.assertFalse(outputs(self.client.requests[2])['call_2']['ok'])

    def test_an_unchecked_change_invalidates_the_previous_observations(self):
        r=self.run_code(challenge(PREDICTION),[edit(3,'values.py',GOOD)],'Unverified')
        self.assertEqual(r['calls'],5)
        self.assertNotIn('independent_examples',r)
        self.assertFalse(r['verified'])

    def test_explicit_examples_keep_an_independent_generalization_probe(self):
        task = TASK + '\n>>> merge((1,), (2,))\n((1,), (2,))'
        result = self.run_code(challenge(PREDICTION), task=task)
        first, caller, review = self.client.requests
        self.assertNotIn('examples', [t['name'] for t in first['tools']])
        self.assertEqual([t['name'] for t in caller['tools']], ['examples'])
        self.assertEqual(caller['input'][-1]['content'], task)
        self.assertNotIn(CODE, str(caller))
        self.assertNotIn('len(merge', str(caller))
        self.assertEqual(result['public_examples'], dict(passed=1, total=1, mismatches=[]))
        self.assertEqual(result['independent_examples']['passed'], 0)
        self.assertEqual(outputs(review)['call_2']['mismatches'][0]['actual'], '((1, 2), (3,))')
        self.assertTrue(result['verified'])  # A predicted answer is advisory, not a user assertion.

    def test_explicit_examples_for_a_custom_return_keep_the_observation_route(self):
        task = TASK.replace('merge(a, b):', 'merge(a, b) -> Combined:') + '\n>>> merge((1,), (2,))\n((1,), (2,))'
        source = 'Combined = tuple\ndef merge(a, b) -> Combined: return (a, b)'
        probe = call(2, 'observe', code='from values import merge\nprint(merge((7,8), (9,)))')
        result = self.run_code(probe, task=task, source=source)
        _, caller, review = self.client.requests
        self.assertEqual([t['name'] for t in caller['tools']], ['observe'])
        self.assertNotIn(source, str(caller))
        self.assertIn('((7, 8), (9,))', outputs(review)['call_2']['output'])
        self.assertEqual(result['public_examples']['passed'], 1)
        self.assertNotIn('independent_examples', result)
        self.assertTrue(result['verified'])

    def test_short_plain_return_still_needs_shape_review_when_not_annotated(self):
        task=TASK
        check='from values import merge\nassert merge(2, 5)==(2,5)\nassert merge(1, 4)==(1,4)'
        client=Script([edit(1,'values.py',CODE,check=check)], [challenge(PREDICTION)],'Done')
        res=solve(Workspace(self.root),task,client=client,limit=7,execute=True)
        self.assertIn('independent_examples',res)
        self.assertEqual(res['independent_examples']['passed'],0)
