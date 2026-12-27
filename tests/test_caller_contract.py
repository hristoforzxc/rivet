"""Checks of independent call binding, comparison quality and the short review route."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rivet import evidence
from rivet.agent import _requested_api, solve
from rivet.workspace import Workspace
from test_agent import Script, call, edit, outputs

TASK = ('Create amount.py. Implement the function.\ndef total(price, fee=1):\n'
        'Return price plus fee.')
SOURCE = 'def total(price, fee=1): return price + fee'
CHECK = ('from amount import total\nassert total(10) == 11\n'
         'assert total(price=10, fee=3) == 13\nassert 9 == total(6, 3)')


class CallerContract(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.ws = Workspace(self.path)

    def review(self, source=SOURCE, check=CHECK, task=TASK, probe='SKIP'):
        self.client = Script([edit(1,'amount.py',source,check=check)],probe,'Done')
        events = []
        result = solve(self.ws,task,client=self.client,limit=8,execute=True,emit=events.append)
        self.events = [e['kind'] for e in events]
        return result

    def test_independent_numeric_boundaries_allow_inline_review(self):
        result = self.review(probe='Done')
        self.assertTrue(result['verified'])
        self.assertEqual(result['calls'],2)
        self.assertIn('direct_review', self.events)
        self.assertNotIn('consumer', self.events)
        self.assertIn('edit',[t['name'] for t in self.client.requests[-1]['tools']])

    def test_coupled_scalars_or_sequence_inputs_still_get_distinct_caller(self):
        for cases in [('total(1,2)==3','total(2,3)==5','total(3,4)==7'),
                      ('total(1,2)==3','total(2,2)==4','total(2,2)==4'),
                      ('total([1],[2])==[1,2]','total([1],[3])==[1,3]','total([2],[3])==[2,3]'),
                      ('total(1,2)==3','total(2,3)==5','total(3,4)==7','total(4,5)==9')]:
            self.ws = Workspace(self.path)
            with self.subTest(cases=cases):
                result = self.review(check='from amount import total\nassert '+'\nassert '.join(cases))
                self.assertTrue(result['verified'])
                self.assertIn('consumer', self.events)

    def test_independent_keyword_only_operands_and_aliases(self):
        task = TASK.replace('price, fee', 'price, /, *, fee')
        source = SOURCE.replace('price, fee', 'price, /, *, fee')
        checks = ('import amount as a\nfrom amount import total as add\n'
                  'assert 11 == a.total(10)\nassert add(10, fee=3) == 13\nassert a.total(6, fee=3) == 9')
        result = self.review(source, checks, task, probe='Done')
        self.assertEqual((result['verified'], result['calls']), (True, 2))
        self.assertIn('direct_review', self.events)

    def test_inputs_alone_are_not_evidence_of_effect(self):
        checks = ('from amount import total\nassert total(10) == 10\n'
                  'assert total(10,3)==10\nassert total(6,3)==6')
        result = self.review(SOURCE.replace('price + fee', 'price + fee - fee'), checks)
        self.assertTrue(result['verified'])
        self.assertIn('consumer', self.events)

    def test_numeric_probes_cannot_dismiss_collection_contract_or_side_effects(self):
        for task, source in [(TASK.replace('price plus fee','a list of prices plus fees'),SOURCE),
                             (TASK.replace('price, fee','price: list, fee'),SOURCE),
                             (TASK, SOURCE.replace('price + fee', 'abs(price) + fee')),
                             (TASK, SOURCE.replace('price + fee', 'price + fee + int(False)'))]:
            with self.subTest(task=task, source=source):
                self.ws = Workspace(self.path)
                result = self.review(source=source, task=task)
                self.assertTrue(result['verified'])
                self.assertIn('consumer', self.events)

    def test_boolean_inputs_are_not_plain_arithmetic_evidence(self):
        checks = CHECK.replace('total(10)', 'total(10, True)')
        result = self.review(check=checks)
        self.assertTrue(result['verified'])
        self.assertIn('consumer', self.events)

    def test_three_arguments_need_three_separate_contrasts(self):
        task = TASK.replace('fee=1','fee=1, tax=2').replace('plus fee', 'plus fee and tax')
        source = SOURCE.replace('fee=1','fee=1, tax=2') + ' + tax'
        checks = ('from amount import total\nassert total(1)==4\nassert total(2)==5\n'
                  'assert total(2, 5)==9\nassert total(4, 7, 2)==13')
        for suffix, route in [('', 'consumer'), ('\nassert total(2,5,tax=-1)==6','direct_review')]:
            with self.subTest(route=route):
                self.ws = Workspace(self.path)
                result = self.review(source, checks+suffix, task)
                self.assertTrue(result['verified'])
                self.assertIn(route, self.events)

    def test_prediction_with_wrong_call_shape_never_invokes_candidate(self):
        proposal = [call(2,'examples',reason='wrong declaration',
                         cases=[dict(call='total(1, unknown=3)',expected='4')])]
        with patch.object(self.ws,'check',wraps=self.ws.check) as run:
            result = self.review(check='from amount import total\nassert total(1)==2', probe=proposal)
            self.assertTrue(result['verified'])
            self.assertNotIn('independent_examples',result)
            self.assertEqual(run.call_count,1)
            self.assertFalse(outputs(self.client.requests[-1])['call_2']['ok'])

    def test_predictor_deduplicates_equivalent_calls_and_excludes_contradictions(self):
        user = evidence.target(TASK,_requested_api(self.ws,TASK))
        rows = [dict(call='total(7)',expected='8'), dict(call='total(price=7,fee=1)',expected='8'),
                dict(call='total(2,3)',expected='5')]
        self.assertEqual(len(evidence.predictions(user,rows).cases),2)
        rows[0]['expected']='9'
        self.assertEqual(evidence.predictions(user,rows).cases,(((2,3),{},5),))
        with self.assertRaises(ValueError):
            evidence.predictions(user,rows[:2])

    def test_binding_never_resolves_annotations_or_nonliteral_default(self):
        task = TASK.replace('price, fee=1','price: unknown(), /, *, fee=other()')
        subject = evidence.target(task, _requested_api(self.ws,task))
        rows = [dict(call='total(4)',expected='4'),dict(call='total(4, fee=3)',expected='7')]
        self.assertEqual(len(evidence.predictions(subject, rows).cases),2)
        for expr in ('total(4,3)','total(price=4)','total(4, fee=3, fee=5)'):
            with self.assertRaises(ValueError):
                evidence.predictions(subject, [dict(call=expr,expected='4')])

    def test_ignores_misleading_check_after_rebinding(self):
        check='from amount import total\ntotal = lambda *a,**kw: 3\n'+ 'assert total(1)==3\n'*4
        result=self.review(check=check)
        self.assertTrue(result['verified'])
        self.assertIn('consumer',self.events)

    def test_labeled_examples_and_standalone_asserts_with_markdown(self):
        request=TASK+'\nExample: total(3, 5) == 8\nПример: total(4) -> 5\n1. total(8, 0) → 8\n'
        request+='- `total(1, 4) == 5`\nFor total(2, 3) == 5\nassert total(9) == 10\n'
        cases=evidence.collect(request, _requested_api(self.ws,request)).cases
        self.assertEqual([expected for _,_,expected in cases], [8,5,8,5,5,10])

    def test_labels_do_not_admit_unrelated_text(self):
        for example in ['counterexample: total(2,3) == 9','not for total(1) == 5',
                        '1. total(3) returns action()', 'Example: total(x) -> 1',
                        '1. total(2,3) == 5; fake()', 'Example: total(3) == 4 except sometimes']:
            with self.subTest(example=example):
                task=TASK+'\n'+example
                self.assertIsNone(evidence.collect(task,_requested_api(self.ws,task)))
