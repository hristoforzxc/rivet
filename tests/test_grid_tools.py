"""Fit one general transformation to a user-supplied collection of labeled grids."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rivet.agent import solve
from rivet.provider import Failure
from rivet.workspace import Workspace
from test_agent import Script, call, edit, outputs


TASK = ('Read pairs.json, infer a grid transformation from train input/output pairs. '
        'Write result.json as a JSON array of predicted output grids for the test inputs in order.')
SAMPLE = {'train': [dict(input=[[0,2],[1,1]], output=[[2,0],[1,1]]),
                    dict(input=[[1,3,2]], output=[[2,3,1]])],
          'test': [dict(input=[[7,0,1]]),dict(input=[[9],[5]])]}
RIGHT = 'def transform(grid): return [row[::-1] for row in grid]'
WRONG = 'def transform(grid): return grid'


def fit(number, code, path='result.json'):
    return call(number, 'transform', code=code, path=path)


class GridTools(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.seed(SAMPLE)

    def seed(self, data, name='pairs.json'):
        (self.root/name).write_text(json.dumps(data), encoding='utf-8')
        self.ws = Workspace(self.root)

    def ask(self, *turns, task=TASK, execute=True):
        self.script = Script(*turns)
        self.events = []
        return solve(self.ws, task, client=self.script, execute=execute, limit=len(turns),emit=self.events.append)

    def test_exact_fit_serializes_all_test_inputs_without_workspace_pollution(self):
        code = 'open("junk.txt","w").write("junk")\n' + RIGHT
        r = self.ask([fit(1,code)], 'result.json')
        self.assertIn('transform', {t['name'] for t in self.script.requests[0]['tools']})
        self.assertTrue(r['verified'], r)
        self.assertEqual(r['grid_fit']['exact'], 2)
        self.assertEqual(r['grid_fit']['total'], 2)
        self.assertEqual(json.loads(self.ws.read('result.json')), [[[1,0,7]],[[9],[5]]])
        self.assertEqual(self.ws.files(), ['pairs.json','result.json'])
        self.assertEqual([p.name for p in self.root.iterdir()], ['pairs.json'])
        self.assertNotIn('[[[1,0,7]]', str(outputs(self.script.requests[-1])))

    def test_failed_fit_returns_shape_and_coordinates_and_does_not_verify(self):
        result = self.ask([fit(1, WRONG)], 'Done')
        observed = outputs(self.script.requests[1])['call_1']
        self.assertEqual(observed.get('exact'),0)
        self.assertEqual(observed['mismatches'][0]['cells'][0],[0,0,0,2])
        self.assertFalse(result['verified'])
        self.assertEqual(result['verification'],'failed')
        self.assertTrue(self.ws.staged('result.json'))

    def test_exception_identifies_query_separately_and_preserves_training_diagnostics(self):
        bad = ('def transform(g):\n    if 9 in g[0]: raise ValueError("private diagnostic")\n'
               '    return [r[::-1] for r in g]')
        result = self.ask([fit(1, bad)], 'Done')
        error = outputs(self.script.requests[1])['call_1']['error']
        self.assertIn('test[1]', error)
        self.assertIn('ValueError', error)
        self.assertIn('2/2', error)
        self.assertNotIn('private diagnostic', error)
        self.assertFalse(self.ws.changes())
        self.assertFalse(result['verified'])

    def test_invalid_cells_identify_training_sample_without_counting_bool_as_one(self):
        code = 'def transform(g): return [[True, True, True]] if len(g)==1 else [r[::-1] for r in g]'
        self.ask([fit(1, code)], 'Done')
        error = outputs(self.script.requests[1])['call_1']['error']
        self.assertIn('train[1]', error)
        self.assertIn('test[0]', error)
        self.assertIn('1/2', error)
        self.assertFalse(self.ws.changes())

    def test_widespread_mismatch_summary_covers_beyond_first_eight_errors(self):
        from rivet.grids import _rank
        rank, report = _rank([[[0] * 9, [3] * 9]], [[[2] * 9, [3] * 8 + [1]]])
        self.assertEqual(rank, (0, 0, -10))
        mismatch = report['mismatches'][0]
        self.assertEqual(mismatch.get('bounds_rc_inclusive'), [0, 0, 1, 8])
        self.assertEqual(mismatch.get('actual_to_expected'), {'0->2': 9, '3->1': 1})
        self.assertEqual(len(mismatch['cells']), 8)

    def test_prior_working_model_is_retained_after_inferior_proposal(self):
        result = self.ask([fit(1,RIGHT)], [fit(2,WRONG)], 'result.json')
        self.assertTrue(result['verified'])
        self.assertEqual(json.loads(self.ws.read('result.json'))[0], [[1,0,7]])
        self.assertFalse(outputs(self.script.requests[2])['call_2']['selected'])
        self.assertEqual(result['grid_fit']['exact'],2)

    def test_unscored_generation_cannot_replace_an_exact_fit_even_without_a_retry(self):
        result = self.ask([fit(1, RIGHT)], [call(2, 'generate', path='result.json',
                          code="open('result.json','w').write('[]')", check=None)], 'Done')
        self.assertTrue(result['verified'], result)
        self.assertEqual(result['grid_fit']['exact'], 2)
        self.assertEqual(json.loads(self.ws.read('result.json')), [[[1,0,7]], [[9],[5]]])
        self.assertNotIn('failed_outputs', result)
        rejected = outputs(self.script.requests[-1])['call_2']
        self.assertFalse(rejected['ok'])
        self.assertIn('transform', rejected['error'])

    def test_unscored_generation_cannot_replace_a_partial_fit_or_run_its_own_check(self):
        with patch.object(self.ws, 'check', wraps=self.ws.check) as execute:
            result = self.ask([fit(1, WRONG)], [call(2, 'generate', path='result.json',
                              code="open('result.json','w').write('[[[5]],[[0]]]')", check='assert True')], 'Done')
        self.assertFalse(result['verified'])
        self.assertEqual(result['grid_fit']['exact'], 0)
        self.assertEqual(json.loads(self.ws.read('result.json')), [[[7,0,1]], [[9],[5]]])
        self.assertEqual(execute.call_count, 1)
        self.assertNotIn('failed_outputs', result)

    def test_rejected_generation_does_not_block_a_better_transform_in_the_same_batch(self):
        result = self.ask([fit(1, WRONG), call(2, 'generate', path='result.json', code='pass', check=None),
                           fit(3, RIGHT)], 'Done')
        self.assertTrue(result['verified'], result)
        self.assertEqual(result['grid_fit']['exact'], 2)
        replies = outputs(self.script.requests[-1])
        self.assertFalse(replies['call_2']['ok'])
        self.assertTrue(replies['call_3']['selected'])

    def test_broken_follow_up_calls_do_not_poison_a_scored_output(self):
        for proposal in (call(2, 'generate', path='result.json'), fit(2, 'raise RuntimeError()'),
                         call(2, 'transform', path='result.json')):
            with self.subTest(proposal=proposal):
                self.ws = Workspace(self.root)
                result = self.ask([fit(1, RIGHT)], [proposal], 'Done')
                self.assertFalse(outputs(self.script.requests[-1])['call_2']['ok'])
                self.assertTrue(result['verified'], result)
                self.assertNotIn('failed_outputs', result)
                self.assertEqual(json.loads(self.ws.read('result.json')), [[[1,0,7]], [[9],[5]]])

    def test_incomplete_transform_needs_a_real_retry_even_after_a_passing_check(self):
        for proposal in (call(1, 'transform', path='result.json'), dict(fit(1, RIGHT), arguments='{')):
            with self.subTest(proposal=proposal):
                self.ws = Workspace(self.root)
                result = self.ask([proposal], [call(2, 'check', code='assert True')], 'Done')
                self.assertEqual(result['checks']['passed'], 1)
                self.assertFalse(result['verified'], result)
                self.assertEqual(result['failed_outputs'], ['result.json'])
                self.assertFalse(self.ws.staged('result.json'))
        result = self.ask([call(1, 'transform', path='result.json')], [fit(2, RIGHT)], 'Done')
        self.assertTrue(result['verified'])
        self.assertNotIn('failed_outputs', result)

    def test_incomplete_function_item_cannot_run_even_with_well_formed_arguments(self):
        for status in ('incomplete', 'in_progress'):
            with self.subTest(status=status):
                self.ws = Workspace(self.root)
                with patch.object(self.ws, 'check', wraps=self.ws.check) as execute:
                    with self.assertRaises(Failure) as error:
                        self.ask([fit(1, RIGHT)], [dict(edit(2, 'result.json', '[]'), status=status)], 'Done')
                self.assertEqual(error.exception.reason, 'invalid_function_call')
                self.assertEqual(execute.call_count, 1)
                self.assertEqual(json.loads(self.ws.read('result.json')), [[[1,0,7]], [[9],[5]]])

    def test_a_passing_check_alone_is_not_evidence_of_a_training_match(self):
        for proposal in (call(1, 'check', code='assert True'),
                         call(1, 'generate', path='result.json', code="open('result.json','w').write('[]')",
                              check='assert True')):
            with self.subTest(proposal=proposal):
                self.ws = Workspace(self.root)
                result = self.ask([proposal], 'Done')
                self.assertEqual(result['checks']['passed'], 1)
                self.assertFalse(result['verified'])
                self.assertNotIn('grid_fit', result)

    def test_manual_correction_invalidates_scoring_until_a_new_transform(self):
        result = self.ask([fit(1, WRONG)], [edit(2, 'result.json', '[[[5]],[[0]]]', check='assert True')], 'Done')
        self.assertEqual(self.ws.read('result.json'), '[[[5]],[[0]]]')
        self.assertFalse(result['verified'])
        self.assertEqual(result['verification'], 'stale')
        self.assertNotIn('grid_fit', result)
        self.ws = Workspace(self.root)
        result = self.ask([fit(1, RIGHT)], [edit(2, 'result.json', '[]')], [fit(3, RIGHT)], 'Done')
        self.assertTrue(result['verified'])
        self.assertEqual(json.loads(self.ws.read('result.json')), [[[1,0,7]], [[9],[5]]])

    def test_external_source_change_invalidates_fit_without_acknowledging_disk_edits(self):
        def change_source(_):
            (self.root/'pairs.json').write_text('{}', encoding='utf-8')
            return 'Done'

        result = self.ask([fit(1, RIGHT)], change_source)
        self.assertFalse(result['verified'])
        self.assertEqual(result['verification'], 'stale')
        self.assertNotIn('grid_fit', result)
        with self.assertRaisesRegex(ValueError, 'changed since read'):
            self.ws.write('pairs.json', '[]')

    def test_external_draft_replacement_or_new_disk_file_invalidates_fit(self):
        for disk in (False, True):
            def change_answer(_):
                if disk:
                    (self.root/'result.json').write_text('[]', encoding='utf-8')
                else:
                    self.ws.write('result.json', '[]')
                return 'Done'

            with self.subTest(disk=disk):
                self.ws = Workspace(self.root)
                result = self.ask([fit(1, RIGHT)], change_answer)
                self.assertFalse(result['verified'])
                self.assertEqual(result['verification'], 'stale')
                self.assertNotIn('grid_fit', result)

    def test_first_bad_fit_cannot_block_improvement_after_early_answer(self):
        out = self.ask([fit(1,WRONG)], 'Initial', [fit(2,RIGHT)], 'result.json')
        self.assertEqual(out['calls'],4)
        self.assertTrue(out['verified'])
        self.assertEqual(out.get('grid_fit',{}).get('exact'),2)

    def test_incorrect_shape_then_smaller_cell_error_can_be_replaced(self):
        out = self.ask([fit(1,'def transform(g): return [[0]]')], [fit(2,WRONG)], 'Done')
        second = outputs(self.script.requests[-1])['call_2']
        self.assertTrue(second.get('selected'))
        self.assertFalse(out['verified'])
        self.assertEqual(json.loads(self.ws.read('result.json'))[0], [[7,0,1]])
        self.assertEqual(outputs(self.script.requests[1])['call_1']['mismatches'][0]['got'], [1,1])

    def test_malformed_grid_side_effects_or_absent_function_cannot_stage(self):
        for code in ('def transform(g): return [[True]]','def transform(g): return [[1.0]]',
                     'def transform(g): return [[3],[1,2]]','def transform(g): return []',
                     'def transform(g): return [[-1]]','def transform(g): return [[10]]',
                     'raise SystemExit(0)', 'open("result.json","w").write("[]")',
                     'def transform(g): raise RuntimeError("failure")', 'def transform(g): return [[1]*31]'):
            with self.subTest(code=code):
                self.ws=Workspace(self.root)
                result=self.ask([fit(1,code)], 'Done')
                self.assertFalse(result['verified'])
                self.assertEqual(self.ws.changes(), [])
                self.assertFalse(outputs(self.script.requests[-1])['call_1']['ok'])
                self.assertEqual(result.get('failed_outputs'), ['result.json'])

    def test_change_to_source_or_answer_invalidates_the_fit(self):
        for path in ('pairs.json', 'result.json'):
            self.ws=Workspace(self.root)
            result=self.ask([fit(1,RIGHT)], [edit(2,path,'[]')], 'Done')
            self.assertNotIn('grid_fit',result)
            self.assertFalse(result['verified'])

    def test_disallow_unrelated_writes_and_ineligible_or_ambiguous_input(self):
        for task, execution in ((TASK,False),('Explain pairs.json.',True),('Do not write result.json. '+TASK,True),
                                ('Do not run code. '+TASK,True), ('Write result.json with statistics.',True)):
            result=self.ask([fit(1,RIGHT)], 'Done', task=task, execute=execution)
            self.assertNotIn('transform',{t['name'] for t in self.script.requests[0]['tools']})
            self.assertEqual(self.ws.changes(), [])
        self.ask([fit(1,RIGHT,'wrong.json')],'Done')
        self.assertEqual(self.ws.changes(), [])
        self.seed(dict(SAMPLE,test=[dict(input=[[0]],output=[[5]])]))
        self.ask([fit(1,RIGHT)], 'Done')
        self.assertNotIn('transform',{t['name'] for t in self.script.requests[0]['tools']})
        self.assertFalse(self.ws.staged('result.json'))

    def test_lossless_compact_view_keeps_original_file_and_query_offsets(self):
        large=[[i%10 for i in range(30)] for _ in range(30)]
        data={'train':[{'input': large,'output':large} for _ in range(4)],'test':[{'input':large}]}
        self.seed(data)
        result=self.ask([call(1, 'read', path='pairs.json',offset=100)],'Done')
        text=self.script.requests[0]['input'][0]['content']
        self.assertIn('012345678901234567890123456789',text)
        self.assertLess(len(text),11500)
        self.assertNotIn('pairs.json',json.loads(text.split('\n',1)[1])['contents'])
        self.assertEqual(outputs(self.script.requests[-1])['call_1']['text'],json.dumps(data)[100:16100])
        self.assertFalse(result['verified'])

    def test_prediction_must_be_within_scope_of_current_task(self):
        self.seed(SAMPLE,'other.json')
        result=self.ask([fit(1,RIGHT)],'Done',task=TASK.replace('Read pairs.json, ',''))
        self.assertNotIn('transform',{t['name'] for t in self.script.requests[0]['tools']})
        self.assertFalse(result['verified'])

    def test_independent_coverage_cannot_be_erased_by_a_grid_fit(self):
        res=self.ask([call(1,'check',code='assert False')],[fit(2,RIGHT)],'Done')
        self.assertFalse(res['verified'])
        self.assertEqual(res.get('grid_fit',{}).get('exact'),2)

    def test_multiple_proposals_in_one_turn_only_publish_best_fit(self):
        res=self.ask([fit(1, 'def transform(g): return [[8]]'),fit(2,RIGHT),fit(3,WRONG)],'Done')
        self.assertTrue(res['verified'])
        self.assertEqual(res.get('grid_fit',{}).get('exact'),2)
        self.assertEqual(json.loads(self.ws.read('result.json'))[0],[[1,0,7]])
        self.assertEqual(len(outputs(self.script.requests[1])),3)
