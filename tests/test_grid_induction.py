"""Independent transformations, projection order, invalidation and scope boundaries."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rivet import grid_rules as rules
from rivet import grids
from rivet.agent import solve
from rivet.workspace import Workspace
from test_agent import Script, call, outputs
from test_grid_tools import TASK, SAMPLE, WRONG, fit
from test_grid_search import problem, grid


class ExtraRules(unittest.TestCase):
    def test_periodic_infill_uses_both_axes_and_keeps_query_order(self):
        data = problem([('123123/456456/129923/459956/123123/456456', '31/64')],
                       ['999212/343434/565656/121212/343434/565656',
                        '678678/123123/999678/123123/678678/123123'])
        from rivet.grid_search import search
        results = search(data, extra_rules=rules.rules(data['train']), timeout_ms=1000)
        self.assertIn([[[1, 2, 1]], [[6, 7, 8]]], [r['predictions'] for r in results['candidates']])

    def test_periodic_rule_fills_irregular_mask_without_copying_training_colors(self):
        # 0 is the only hidden color. Different images need different tiles.
        data = problem([('123123/450456/120103/456456/123123/456456',
                         '123123/456456/123123/456456/123123/456456')],
                       ['871871/690695/070871/695695/871871/695695'])
        query = data['test'][0]['input']
        proposals = [fn(query) for name, fn in rules.rules(data['train']) if 'periodic tile' in name]
        self.assertIn(grid('871871/695695/871871/695695/871871/695695'), proposals)

    def test_periodic_rule_abstains_on_unknown_phase_or_contradiction(self):
        train = problem([('123123/450456/120103/456456/123123/456456',
                          '123123/456456/123123/456456/123123/456456')], [])['train']
        proposals = [fn for name, fn in rules.rules(train) if 'periodic tile' in name]
        self.assertTrue(proposals)
        for fn in proposals:
            self.assertIsNone(fn(grid('012012/345345/012012/345345')))
            self.assertIsNone(fn(grid('123456/715610/133746/432516')))

    def test_clipped_mirrors_recover_from_transposed_outer_blocks(self):
        # The two diagonal blocks are asymmetric. The remaining two are
        # transposes. A crop removes the mirror of the first column.
        tile = grid('113123/425456/275781/147243/258376/361157')
        doubled = [row + row[-1:0:-1] for row in tile + tile[-1:0:-1]]
        original = copy.deepcopy(doubled)
        for r in range(5, 8):
            doubled[r][:2] = [9, 9]
        self.assertEqual(rules._restore(doubled, color=9, crop=True), grid('36/36/25'))
        self.assertEqual(rules._restore(doubled, color=9, crop=False), original)
        rotated = [row[::-1] for row in doubled[::-1]]
        self.assertEqual(rules._restore(rotated, color=9, crop=True), grid('52/63/63'))

    def test_contradictory_transposed_blocks_are_not_used_to_fill_holes(self):
        tile = grid('113123/425456/275781/147243/258376/361157')
        tile[3][1] = 8
        data = [row + row[-1:0:-1] for row in tile + tile[-1:0:-1]]
        data[5][0] = data[6][0] = 9
        self.assertIsNone(rules._restore(data, color=9, crop=True))

    def test_mask_reflection_does_not_fabricate_an_unseen_region(self):
        g = grid('123321/459954/799997/788887/456654/123321')
        empty = grid('123321/459954/789987/789987/459954/123321')
        self.assertIsNone(rules._restore(empty,color=9,crop=True))
        data = grid('123321/456654/780087/789987/456654/123321')
        self.assertEqual(rules._restore(data,color=0,crop=True),[[9,9]])
        self.assertIsNone(rules._restore(g,color=9,crop=False))

    def test_seeded_layers_can_include_zero_and_untouched_regions(self):
        a = grid('21111711/10111711/11111711/11111711/11111711')
        self.assertEqual(rules._layers(a,degree=8,separator=7),
                         grid('22222711/20002711/20202711/20002711/22222711'))
        self.assertIsNone(rules._layers(grid('101/003/000'),degree=4,separator=None))

    def test_labeled_marker_stops_only_aligned_progressions(self):
        a = grid('006000808/000000055/000004000/000000000')
        self.assertIsNone(rules._series(a,endpoint='aligned'))
        b = grid('006000808/000300055/000000000/000000000')
        self.assertEqual(rules._series(b,endpoint='aligned'),grid('006060606/000333333/000000000/000000000'))

    def test_motif_finds_embedded_shapes_and_handles_overlap(self):
        example = problem([('02200/00200','03300/00300')],['2222/2222'])
        proposals = list(rules._motifs(example['train']))
        self.assertEqual(len(proposals),2)
        self.assertEqual(proposals[0][1](grid('2222/2222')),grid('3333/2333'))
        self.assertEqual(proposals[1][1](grid('2222/2222')),grid('3333/2323'))
        self.assertEqual(list(rules._motifs([dict(input=[[2,2]],output=[[4,5]])])),[])

    def test_repair_interior_of_vertical_frame_and_preserve_surroundings(self):
        g = grid('77770/71270/72170/72270/72170/71270/72170/77770')
        self.assertEqual(rules._tile_repair(g,wall=7,axis='longest'),
                         grid('77770/71270/72170/71270/72170/71270/72170/77770'))

    def test_periodic_frames_follow_changed_border_color_and_orientation(self):
        from rivet.grid_search import search
        source = '000000000000/077777777770/071212111270/077777777770/000000000000'
        target = '000000000000/077777777770/071212121270/077777777770/000000000000'
        query = '33333/35553/35753/35453/35753/35453/35453/35453/35753/35453/35553/33333'
        goal = '33333/35553/35753/35453/35753/35453/35753/35453/35753/35453/35553/33333'
        data = problem([(source, target)], [query])
        candidates = search(data, timeout_ms=1000, extra_rules=rules.rules(data['train']))['candidates']
        repairs = [c['predictions'] for c in candidates if 'repair repeating' in c['rule']]
        self.assertEqual(repairs, [[grid(goal)]])

    def test_fixed_border_rule_abstains_without_a_rectangular_interior(self):
        self.assertIsNone(rules._tile_repair(grid('70000/00070/00070/00000'), wall=7, axis='longest'))

    def test_symbol_program_infers_lengths_and_uses_unseen_order(self):
        train = problem([('101030705000/000000700000/000000700000/000000700000',
                          '05000/01100/00110/00033')],[])
        # All markers in the program are one-cell glyphs, separated by gaps.
        sample=grid('301010705000/000000700000/000000700000/000000700000')
        options = [rule(sample) for _,rule in rules._draw_rules(train['train'])]
        self.assertIn(grid('05000/03300/00110/00011'),options)
        self.assertFalse(list(rules._draw_rules([dict(input=sample,output=[[1]])])))

    def test_beam_changes_color_at_mirror_and_stays_in_bounds(self):
        a=grid('0400000/4400000/0000000/0000000/0008000/0000000')
        self.assertEqual(rules._rays(a,recolor=True),
                         grid('0400008/4400080/0040800/0008000/0008000/0000000'))
        self.assertEqual(rules._rays(a,recolor=False),
                         grid('0400004/4400040/0040400/0004000/0008000/0000000'))
        self.assertIsNone(rules._rays(grid('010/000/200'),recolor=True))


class ChoiceIntegration(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.ws = Workspace(self.root)
        self.file = self.root/'pairs.json'
        self.file.write_text(json.dumps(SAMPLE), encoding='utf-8')

    def ask(self, *turns, task=TASK, execute=True):
        self.client = Script(*turns)
        return solve(self.ws,task,execute=execute,client=self.client,limit=len(turns))

    def test_select_action_is_explicit_and_independent_checks_still_count(self):
        result = self.ask([call(1,'choose_rule',index=0)], [fit(2,WRONG)], 'Done')
        initial = json.loads(self.client.requests[0]['input'][0]['content'].split('\n',1)[1])
        info=initial['grid_search']
        self.assertIn(info['status'],('ambiguous','unique'))
        self.assertNotIn('predictions',json.dumps(info))
        self.assertEqual(result['grid_fit']['exact'],len(SAMPLE['train']))
        self.assertTrue(result['verified'])
        self.assertEqual(json.loads(self.ws.read('result.json')),[[[1,0,7]],[[9],[5]]])
        self.assertFalse(outputs(self.client.requests[-1])['call_2']['selected'])
        self.assertEqual(len(list(self.root.iterdir())),1)

    def test_staging_is_not_automatic_and_missing_or_wrong_index_cannot_write(self):
        for proposal in [False,True,-1,42,'0',None]:
            with self.subTest(index=proposal):
                result = self.ask([call(1,'choose_rule',index=proposal)],'Done')
                self.assertFalse(result['verified'])
                self.assertFalse(self.ws.changes())
        self.assertFalse(self.ask('No edit')['verified'])
        self.assertFalse(self.ws.changes())

    def test_no_search_when_execution_excluded_or_test_is_labeled(self):
        with patch('rivet.grid_search.search',side_effect=AssertionError('unexpected search')):
            self.ask('OK',task='Do not run code. '+TASK)
            self.ask('OK',execute=False)
            self.file.write_text(json.dumps(dict(SAMPLE,test=[dict(input=[[1]],output=[[2]])])))
            self.ask('OK')
        self.assertFalse(self.ws.changes())

    def test_choice_never_overwrites_a_changed_input_or_external_output(self):
        for path in ('result.json','pairs.json'):
            file=self.root/path
            def change(_):
                file.write_text('[]')
                return [call(1,'choose_rule',index=0)]
            result=self.ask(change,'Done')
            self.assertFalse(result['verified'])
            self.assertFalse(self.ws.changes())
            self.assertEqual(file.read_text(),'[]')
            if path=='result.json':
                file.unlink()

    def test_failed_check_is_not_masked_by_a_suggestion(self):
        result=self.ask([call(1,'check',code='assert False')],[call(2,'choose_rule',index=0)],'Done')
        self.assertFalse(result['verified'])
        self.assertEqual(result['grid_fit']['exact'],2)

    def test_multiple_predictions_emit_only_a_bounded_preview(self):
        p = grids.detect(self.ws,TASK,('result.json',))
        p.propose(1000)
        info=p.suggestions()
        self.assertEqual(info['status'],'ambiguous')
        self.assertLessEqual(len(info['candidates']),4)
        self.assertTrue(info['candidates'][1]['diff_test_rc_first_this'])
        self.assertNotIn('predictions',json.dumps(info))

    def test_unresolved_grid_includes_measured_object_geometry_with_bounded_size(self):
        g = grid('000000/044001/040000/000000/000111')
        # Contradictory examples prevent any exact transform from being selected.
        data = {'train': [dict(input=g, output=[[1]]), dict(input=g, output=[[2]])],
                'test': [dict(input=g)]}
        self.file.write_text(json.dumps(data))
        self.ask('No change')
        initial = json.loads(self.client.requests[0]['input'][0]['content'].split('\n',1)[1])
        facts = initial.get('grid_facts', {})
        self.assertIn('test[0]', facts)
        info = facts['test[0]']
        self.assertEqual(info['shape'], [5,6])
        self.assertEqual(info['counts'], {'0': 23, '1': 4, '4': 3})
        self.assertEqual(info['objects4'], [[4, 3, 1, 1, 2, 2], [1, 1, 1, 5, 1, 5], [1, 3, 4, 3, 4, 5]])
        self.assertFalse(self.ws.changes())
        self.assertNotIn('output', str(info))

    def test_facts_do_not_repeat_large_digit_rows_or_exceed_budget(self):
        g = [[(r + c) % 9 for c in range(20)] for r in range(20)]
        data = dict(train=[dict(input=g, output=[[i % 9]]) for i in range(16)],
                    test=[dict(input=g) for _ in range(16)])
        self.file.write_text(json.dumps(data))
        self.ask('No changes')
        snapshot = json.loads(self.client.requests[0]['input'][0]['content'].split('\n',1)[1])
        self.assertTrue(snapshot.get('grid_facts'))
        self.assertLessEqual(len(json.dumps(snapshot['grid_facts'],separators=(',',':'))), 2900)
        self.assertNotIn('objects4', snapshot['grid_facts']['train[0].input'])
