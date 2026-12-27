"""Measured evidence and revision of a staged, partially successful rule."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rivet import grids
from rivet.agent import solve
from rivet.workspace import Workspace
from test_agent import Script, call, edit, outputs
from test_grid_search import grid, problem
from test_grid_tools import TASK, SAMPLE, WRONG, RIGHT, fit


class PairFacts(unittest.TestCase):
    def test_distinguish_translation_from_change_in_mass_and_disappearing_colors(self):
        data = problem([('11002/10004/00500', '00000/01120/01003')], ['120/000/000'])
        original = deepcopy(data)
        facts = grids._facts(data)
        self.assertEqual(data, original)
        delta = facts['train[0].delta']
        self.assertEqual(delta['move_color_dr_dc'], [[1,1,1], [2,1,-1]])
        self.assertEqual(delta['introduced'], [3])
        self.assertEqual(delta['removed'], [4,5])
        self.assertNotIn('test[0].delta', facts)
        self.assertNotIn('output', str(facts['test[0]']))

    def test_movement_requires_every_pixel_and_all_occurrences(self):
        data = problem([('1001/2002/0100', '0110/0220/0010')], ['123/456'])
        delta = grids._facts(data)['train[0].delta']
        self.assertNotIn('move_color_dr_dc', delta)
        self.assertTrue(delta['counts_preserved'])

    def test_translated_silhouettes_have_deterministic_object_indices(self):
        source = grid('22000330/20000300/00000000/04000440/00000040')
        facts = grids._geometry(source)
        self.assertEqual(facts['same_shape4'], [[0,1]])
        self.assertEqual([item[0] for item in facts['objects4']], [2,3,4,4])
        self.assertNotIn('same_shape4', grids._geometry(grid('01020/00000/00003')))

    def test_multicolor_clusters_include_diagonal_contacts_and_palette_counts(self):
        source = grid('12000000/00200030/00000440/00000000')
        info = grids._geometry(source)
        self.assertEqual(info['mixed8'], [[0,0,1,2,{1:1,2:2}],[1,5,2,6,{3:1,4:2}]])
        self.assertNotIn('mixed8', grids._geometry(grid('11000/00100/00000')))

    def test_exact_moved_components_allow_recoloring_and_repeated_colors(self):
        src = grid('110000001/100000001/000000000/000000000/000000000')
        dst = grid('000000001/000000001/000033000/000030000/000000000')
        info = grids._delta(src,dst)
        self.assertEqual(info['object_shifts4'], [[1,3,3,0,0,2,4]])
        self.assertNotIn('move_color_dr_dc', info)
        self.assertNotIn('object_shifts4', grids._delta(grid('110011/100010/000000'),
                                                        grid('002200/002000/000000')))

    def test_separated_edit_regions_are_inclusive_and_sorted(self):
        src = grid('0000000/0000000/0000000/0000000/0000000')
        dst = grid('1100000/0010000/0000000/0000022/0000022')
        self.assertEqual(grids._delta(src, dst)['edit_groups8'], [[3,0,0,1,2],[4,3,5,4,6]])
        self.assertNotIn('edit_groups8',grids._delta(src,src))

    def test_antisymmetry_and_half_turn_are_exact(self):
        self.assertIn('anti-diagonal', grids._geometry(grid('123/452/641'))['symmetry'])
        self.assertIn('rot180', grids._geometry(grid('120/343/021'))['symmetry'])
        self.assertNotIn('rot180', grids._geometry(grid('120/343/022')).get('symmetry',[]))

    def test_shape_reference_is_not_emitted_if_its_object_table_does_not_fit(self):
        src = grid('11001100110011/10001000100010/00000000000000/11001100110011/10001000100010')
        data = dict(train=[dict(input=src, output=src)]*8, test=[dict(input=src)]*6)
        facts = grids._facts(data)
        self.assertLessEqual(len(json.dumps(facts, separators=(',',':'))), 2900)
        for info in facts.values():
            if 'same_shape4' in info:
                self.assertIn('objects4', info)
                self.assertLess(max(map(max, info['same_shape4'])), len(info['objects4']))

    def test_unique_crop_and_periods_are_exact(self):
        facts = grids._facts(problem([('004000/001212/003434/001212/003434',
                                      '1212/3434/1212/3434')], ['1221/4334/1221']))
        self.assertEqual(facts['train[0].delta']['crop_at_rc'], [1,2])
        self.assertEqual(facts['train[0].output']['period_rc'], [2,2])
        self.assertIn('lr', facts['test[0]']['symmetry'])
        self.assertIn('tb', facts['test[0]']['symmetry'])
        ambiguous = grids._facts(problem([('1212/3434', '12/34')], ['13']))
        self.assertNotIn('crop_at_rc', ambiguous.get('train[0].delta', {}))

    def test_geometry_cannot_starve_query_shapes_or_exceed_budget(self):
        src = [[(i+2*j)%10 for j in range(15)] for i in range(16)]
        dst = [list(reversed(row)) for row in src]
        data = dict(train=[dict(input=src,output=dst)]*16,test=[dict(input=src)]*16)
        facts = grids._facts(data)
        self.assertLessEqual(len(json.dumps(facts, separators=(',',':'))), 2900)
        for i in range(16):
            self.assertEqual(facts[f'test[{i}]']['shape'], [16,15])
            self.assertEqual(facts[f'train[{i}].output']['shape'], [16,15])

    def test_mismatch_diagnostics_separate_regressions_from_missing_edits(self):
        source = grid('100/010/001')
        expected = grid('010/010/010')
        attempt = grid('010/000/002')
        _, info = grids._rank([attempt], [expected], [source])
        error = info['mismatches'][0]
        self.assertEqual(error['unchanged_errors'], 1)
        self.assertEqual(error['new_errors'], 1)
        self.assertEqual(error['wrong_replacements'], 1)
        self.assertEqual(error['count'], 3)
        self.assertNotIn('unchanged_errors', grids._rank([attempt], [expected], [[[0]]])[1]['mismatches'][0])


class Revisions(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.file = self.root/'pairs.json'
        self.file.write_text(json.dumps(SAMPLE), encoding='utf8')
        self.ws = Workspace(self.root)

    def ask(self, *turns):
        self.client = Script(*turns)
        return solve(self.ws, TASK, client=self.client, execute=True, limit=len(turns))

    @staticmethod
    def revision(number=2, base=1, old='return grid', new='return [r[::-1] for r in grid]'):
        return call(number, 'revise_transform', base_version=base, edits=[dict(old=old, new=new)])

    def test_repair_reuses_best_program_and_rechecks_all_pairs(self):
        result = self.ask([fit(1, WRONG)], [self.revision()], 'Done')
        self.assertTrue(result['verified'], result)
        first, second, last = self.client.requests
        self.assertNotIn('revise_transform', {t['name'] for t in first['tools']})
        tool = next(t for t in second['tools'] if t['name'] == 'revise_transform')
        self.assertEqual(tool['parameters']['properties']['base_version']['enum'], [1])
        self.assertEqual(outputs(second)['call_1']['base_version'], 1)
        self.assertNotIn('revise_transform', {t['name'] for t in last['tools']})
        self.assertEqual(json.loads(self.ws.read('result.json')), [[[1,0,7]], [[9],[5]]])
        self.assertNotIn('def transform', str(result))
        self.assertEqual(self.ws.files(), ['pairs.json', 'result.json'])

    def test_reject_ambiguous_or_invalid_edits_atomically(self):
        with patch.object(self.ws, 'check', wraps=self.ws.check) as execute:
            bad = [self.revision(2, old='grid'), self.revision(3, old=''), self.revision(4, base=True),
                   self.revision(5, base=7), self.revision(6, new=2),
                   call(7, 'revise_transform', base_version=1, edits=[dict(old='return', new='raise'),
                        dict(old='nowhere', new='x')])]
            result = self.ask([fit(1, WRONG)], bad, [self.revision(8)], 'Done')
            self.assertEqual(execute.call_count, 2)
            self.assertTrue(result['verified'])
            replies = outputs(self.client.requests[-1])
            for n in range(2, 8):
                self.assertFalse(replies['call_'+str(n)]['ok'])

    def test_weaker_and_broken_rules_do_not_rebase_partial_draft(self):
        result = self.ask([fit(1, WRONG)], [fit(2, 'def transform(g): return [[9]]')],
                          [self.revision(3, new='raise ValueError()')], [self.revision(4)], 'Done')
        self.assertTrue(result['verified'])
        replies = outputs(self.client.requests[-1])
        self.assertFalse(replies['call_2']['selected'])
        self.assertFalse(replies['call_3']['ok'])
        self.assertTrue(replies['call_4']['selected'])

    def test_two_revisions_in_same_batch_cannot_use_stale_reference(self):
        result = self.ask([fit(1, 'def transform(grid): return [[0]]')],
                          [self.revision(2, old='return [[0]]', new='return grid'), self.revision(3)],
                          [self.revision(4, base=2)], 'Done')
        replies = outputs(self.client.requests[-1])
        self.assertEqual(replies['call_2']['base_version'], 2)
        self.assertFalse(replies['call_3']['ok'])
        self.assertTrue(result['verified'])

    def test_manual_edit_or_external_change_revokes_revision_rights(self):
        def external(_):
            self.file.write_text('{}', encoding='utf8')
            return [self.revision()]
        with patch.object(self.ws, 'check', wraps=self.ws.check) as execute:
            result = self.ask([fit(1, WRONG)], external, 'Done')
            self.assertFalse(result['verified'])
            self.assertEqual(execute.call_count, 1)
            self.assertNotIn('grid_fit', result)
        self.setUp()
        result = self.ask([fit(1, WRONG)], [edit(2, 'result.json', '[]', check=None), self.revision(3)], 'Done')
        self.assertFalse(result['verified'])
        self.assertFalse(outputs(self.client.requests[-1])['call_3']['ok'])
        self.assertEqual(self.ws.read('result.json'), '[]')
