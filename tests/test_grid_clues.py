"""Diagnostics for incomplete rules must never turn into a prediction or a pass."""
import copy
import json
from pathlib import Path
import tempfile
from time import perf_counter_ns
import unittest
from unittest.mock import patch

from rivet import grids
from rivet.agent import solve
from rivet.workspace import Workspace
from test_agent import Script, call, outputs
from test_grid_search import grid, problem
from test_grid_tools import TASK


def noisy():
    return problem([('10203/40506', '30201/60504'), ('12345/35176', '54321/67153'),
                    ('93005/76210', '50039/01268')], ['74703/43210'])


class PartialExplanation(unittest.TestCase):
    def clues(self, data=None):
        from rivet.grid_clues import describe
        return describe((data or noisy())['train'], perf_counter_ns()+1_000_000_000)

    def test_exact_location_and_edit_coverage(self):
        data = noisy()
        before = copy.deepcopy(data)
        clue = self.clues(data)[0]
        self.assertIn('mirror left-right', clue['rule'])
        self.assertEqual(clue['matching_pairs'], [0, 1])
        self.assertEqual(clue['errors'], 1)
        self.assertEqual(clue['differences'], [[2, 1, 4, 7, 8]])
        self.assertEqual(clue['right_edits'], clue['requested_edits']-1)
        self.assertEqual(data, before)
        self.assertNotIn('predictions', str(clue))
        self.assertLessEqual(len(json.dumps(self.clues(data), separators=(',', ':'))), 900)

    def test_no_credit_for_preserving_background(self):
        data = problem([('00000/00000/00000','00100/00000/00000'),
                        ('00000/00020/00000','00000/00020/10000')], ['00100'])
        self.assertEqual(self.clues(data), [])

    def test_a_second_example_must_support_the_edits(self):
        data = problem([('12345/67890','54321/09876'),('030/444','030/444')],['432'])
        self.assertEqual(self.clues(data), [])
        first = data['train'][0]
        data['train'] = [first, copy.deepcopy(first)]
        self.assertEqual(self.clues(data), [])

    def test_conflicting_labels_or_different_sizes_are_skipped(self):
        data = noisy()
        data['train'].append(dict(input=data['train'][1]['input'],output=data['train'][0]['output']))
        self.assertEqual(self.clues(data), [])
        data = noisy()
        data['train'][-1]['output'] = [[1]]
        self.assertEqual(self.clues(data), [])

    def test_duplicates_dont_inflate_evidence_or_shift_indices(self):
        data = noisy()
        data['train'].insert(1, copy.deepcopy(data['train'][0]))
        clue = self.clues(data)[0]
        self.assertEqual(clue['differences'][0][0], 3)
        self.assertEqual(clue['matching_pairs'], [0, 2])
        self.assertEqual(clue['requested_edits'], self.clues()[0]['requested_edits'])

    def test_expired_budget_returns_no_unevaluated_clue(self):
        from rivet.grid_clues import describe
        self.assertEqual(describe(noisy()['train'], 0), [])

    def test_no_diagnostic_search_after_exact_match(self):
        data = noisy()
        data['train'].pop()
        p = grids.Problem('a.json','b.json','test',data)
        with patch('rivet.grid_clues.describe', side_effect=AssertionError('unexpected second pass')):
            p.propose(1000)
        self.assertTrue(p.suggestions())
        self.assertFalse(p.clues)

    def test_resized_counterexample_reaches_the_solver_without_a_verdict(self):
        from test_grid_resized_clues import crop_examples
        data = {'train': crop_examples(), 'test': [{'input': grid('80103/73612/18071/48913')}]}
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'pairs.json'
            path.write_text(json.dumps(data), encoding='utf8')
            ws = Workspace(path.parent)
            client = Script('No draft')
            result = solve(ws, TASK, client=client, execute=True, limit=2)
            first, = client.requests
            initial = json.loads(first['input'][0]['content'].split('\n', 1)[1])
            clue, = initial['incomplete_rules']
            self.assertEqual(clue['counterexample']['target_crop_in_input_rc'], [0, 4])
            self.assertIn('best_uniform_fill_errors', first['instructions'])
            self.assertNotIn('right_edits', first['instructions'])
            self.assertNotIn('choose_rule', {item['name'] for item in first['tools']})
            self.assertFalse(result['verified'])
            self.assertFalse(ws.changes())

    def test_no_clue_can_be_chosen_or_certify_a_draft(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'pairs.json'
            path.write_text(json.dumps(noisy()), encoding='utf8')
            ws = Workspace(path.parent)
            client = Script([call(1, 'choose_rule', index=0)], 'No draft')
            result = solve(ws, TASK, client=client, execute=True, limit=2)
            first, last = client.requests
            initial = json.loads(first['input'][0]['content'].split('\n',1)[1])
            self.assertNotIn('grid_search', initial)
            self.assertTrue(initial['grid_facts'])
            self.assertTrue(initial['incomplete_rules'])
            self.assertIn('incomplete_rules', first['instructions'])
            self.assertNotIn('choose_rule', {tool['name'] for tool in first['tools']})
            self.assertFalse(outputs(last)['call_1']['ok'])
            self.assertFalse(result['verified'])
            self.assertNotIn('grid_fit',result)
            self.assertFalse(ws.changes())
