"""Check the submitted objects and their use order as one artifact."""
from itertools import product
import json
from pathlib import Path
from random import Random
import tempfile
import unittest

from rivet import deliverables, rewrite_task, rewrites
from rivet.agent import solve
from rivet.workspace import Workspace
from test_agent import Script, call, edit, outputs


class SavedOrder(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.names = ['objects.json', 'steps.txt']
        self.task = ('Infer ordered replacements from the example pairs in words.csv.\n'
                     'Create:\n- objects.json — a JSON array of rule objects\n'
                     '- steps.txt — one rule name per line, in execution order')
        self.rows = [(''.join(row), ''.join(row).replace('a','x').replace('b','a'))
                     for row in product('abc', repeat=3)]
        (self.base/'words.csv').write_bytes(''.join(a+','+b+'\n' for a,b in self.rows).encode())
        self.records = [dict(name='second', src='b', tgt='a', left='', right=''),
                        dict(name='first', src='a', tgt='x', left='', right='')]

    def play(self, *turns, task=None):
        self.client = Script(*turns)
        self.ws = Workspace(self.base)
        return solve(self.ws, task or self.task, execute=True, limit=len(turns), client=self.client)

    def bundle(self, rows, order, n=1, check='assert True'):
        code = (f"open('objects.json','w').write({json.dumps(rows)!r})\n"
                f"open('steps.txt','w').write({order!r})")
        return [call(n, 'generate_all', code=code, check=check)]

    def test_replay_reads_both_files_in_declared_order_with_an_independent_interpreter(self):
        result = self.play(self.bundle(self.records, 'first\nsecond\n'), 'Done')
        self.assertTrue(result['verified'], result)
        self.assertEqual(result['saved_rewrite']['exact'], 27)
        self.assertEqual(result['saved_rewrite']['total'], 27)
        self.assertEqual(result['saved_rewrite']['steps'], 2)
        self.assertEqual(result['saved_rewrite']['changed_pairs_matched'], 26)
        self.assertFalse((self.base/'steps.txt').exists())
        self.assertEqual(outputs(self.client.requests[1])['call_1']['saved_rewrite'], result['saved_rewrite'])

    def test_zero_rules_or_no_effect_despite_a_demonstrated_change(self):
        for records, order in [([], ''), (self.records,''), ([dict(self.records[0],src='z')],'second')]:
            result = self.play(self.bundle(records,order), 'Done')
            self.assertFalse(result['verified'], result)
            self.assertIn('output_issues', result)
            self.assertIn('output_issues', outputs(self.client.requests[1])['call_1'])

    def test_an_inferior_partial_solution_is_visible_without_forging_test_failure(self):
        result = self.play(self.bundle(self.records, 'second\nfirst'), 'Partial')
        audit = result['saved_rewrite']
        self.assertLess(audit['exact'], 27)
        self.assertGreater(audit['changed_pairs_matched'], 0)
        self.assertLess(audit['exact'], result['rewrite_proposal']['exact'])
        self.assertIn('mismatch', audit)
        self.assertIn('fewer', self.client.requests[-1]['instructions'])
        self.assertEqual(audit['mismatch']['expected'], dict(self.rows)[audit['mismatch']['input']])
        self.assertEqual(result['checks']['passed'], 1)

    def test_repaired_ordinary_edit_replaces_empty_output_and_refreshes_replay(self):
        result = self.play(self.bundle([], ''), 'Ready',
                           [edit(2,'objects.json',json.dumps(self.records)),
                            edit(3,'steps.txt','first\nsecond',check='assert True')], 'Done')
        self.assertEqual(result['calls'], 4)
        self.assertNotIn('output_issues', result)
        self.assertTrue(result['verified'])
        self.assertEqual(result['saved_rewrite']['exact'], 27)

    def test_unknown_reference_and_duplicate_name_cannot_be_certified_by_a_probe(self):
        task = ('Create:\n- objects.json — a JSON array of job objects\n'
                '- steps.txt — one job id per line in the order they should run')
        for records, order in [([{'id':'a'}],'a\nz'), ([{'id':'a'}]*2,'a'), ([{'key':'a'}],'a'),
                               ([{'id':'a'}],' '), ([{'id':'a'}],'a b')]:
            with self.subTest(records=records):
                result = self.play(self.bundle(records,order), 'Done',task=task)
                self.assertFalse(result['verified'],result)
                self.assertNotIn('saved_rewrite', result)
        result = self.play(self.bundle([{'id': 3},{'id': 9}], '9\n3'), 'Done',task=task)
        self.assertTrue(result['verified'], result)

    def test_no_cross_reference_inferred_for_an_optional_selection_or_unrelated_data(self):
        for tail in ('one rule name per line if applicable', 'one ingredient name per line',
                     'one rule name per line or a JSON list', 'one rule name per line, only failed ones'):
            task = self.task.split('Create:')[1].split('one rule name')[0] + tail
            result = self.play(self.bundle(self.records,'other'), 'Done',task='Create:'+task)
            self.assertTrue(result['verified'], result)
            self.assertNotIn('saved_rewrite',result)

    def test_different_rule_language_does_not_receive_a_simulated_score(self):
        result = self.play(self.bundle([dict(name='step',pattern='a',replacement='x')],'step'), 'Done')
        self.assertTrue(result['verified'],result)
        self.assertNotIn('saved_rewrite', result)

    def test_successful_replay_is_not_a_substitute_for_a_check(self):
        result = self.play(self.bundle(self.records, 'first\nsecond', check=None), 'Done')
        self.assertFalse(result['verified'])
        self.assertEqual(result['saved_rewrite']['exact'],27)

    def test_source_change_revokes_fit_in_final_report(self):
        def changed(_):
            (self.base/'words.csv').write_text('a,b\n')
            return 'Done'
        result = self.play(self.bundle(self.records,'first\nsecond'), changed)
        self.assertNotIn('saved_rewrite', result)
        self.assertNotIn('rewrite_proposal',result)
        self.assertFalse(result['verified'])

    def test_bounded_replay_has_distinct_deletions_literal_context_and_word_boundaries(self):
        records = [dict(source='aa',target='x',left='b',right=''),
                   dict(source='a',target='',left='',right='a')]
        pairs = [('aaabaa','abx'),('aabaa','abx'),('baab','bxb')]
        audit = rewrite_task.replay(pairs, records, {}, lambda: 5.)
        self.assertEqual(audit['exact'], 3)
        self.assertIsNone(rewrite_task.replay(pairs, records, {}, lambda: 0.01))
        self.assertIsNone(rewrite_task.replay(pairs, records*100, {}, lambda: 5.))
        self.assertIsNone(rewrite_task.replay(pairs, [dict(source='',target='*')], {}, lambda: 5.))
        self.assertIsNone(rewrite_task.replay(pairs, [dict(source='a',target='aaa')]*15, {}, lambda: 5.))

    def test_ambiguous_order_declarations_are_ignored(self):
        data = {'a.json':'— a JSON array of rule objects','b.json':'— a JSON array of rule objects',
                'x.txt':'— one rule name per line'}
        self.assertIsNone(deliverables.link(data))
        self.assertIsNotNone(deliverables.link({p:data[p] for p in ['a.json','x.txt']}))

    def test_replay_is_consistent_with_the_fitter_for_random_single_symbol_programs(self):
        rng = Random(941)
        groups = {'V': 'ae', 'C': 'bcd'}
        for _ in range(60):
            rules = [rewrites.Rule(rng.choice('abcde'), rng.choice(['', *'abcde']),
                                   rng.choice(['', 'V', 'C', 'd']), rng.choice(['', 'V', 'C', 'e']))
                     for _ in range(rng.randint(1, 8))]
            inputs = [''.join(rng.choices('abcde',k=rng.randint(1, 13))) for _ in range(40)]
            pairs = [(s, rewrites.apply(s, rules, groups)) for s in inputs]
            result = rewrite_task.replay(pairs, [r._asdict() for r in rules], groups, lambda: 3.)
            self.assertEqual(result['exact'], len(pairs))
            self.assertNotIn('mismatch', result)
