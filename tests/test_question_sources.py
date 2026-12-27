"""Conformance checks against hash-pinned local public grading software."""

from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from bench import panel, panel_plan as plan, panel_trial as trial, study
from bench.panel_journal import Journal
from bench.questions import COUNTS, Question, Questions
from rivet.answer import image_part


@unittest.skipUnless(os.environ.get('RIVET_QUESTION_SOURCES'), 'set RIVET_QUESTION_SOURCES to the pinned source directory')
class LocalEvaluators(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = Questions(Path(os.environ['RIVET_QUESTION_SOURCES']))
        cls.groups = cls.bank.sample()

    def test_counts_and_exact_answers(self):
        self.assertEqual({k: len(g) for k, g in self.groups.items()}, COUNTS)
        for suite in ('bbeh', 'mmlu', 'aime'):
            for q in self.groups[suite]:
                with self.subTest(task=q.id):
                    self.assertEqual(self.bank.grade(q, str(q.reference)), dict(passed=True, points=1))
                    self.assertEqual(self.bank.grade(q, 'invalid-control-response'), dict(passed=False, points=0))
        q = replace(self.groups['bbeh'][0], reference='4')
        self.assertTrue(self.bank.grade(q, r'The final answer is: \boxed{4}.')['passed'])
        self.assertFalse(self.bank.grade(q, r'The final answer is: \boxed{5}.')['passed'])

    def test_strict_criteria_and_individual_outcomes(self):
        item = dict(key=1, instruction_id_list=['length_constraints:number_words', 'punctuation:no_comma'],
                    prompt='At least three words. No commas.', kwargs=[dict(relation='at least', num_words=3), {}])
        q = Question('ifeval', 'fixture', 'strict', item['prompt'], item)
        for response, checks in [('Two words', [False, True]), ('Yes, indeed.', [False, False]),
                                 ('One, two, three', [True, False]), ('A\nshort example.', [True, True])]:
            with self.subTest(response=response):
                self.assertEqual(self.bank.grade(q, response),
                                 dict(passed=all(checks), points=int(all(checks)), checks=checks))
        for row in self.groups['ifeval']:
            result = self.bank.grade(row, 'A short control answer.')
            self.assertEqual(len(result['checks']), len(row.reference['instruction_id_list']))
            self.assertIs(result['passed'], all(result['checks']))

    def test_blind_judge_templates_and_score_ranges(self):
        inv = SimpleNamespace(questions=self.bank)
        for suite in plan.JUDGED:
            for q in self.groups[suite]:
                with self.subTest(task=q.id):
                    candidate = 'The answer is <control>.'
                    body = trial.judge_input(inv, q, candidate)
                    prompt = body['input'][0]['content']
                    for marker in (q.raw_question, q.reference, candidate):
                        self.assertIn(marker, prompt)
                    self.assertNotIn('<|', prompt)
                    self.assertNotIn(q.id, prompt)
                    self.assertNotIn('tools', body)
                    if suite == 'charxiv':
                        self.assertIn('data:image/', image_part(q.image)['image_url'])
                        for bit in (0, 1):
                            text = json.dumps(dict(score=bit, extract_answer='example'))
                            verdict = trial.parse_verdict(suite, text)
                            self.assertEqual(self.bank.grade(q, candidate, verdict), dict(passed=bool(bit), points=bit))
                    else:
                        for letter, points in zip('ABCD', (1, -1, 0, 0), strict=True):
                            self.assertEqual(self.bank.grade(q, candidate, letter),
                                             dict(passed=letter == 'A', grade=letter, points=points))

    @unittest.skipUnless(os.getenv('RIVET_PANEL_TESTS') == '1' and os.name == 'nt', 'requires the five Windows clients')
    def test_record_and_replay_controlled_responses_from_real_clients(self):
        from tests.test_panel_clients import NativePanel
        from tests import test_native

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name in plan.FOLDERS:
            (root / name).mkdir()
        q = Question('mmlu', 'fixture', 'dev', 'Choose a letter.\nA. North\nB. East\nC. West', 'B')
        inv = SimpleNamespace(rows={q.id: q}, questions=self.bank)
        protocol = study._seal(dict(slots=plan.schedule({'mmlu': [q]}), max_attempts=1))
        journal = Journal(root, protocol, inv)
        original = test_native._events

        def control(turn, command):
            for name, packet in original(turn, command):
                yield name, json.loads(json.dumps(packet).replace('probe finished', 'B'))

        with patch.object(test_native, '_events', control):
            for _ in plan.PRODUCTS:
                slot = journal.next_slot()
                with self.subTest(client=slot['product']), NativePanel().endpoint(None):
                    row, state, reason = journal.sample(slot, 'unit')
                    self.assertEqual((state, reason, row['reply'].strip()), ('score', '', 'B'))
                    self.assertTrue(journal.score(row)['passed'])
        self.assertEqual(panel.checkpoint(journal)['matched_tasks'], 1)
        self.assertEqual(journal.verify(replay=True), Journal(root, protocol, inv).verify(replay=True))
