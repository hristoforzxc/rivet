"""A complete five-client experiment on invented questions, with zero external requests."""

from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

from bench import panel, panel_clients, panel_trial, questions, study
from bench.panel_journal import Journal
from tests.test_panel import response
from tools import reasoning_eval as evaluation, reasoning_field as field, reasoning_pair as pair


def offline(reply='4'):
    return dict(response(reply), elapsed=0., api=dict(events=[], calls=0, input=0, output=0, failure=None, reason=''))


class FieldComparison(TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.private = self.folder / 'trial'
        self.public = self.folder / 'public'
        sample = field.sampling()
        previous = json.loads(pair.SPLIT.read_bytes())
        excluded = {i for group in previous['groups'].values() for i in group}
        self.assertTrue(all(int(q['id'].split('-')[1]) not in excluded for q in sample['questions']))
        self.questions = [questions.Question('bbeh', q['id'], q['stratum'], f'{i} + 4', str(i+4))
                          for i, q in enumerate(sample['questions'])]
        fixture = field.split.protocol(self.questions)
        self.enterContext(patch.object(field, 'sampling', return_value=fixture))
        self.enterContext(patch.object(field.split, 'select', return_value=self.questions))
        grade = SimpleNamespace(evaluate_correctness=lambda a, b: a == b)
        self.enterContext(patch.object(questions, '_module', return_value=grade))
        self.enterContext(patch.object(field, 'sys', SimpleNamespace(platform='win32', executable=sys.executable,
                                                                    modules=sys.modules)))
        lock = self.folder / 'engine.json'
        study._write(lock, evaluation.manifest())
        self.enterContext(patch.object(pair, 'LOCK', lock))
        clients = study._read(evaluation.ROOT / 'benchmarks/013/plan.json')['clients']
        clients['rivet']['version'] = evaluation.__version__
        self.enterContext(patch.object(panel_clients, 'identity', return_value=clients))
        self.keys = self.enterContext(patch.object(panel, 'credential', return_value='private credential'))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.assertEqual(field.freeze(self.private, self.folder)['planned'], 230)
        self.plan, self.inv = field.load(self.private, self.folder, live=True)
        self.journal = Journal(self.private, self.plan, self.inv)

    def simulate(self, limit=None):
        def capture(inv, slot, token):
            i = self.questions.index(inv.rows[slot['task']])
            product = slot['product']
            if product == 'rivet' and i % 3:
                return offline(str(i + 4))
            if product == 'pi' and i == 0:
                return offline('5')
            result = response(str(i + 4) if product == 'rivet' or i % 2 else 'private guess')
            return dict(result, elapsed=0.)
        with patch.object(panel_trial, 'capture', side_effect=capture):
            self.assertTrue(panel.run(self.journal, ask=False, limit=limit, ceiling=1))

    def test_pending_common_questions_do_not_contribute(self):
        self.simulate(9)
        stats = field.export(self.journal, self.public, partial=True)
        self.assertEqual((stats['matched'], stats['planned'], stats['accepted']), (1, 46, 9))
        self.assertEqual(stats['products']['pi']['offline'], 1)
        self.assertEqual(stats['products']['pi']['correct_offline'], 0)
        self.assertIsNone(stats['contrasts']['pi']['exact_p'])
        self.assertIsNone(stats['contrasts']['pi']['holm_p'])

    def test_all_grades_replay_and_comparisons_use_matching_denominators(self):
        self.simulate()
        restored = Journal(self.private, self.plan, self.inv)
        result = field.export(restored, self.public)
        self.assertEqual(field.summary(field.read_public(self.public)), result)
        self.assertTrue(result['complete'])
        self.assertEqual(result['matched'], 46)
        rv = result['products']['rivet']
        self.assertEqual((rv['correct'], rv['offline'], rv['correct_offline']), (46, 30, 30))
        self.assertEqual(rv['matched_usage']['calls'], 16)
        for name, contrast in result['contrasts'].items():
            self.assertEqual(contrast['accuracy_ratio'], 2)
            self.assertEqual(contrast['wins'], 23)
            self.assertEqual(contrast['ties'], 23)
            self.assertEqual(contrast['losses'], 0)
            self.assertEqual(contrast['holm_p'], 4 * contrast['exact_p'])
        self.assertFalse(any(b'private' in f.read_bytes() for f in self.public.iterdir()))

    def test_offline_policy_is_explicit_and_protected(self):
        row = dict(offline(), suite='bbeh', product='rivet', task=self.questions[0].id)
        self.assertEqual(panel_trial.classify(row)[0], 'client')
        self.assertEqual(panel_trial.classify(dict(row, allow_offline=True))[0], 'score')
        self.assertEqual(panel_trial.classify(dict(row, allow_offline=True, elapsed=181))[0], 'budget')
        self.assertEqual(panel_trial.classify(dict(row, allow_offline=True,
                         client=dict(row['client'], code=1)))[0], 'client')
        with self.assertRaisesRegex(ValueError, 'offline'):
            panel_trial.classify(dict(row, allow_offline=True, suite='mmlu'))
        with self.assertRaisesRegex(ValueError, 'offline submission'):
            panel_trial.grade(self.inv, dict(row, reply='wrong', allow_offline=True), {})
        self.keys.assert_not_called()
        for change in ['client', 'offline', 'order']:
            plan = deepcopy(self.plan)
            del plan['id']
            if change == 'client':
                plan['clients']['pi']['version'] = '9.9.9'
            elif change == 'offline':
                plan['slots'][1]['allow_offline'] = False
            else:
                plan['slots'][0], plan['slots'][1] = plan['slots'][1], plan['slots'][0]
            with self.assertRaises(ValueError):
                field.validate_plan(study._seal(plan))

    @skipUnless(os.name == 'nt', 'requires a Windows process job')
    def test_real_cli_exits_without_making_an_api_call(self):
        slot = self.journal.next_slot()
        self.assertEqual(slot['product'], 'rivet')
        with patch('bench.gateway.Client.exchange', side_effect=AssertionError):
            result = panel_trial.capture(self.inv, slot, 'unused')
        self.assertTrue(result['client']['final'], result['client'])
        self.assertEqual(result['api']['calls'], 0)
        self.assertEqual(result['reply'], '4')
        self.assertGreater(result['elapsed'], 0)
