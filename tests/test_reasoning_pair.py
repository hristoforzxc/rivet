"""Exercise a complete paired study with artificial submissions and no credentials."""

from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from bench import native, panel, panel_trial, questions, study
from bench.panel_journal import Journal
from tests.test_panel import response
from tools import reasoning_eval as evaluation, reasoning_pair as pair


def _submission(text='unpublished answer', *, elapsed=0.0, failure=False):
    return dict(response(text, failure=failure), elapsed=elapsed)


class PairedStudy(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root, self.dest = self.tmp / 'private', self.tmp / 'export'
        lock = self.tmp / 'engine.json'
        study._write(lock, evaluation.manifest())
        split = json.loads(pair.SPLIT.read_bytes())
        names = split['strata']
        rows = [questions.Question('bbeh', f'bbeh-{index}', names[n % len(names)],
                                   f'unpublished question {n}', 'unpublished answer')
                for n, index in enumerate(split['groups']['paired'])]
        self.index = {row.id: i for i, row in enumerate(rows)}
        peer = {'version': native._VERSIONS['freehand'], 'path': 'private executable',
                'sha256': 'f' * 64, 'source_sha256': 'a' * 64}
        grade = SimpleNamespace(evaluate_correctness=lambda a, b: a == b)
        self.enterContext(redirect_stdout(io.StringIO()))
        runtime = SimpleNamespace(platform='win32', executable=sys.executable, modules=sys.modules)
        self.enterContext(patch.object(pair, 'sys', runtime))
        self.enterContext(patch.object(pair, 'LOCK', lock))
        self.enterContext(patch.object(evaluation, 'inventory', return_value=rows))
        self.enterContext(patch.object(questions, '_module', return_value=grade))
        self.identity = self.enterContext(patch.object(native, 'identity', return_value={'freehand': peer}))
        self.keys = self.enterContext(patch.object(panel, 'credential', return_value='private fixture'))
        self.capture = self.enterContext(patch.object(panel_trial, 'capture', return_value=_submission()))
        self.assertEqual(pair.freeze(self.root, self.tmp)['planned'], 92)
        self.identity.assert_called_once_with(freehand_only=True)
        self.plan, self.inv = pair.load(self.root, self.tmp, live=True)
        self.journal = Journal(self.root, self.plan, self.inv)

    def run_slots(self, limit=None):
        return panel.run(self.journal, ask=False, limit=limit, ceiling=1)

    def test_export_full_run_and_recompute_every_statistic(self):
        def capture(inv, slot, token):
            i = self.index[slot['task']]
            wrong = i in ({5, 6} if slot['product'] == 'rivet' else {0, 1, 2, 3, 4, 6})
            return _submission('unpublished guess') if wrong else _submission()

        self.capture.side_effect = capture
        self.assertTrue(self.run_slots())
        self.assertEqual(self.capture.call_count, 92)
        restored = Journal(self.root, self.plan, self.inv)
        self.assertTrue(restored.verify(replay=True)['complete'])
        stats = pair.export(restored, self.dest)
        self.assertEqual(pair.summary(pair.read_public(self.dest)), stats)
        self.assertEqual(stats['matched'], 46)
        self.assertEqual(stats['products']['rivet']['correct'], 44)
        self.assertEqual(stats['products']['freehand']['correct'], 40)
        self.assertAlmostEqual(stats['accuracy_ratio'], 1.1)
        self.assertEqual((stats['wins'], stats['losses'], stats['ties']), (5, 1, 40))
        self.assertAlmostEqual(stats['delta_points'], 400 / 46)
        self.assertAlmostEqual(stats['exact_two_sided_p'], 14 / 64)
        self.assertTrue(all(s['matched'] == 2 for s in stats['strata'].values()))
        self.assertEqual(stats['attempts'], stats['accepted'])
        self.assertEqual(len((self.dest / 'trials.jsonl').read_bytes().splitlines()), 92)
        self.assertEqual((self.dest / 'judges.jsonl').read_bytes(), b'')
        for path in self.dest.iterdir():
            self.assertNotIn(b'unpublished', path.read_bytes())
            self.assertNotIn(b'private', path.read_bytes())
        self.assertEqual(pair.main(['report', str(self.dest)]), 0)
        with self.assertRaisesRegex(ValueError, 'new export'):
            pair.export(restored, self.dest)
        with self.assertRaisesRegex(ValueError, 'Already graded'):
            restored.score(restored.rows[0])
        path = self.dest / 'scores.jsonl'
        path.write_bytes(path.read_bytes().replace(b'"points":1', b'"points":0', 1))
        with self.assertRaisesRegex(ValueError, 'checksum'):
            pair.read_public(self.dest)

    def test_incomplete_comparison_does_not_impute_missing_partners(self):
        self.run_slots(limit=1)
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            pair.export(self.journal, self.dest)
        stats = pair.export(self.journal, self.dest, partial=True)
        self.assertFalse(stats['complete'])
        self.assertEqual(stats['accepted'], 1)
        self.assertEqual(stats['matched'], 0)
        self.assertIsNone(stats['products']['rivet']['accuracy'])
        self.assertIsNone(stats['accuracy_ratio'])
        self.assertIsNone(stats['exact_two_sided_p'])
        self.assertGreater(stats['estimated_usd'], 0)

    def test_only_infrastructure_reenters_the_queue(self):
        results = [_submission(failure=True), _submission('unpublished wrong'),
                   *[_submission() for _ in range(15)]]
        self.capture.side_effect = results
        self.run_slots(limit=17)
        first = self.plan['slots'][0]['key']
        self.assertEqual(self.journal.rows[-1]['key'], first)
        self.assertEqual(self.journal.rows[-1]['attempt'], 2)
        self.assertEqual(len(self.journal.grades), 16)
        stats = pair.export(self.journal, self.dest, partial=True)
        self.assertEqual((stats['matched'], stats['wins']), (8, 1))
        self.assertIsNone(stats['exact_two_sided_p'])
        rivet = stats['products']['rivet']
        self.assertEqual(rivet['infrastructure'], 1)
        self.assertEqual(rivet['all_attempts']['calls'], 9)
        self.assertEqual(rivet['matched_calls'], 8)

    def test_late_correct_response_is_a_miss_and_cannot_be_retried(self):
        self.capture.return_value = _submission(elapsed=180.01)
        self.run_slots(limit=1)
        ledger = self.journal
        key = ledger.rows[0]['key']
        self.assertEqual(ledger.grades[key]['result'], {'passed': False, 'points': 0})
        pair.export(ledger, self.dest, partial=True)
        self.assertEqual(pair.read_public(self.dest).accepted[key]['status'], 'budget')
        self.assertNotEqual(ledger.next_slot()['key'], key)

    def test_swapping_clients_or_changing_the_budget_is_detected_after_resealing(self):
        for field in ('slots', 'questions', 'clients', 'limits'):
            data = deepcopy(self.plan)
            del data['id']
            if field in ('slots', 'questions'):
                data[field][:2] = reversed(data[field][:2])
            elif field == 'clients':
                data[field]['freehand']['version'] = '9.9.9'
            else:
                data[field]['bbeh']['calls'] += 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                pair.validate_plan(study._seal(data))
        order = [slot['product'] for slot in self.plan['slots'][::2]]
        self.assertTrue(all(a != b for a, b in zip(order[:23], order[23:], strict=True)))

    def test_drift_stops_run_before_request(self):
        self.identity.return_value['freehand']['sha256'] = '2' * 64
        with self.assertRaisesRegex(ValueError, 'participant changed'):
            pair.main(['run', str(self.root), '--data', str(self.tmp), '--ceiling', '1'])
        path = self.root / 'frozen/rivet/answer.py'
        path.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'changed'):
            pair.load(self.root, self.tmp)
        self.keys.assert_not_called()
        self.capture.assert_not_called()

    def test_no_publication_when_status_is_stale(self):
        self.run_slots(limit=1)
        (self.root / 'summary.json').write_bytes(b'{}')
        with self.assertRaisesRegex(ValueError, 'Stale'):
            pair.export(self.journal, self.dest, partial=True)
        self.assertFalse(self.dest.exists())
