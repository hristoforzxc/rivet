"""Exercise the complete offline and five-client protocols on invented tables only."""

from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

from bench import panel, panel_clients, panel_trial, questions, study
from bench.panel_journal import Journal
from tests.test_arrangements import TASK, EXPECTED
from tests.test_panel import response
from tests.test_reasoning_field import offline
from tools import logic_field as field, logic_split as split, logic_trial as trial, reasoning_eval as evaluation


def fixtures(group, plan):
    rows = []
    for i, key in enumerate(plan['groups'][group]):
        text = TASK.replace('Lyra', f'Lyra{i}')
        expected = json.loads(json.dumps(EXPECTED).replace('Lyra', f'Lyra{i}'))
        size = split.SIZES[i % len(split.SIZES)]
        rows.append(questions.Question('logic', key, size, text, expected))
        plan['questions'][key] = sha256(text.encode()).hexdigest()
    return rows


class OfflineTrial(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.engine = evaluation.manifest()
        self.lock = self.root / 'engine.json'
        study._write(self.lock, self.engine)
        self.sample = trial.sampling()
        self.rows = fixtures('local', self.sample)
        self.enterContext(patch.object(trial, 'sampling', return_value=self.sample))
        self.select = self.enterContext(patch.object(split, 'select', return_value=self.rows))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch('bench.panel.credential', side_effect=AssertionError('Offline only')))

    def test_replay_refuses_overwrite_and_mutated_order(self):
        out = self.root / 'logical.json'
        args = ['--data', str(self.root), '--result', str(out), '--engine', str(self.lock)]
        self.assertEqual(trial.main(['run', *args]), 0)
        self.select.assert_called_once_with(self.root, 'local')
        actual = trial.report(out, self.lock)
        self.assertEqual(actual['summary']['outcomes']['correct'], 750)
        self.assertEqual([k['total'] for k in actual['sizes'].values()], [30] * 25)
        self.assertNotIn('Lyra', out.read_text(encoding='utf8'))
        self.assertEqual(trial.main(['check', *args]), 0)
        with redirect_stderr(io.StringIO()) as error, self.assertRaises(SystemExit):
            trial.main(['run', *args])
        self.assertIn('Choose a new --result', error.getvalue())
        result = study._read(out)
        for change in ('order', 'score', 'unrecognized', 'type', 'engine', 'extra', 'count'):
            forged = deepcopy(result)
            del forged['id']
            if change == 'order':
                forged['records'].reverse()
            elif change == 'score':
                forged['records'][1]['outcome'] = 'incorrect'
            elif change == 'unrecognized':
                forged['records'][0]['outcome'] = 'skipped'
            elif change == 'type':
                forged['summary']['outcomes']['error'] = False
            elif change == 'engine':
                forged['engine'] = 'f' * 64
            elif change == 'extra':
                forged['records'][1]['reply'] = 'private'
            else:
                forged['records'].pop()
            with self.subTest(change=change), self.assertRaises(ValueError):
                trial.validate(study._seal(forged), self.engine)

    def test_missing_model_wrong_grid_and_errors_all_remain_in_denominator(self):
        def simulate(rows, grade, timings):
            def compute(prompt):
                if 'Lyra0 ' in prompt:
                    raise RuntimeError('not public')
                if 'Lyra1 ' in prompt:
                    raise trial.routing.NeedsModel
                return json.dumps(EXPECTED)
            return measure(rows, grade, timings, run=compute)
        measure = trial.routing.measure
        with patch.object(trial.routing, 'measure', side_effect=simulate):
            result = trial.measure(self.root, self.lock)
        self.assertEqual(result['summary'], dict(total=750, local=748,
                         outcomes=dict(correct=0, incorrect=748, needs_model=1, error=1)))
        self.assertNotIn('not public', json.dumps(result))
        self.lock.write_bytes(b'{}')
        with self.assertRaisesRegex(ValueError, 'changed'):
            trial.measure(self.root, self.lock)
        self.assertEqual(self.select.call_count, 1)


class GridField(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.private = self.root / 'journal'
        self.public = self.root / 'redacted'
        self.sample = trial.sampling()
        self.rows = fixtures('clients', self.sample)
        self.enterContext(patch.object(trial, 'sampling', return_value=self.sample))
        self.enterContext(patch.object(split, 'select', return_value=self.rows))
        src = self.root / 'src'
        engine = evaluation.manifest()
        for name in engine['sources']:
            path = src / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(evaluation.ROOT / name, path)
        lock = src / 'benchmarks/016/engine.json'
        study._write(lock, engine)
        clients = study._read(evaluation.ROOT / 'benchmarks/013/plan.json')['clients']
        clients['rivet']['version'] = engine['version']
        self.enterContext(patch.object(evaluation, 'ROOT', src))
        self.enterContext(patch.object(trial, 'LOCK', lock))
        self.enterContext(patch.object(panel_clients, 'identity', return_value=clients))
        self.enterContext(patch.object(field, 'sys', SimpleNamespace(platform='win32', executable=sys.executable,
                                                                    modules=sys.modules)))
        self.enterContext(patch.object(panel, 'credential', return_value='unused'))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.assertEqual(field.freeze(self.private, self.root)['planned'], 250)
        self.plan, self.inv = field.load(self.private, self.root, live=True)
        self.journal = Journal(self.private, self.plan, self.inv)

    def test_balanced_schedule_policy_and_frozen_copy(self):
        slots = self.plan['slots']
        for i in range(5):
            self.assertEqual(Counter(s['product'] for s in slots[i::5]), dict.fromkeys(panel_clients.PRODUCTS, 10))
        for attr in ('budget', 'offline', 'order', 'text', 'kind'):
            plan = deepcopy(self.plan)
            del plan['id']
            if attr == 'budget':
                plan['limits']['logic']['calls'] = 6
            elif attr == 'offline':
                del plan['slots'][3]['allow_offline']
            elif attr == 'text':
                plan['questions'][15]['text_sha256'] = '0' * 64
            elif attr == 'kind':
                plan['kind'] = 'rivet-five-client-routing'
            else:
                plan['slots'][0], plan['slots'][1] = plan['slots'][1], plan['slots'][0]
            with self.subTest(change=attr), self.assertRaises(ValueError):
                field.validate_plan(study._seal(plan))
        (self.private / 'frozen/tools/logic_split.py').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'changed'):
            field.load(self.private, self.root, live=True)

    def test_complete_and_partial_public_replays_on_fixtures(self):
        def capture(inv, slot, token):
            q = inv.rows[slot['task']]
            if slot['product'] == 'rivet':
                return offline(json.dumps(q.reference, separators=(',', ':')))
            correct = self.rows.index(q) % 2 == 1
            return dict(response(json.dumps(q.reference) if correct else 'private bad answer'), elapsed=0.)
        with patch.object(panel_trial, 'capture', side_effect=capture):
            self.assertTrue(panel.run(self.journal, ask=False, limit=9, ceiling=1))
            with self.assertRaisesRegex(ValueError, 'partial'):
                field.export(self.journal, self.public)
            partial = field.export(self.journal, self.root / 'partial', partial=True)
            self.assertEqual((partial['matched'], partial['accepted']), (1, 9))
            self.assertIsNone(partial['contrasts']['freehand']['holm_p'])
            self.assertTrue(panel.run(self.journal, ask=False, limit=250, ceiling=1))
        restored = Journal(self.private, self.plan, self.inv)
        result = field.export(restored, self.public)
        self.assertTrue(result['complete'])
        self.assertEqual((result['matched'], result['accepted']), (50, 250))
        self.assertEqual(field.summary(field.read_public(self.public)), result)
        for contrast in result['contrasts'].values():
            self.assertEqual((contrast['wins'], contrast['ties'], contrast['losses']), (25, 25, 0))
            self.assertEqual(contrast['holm_p'], 4 * contrast['exact_p'])
        self.assertEqual(result['products']['rivet']['correct_offline'], 50)
        from tools import study_report
        with patch.object(trial, 'DATA', self.root):
            plan = self.root / 'logic-plan.json'
            shutil.copyfile(self.private / 'plan.json', plan)
            view = study_report.read('logic', self.public, expected=result['manifest'])
            self.assertEqual(view['stats'], result)
            self.assertEqual(len(view['sizes']), 25)
            self.assertTrue(all(r['matched'] == 2 for r in view['sizes'].values()))
            self.assertIn('USD за задачу', study_report.markdown(view))
            with self.assertRaisesRegex(ValueError, 'manifest'):
                study_report.read('logic', self.public, expected='0' * 64)
            plan.write_bytes(b'{}')
            with self.assertRaisesRegex(ValueError, 'predeclared'):
                study_report.read('logic', self.public)
        for path in self.public.iterdir():
            self.assertNotIn(b'Lyra', path.read_bytes())
            self.assertNotIn(b'private bad answer', path.read_bytes())

    @skipUnless(os.name == 'nt', 'requires a Windows process job')
    def test_real_cli_and_replay_agree_on_unseen_fixture(self):
        slot = self.journal.next_slot()
        self.assertEqual(slot['product'], 'rivet')
        with patch('bench.gateway.Client.exchange', side_effect=AssertionError('Unexpected network')):
            result = panel_trial.capture(self.inv, slot, 'unused')
        self.assertEqual(result['api']['calls'], 0)
        row = dict(**slot, **result)
        self.assertEqual(panel_trial.grade(self.inv, row, {}), dict(points=1, passed=True))
        with self.assertRaisesRegex(ValueError, 'offline submission'):
            panel_trial.grade(self.inv, dict(row, reply='[]'), {})
