"""Exercise the trial with synthetic schedules and the graders with development rows only."""

from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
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
from tests.test_panel import response
from tests.test_reasoning_field import offline
from tools import plan_field as field, plan_trial as trial, plan_split as split, reasoning_eval as evaluation


class Reserve(TestCase):
    def test_selection_and_balanced_order(self):
        s = field.sample()
        self.assertEqual(s['id'], '45a09fedb64ef7979d676e25f47ab6ed2cdbf02f8c12f9ebbc2b37e2b919fecf')
        self.assertTrue(all(q['group'] == 'reserve' for q in s['selected']))
        base = field._base()
        hashes = {q['sha256'] for group in base['questions'].values() for q in group if q['group'] != 'reserve'}
        self.assertFalse(hashes & {q['sha256'] for q in s['selected']})
        for group in base['questions'].values():
            group.reverse()
        self.assertEqual(field.pick(base), s['selected'])
        plan = field.specification(evaluation.manifest())
        self.assertEqual(len(plan['slots']), 150)
        self.assertEqual(plan['limits']['plan'], dict(mode='compute', calls=5, seconds=180))
        for i, suite in enumerate(split.SETS):
            selected = s['selected'][i::3]
            self.assertEqual(len(selected), 10)
            self.assertEqual({q['size'] for q in selected}, set(split.STRATA[suite]))
            self.assertTrue(all(q['suite'] == suite for q in selected))
            for j in range(5):
                names = [row['product'] for row in plan['slots'][i*5 + j::15]]
                self.assertEqual(Counter(names), dict.fromkeys(field.CLIENTS, 2))

    @skipUnless(os.getenv('RIVET_PLAN_SOURCE'), 'Set RIVET_PLAN_SOURCE to verify input and original scorers')
    def test_same_bytes_and_development_only_grade(self):
        folder = Path(os.environ['RIVET_PLAN_SOURCE'])
        self.assertEqual(field.sample(), field.draw(folder))
        evaluator = field.Grade(folder)
        for suite, rows in field._base()['questions'].items():
            dev = next(q for q in rows if q['group'] == 'development')
            raw = split.questions(folder, suite)[dev['task']][1]
            prompt = raw + '\n\n' + field.plan_text.FORMATS[field.FORMS[suite]]
            q = questions.Question('plan', 'dev', suite, prompt, dev['task'])
            text = trial.routing.route(prompt)
            self.assertEqual(evaluator.grade(q, text)['passed'], trial.score(folder, suite, {q.reference: text})[q.reference][0])
            for bad in ('', 'X' * 10001, 'SOLUTION: You travel to Unknown in 0 minutes.'):
                self.assertFalse(evaluator.grade(q, bad)['passed'])


class PrivateJournal(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.private, self.public = self.root / 'journal', self.root / 'public'
        spec = field.sample()
        self.tasks = []
        for i, q in enumerate(spec['questions']):
            prompt = f'Meeting for {i+1} minutes\nFriday 09:00-17:00\nRemy free\nAli busy 12:00-13:00'
            task = questions.Question('plan', q['id'], q['stratum'], prompt, f'Friday, 09:00 - 09:{i+1:02d}')
            self.tasks.append(task)
            q.update(task.fingerprint())
        self.enterContext(patch.object(field, 'sample', return_value=spec))
        self.enterContext(patch.object(field, 'draw', return_value=spec))
        self.enterContext(patch.object(field, 'select', return_value=self.tasks))
        def grade(q, response_text):
            passed = q.reference == response_text
            return dict(points=int(passed), passed=passed)
        self.enterContext(patch.object(field.Grade, 'grade', side_effect=grade))
        src = self.root / 'src'
        engine = evaluation.manifest()
        for name in engine['sources']:
            dest = src / name
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(evaluation.ROOT / name, dest)
        lock = src / 'benchmarks/017/engine.json'
        study._write(lock, engine)
        clients = study._read(evaluation.ROOT / 'benchmarks/013/plan.json')['clients']
        clients['rivet']['version'] = engine['version']
        self.enterContext(patch.object(evaluation, 'ROOT', src))
        self.enterContext(patch.object(trial, 'LOCK', lock))
        self.enterContext(patch.object(panel_clients, 'identity', return_value=clients))
        self.enterContext(patch.object(field, 'sys', SimpleNamespace(platform='win32', executable=sys.executable,
                                                                    modules=sys.modules)))
        self.enterContext(patch.object(panel, 'credential', return_value='unused'))
        self.enterContext(redirect_stdout(StringIO()))
        self.assertEqual(field.freeze(self.private, self.root)['planned'], 150)
        self.plan, self.inv = field.load(self.private, self.root, live=True)
        self.journal = Journal(self.private, self.plan, self.inv)

    def test_reject_changed_metadata_and_order(self):
        for key in ('order', 'seconds', 'offline', 'question', 'client'):
            plan = deepcopy(self.plan)
            del plan['id']
            if key == 'order':
                plan['slots'].reverse()
            elif key == 'seconds':
                plan['limits']['plan']['seconds'] += 1
            elif key == 'offline':
                plan['slots'][2]['allow_offline'] = False
            elif key == 'client':
                plan['clients']['pi']['version'] += '2'
            else:
                plan['questions'][0]['text_sha256'] = 'b' * 64
            with self.subTest(key=key), self.assertRaises(ValueError):
                field.validate_plan(study._seal(plan))

    def test_paired_denominators_and_no_private_text(self):
        def capture(inv, slot, token):
            q = inv.rows[slot['task']]
            if slot['product'] == 'rivet':
                return offline(q.reference)
            return dict(response(q.reference if q.stratum == split.SETS[0] else 'private guess'), elapsed=0.)
        with patch.object(panel_trial, 'capture', side_effect=capture):
            self.assertTrue(panel.run(self.journal, ask=False, limit=8, ceiling=1))
            with self.assertRaisesRegex(ValueError, 'partial'):
                field.export(self.journal, self.public)
            partial = field.export(self.journal, self.root / 'partial', partial=True)
            self.assertEqual(partial['matched'], 1)
            self.assertIsNone(partial['contrasts']['freehand']['holm_p'])
            self.assertTrue(panel.run(self.journal, ask=False, limit=150, ceiling=1))
        final = field.export(Journal(self.private, self.plan, self.inv), self.public)
        self.assertEqual((final['matched'], final['accepted']), (30, 150))
        self.assertEqual(field.summary(field.read_public(self.public)), final)
        self.assertEqual(final['products']['rivet']['correct_offline'], 30)
        for contrast in final['contrasts'].values():
            self.assertEqual((contrast['wins'], contrast['ties'], contrast['losses']), (20, 10, 0))
        for path in self.public.iterdir():
            for value in (b'Remy', b'Friday, 09:00', b'private guess'):
                self.assertNotIn(value, path.read_bytes())

    @skipUnless(os.name == 'nt', 'requires a Windows process job')
    def test_disconnected_cli_and_replay(self):
        slot = self.journal.next_slot()
        self.assertEqual(slot['product'], 'rivet')
        with patch('bench.gateway.Client.exchange', side_effect=AssertionError('Unexpected network')):
            captured = panel_trial.capture(self.inv, slot, 'unused')
        self.assertEqual(captured['api']['calls'], 0)
        row = dict(**slot, **captured)
        self.assertEqual(panel_trial.grade(self.inv, row, {}), dict(points=1, passed=True))
        with self.assertRaisesRegex(ValueError, 'offline submission'):
            panel_trial.grade(self.inv, dict(row, reply='Friday, 09:01 - 09:02'), {})
