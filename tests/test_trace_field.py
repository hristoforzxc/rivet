"""Exercise counterbalancing, public receipts and disconnected CLI replay without opening Python test prompts."""

from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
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
from tools import reasoning_eval as evaluation, study_chart, study_report, trace_field as field, trace_trial as trial


class PythonClients(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.private, self.public = self.root / 'journal', self.root / 'public'
        spec = field.sample()
        self.assertEqual(spec['id'], '1455943afd4e49e80b51b0750c22ba71388cf067aa9d26802f457e30587f04ae')
        self.rows = []
        for i, q in enumerate(spec['questions']):
            text = field.trace.TEMPLATE.format(source='def next_number(x): return x + 1', call=f'next_number({i})')
            q['sha256'] = sha256(text.encode()).hexdigest()
            self.rows.append(questions.Question(q['suite'], q['id'], q['suite'], text, str(i + 1)))
        self.enterContext(patch.object(field, 'sample', return_value=spec))
        self.enterContext(patch.object(field.trace, 'check'))
        self.enterContext(patch.object(field.trace, 'inventory', return_value=self.rows))
        src = self.root / 'src'
        engine = evaluation.manifest()
        for name in engine['sources']:
            dest = src / name
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(evaluation.ROOT / name, dest)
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
        self.enterContext(redirect_stdout(StringIO()))
        self.assertEqual(field.freeze(self.private, self.root)['planned'], 200)
        self.plan, self.inv = field.load(self.private, self.root, live=True)
        self.journal = Journal(self.private, self.plan, self.inv)

    def test_balanced_each_source_and_immutable_schedule(self):
        for i, release in enumerate(('crux', 'execution')):
            selected = self.plan['questions'][i::2]
            self.assertEqual(len(selected), 20)
            self.assertTrue(all(q['stratum'] == release for q in selected))
            for pos in range(5):
                names = [s['product'] for s in self.plan['slots'][pos + i * 5::10]]
                self.assertEqual(Counter(names), dict.fromkeys(field.CLIENTS, 4))
        for change in ('source', 'ordering', 'policy', 'time', 'engine'):
            plan = deepcopy(self.plan)
            del plan['id']
            if change == 'source':
                plan['questions'][0]['stratum'] = 'execution'
            elif change == 'ordering':
                plan['slots'].reverse()
            elif change == 'policy':
                plan['slots'][0]['allow_offline'] = False
            elif change == 'time':
                plan['limits']['trace']['seconds'] += 1
            else:
                plan['engine'] = 'c' * 64
            with self.subTest(change=change), self.assertRaises(ValueError):
                field.validate_plan(study._seal(plan))
        with patch.object(field.trace, 'inventory', return_value=[self.rows[0]] * 40):
            with self.assertRaises((ValueError, KeyError)):
                field.load(self.private, self.root, live=True)

    def test_replay_public_data_and_enforce_types_and_declared_plan(self):
        def capture(inv, slot, token):
            q = inv.rows[slot['task']]
            if slot['product'] == 'rivet':
                return offline(q.reference)
            return dict(response(q.reference + ('.0' if q.stratum == 'execution' else '')), elapsed=0.)
        with patch.object(panel_trial, 'capture', side_effect=capture):
            self.assertTrue(panel.run(self.journal, ask=False, limit=9, ceiling=1))
            with self.assertRaisesRegex(ValueError, 'partial'):
                field.export(self.journal, self.public)
            partial = field.export(self.journal, self.root / 'partial', partial=True)
            self.assertEqual(partial['matched'], 1)
            self.assertIsNone(partial['contrasts']['freehand']['holm_p'])
            self.assertTrue(panel.run(self.journal, ask=False, limit=200, ceiling=1))
        j = Journal(self.private, self.plan, self.inv)
        final = field.export(j, self.public)
        self.assertTrue(final['complete'])
        self.assertEqual((final['matched'], final['accepted']), (40, 200))
        self.assertEqual(field.summary(field.read_public(self.public)), final)
        for contrast in final['contrasts'].values():
            self.assertEqual((contrast['wins'], contrast['ties'], contrast['losses']), (20, 20, 0))
            self.assertEqual(contrast['holm_p'], 4 * contrast['exact_p'])
        self.assertEqual(final['products']['rivet']['correct_offline'], 40)
        with patch.object(trial, 'DATA', self.root):
            plan = self.root / 'trace-field-plan.json'
            shutil.copyfile(self.private / 'plan.json', plan)
            view = study_report.read('trace', self.public, expected=final['manifest'])
            self.assertEqual(view['stats'], final)
            self.assertEqual(set(view['sizes']), {'crux', 'execution'})
            self.assertEqual(view['sizes']['execution']['correct']['freehand'], 0)
            self.assertIn('| CRUXEval-O | 20/20 | 20 | 20 | 20 | 20 | 20 |', study_report.markdown(view))
            self.assertIn('CRUXEval-O', study_chart.document(view))
            self.assertNotIn('ZebraLogic', study_chart.document(view))
            self.assertNotIn('BBEH', study_report.markdown(view))
            plan.write_bytes(b'{}')
            with self.assertRaisesRegex(ValueError, 'predeclared'):
                study_report.read('trace', self.public)
        for path in self.public.iterdir():
            self.assertNotIn(b'next_number', path.read_bytes())

    @skipUnless(os.name == 'nt', 'requires a Windows process job')
    def test_real_cli_with_fresh_input_and_no_provider(self):
        slot = self.journal.next_slot()
        self.assertEqual(slot['product'], 'rivet')
        with patch('bench.gateway.Client.exchange', side_effect=AssertionError('Unexpected network')):
            captured = panel_trial.capture(self.inv, slot, 'unused')
        self.assertEqual(captured['api']['calls'], 0)
        row = dict(**slot, **captured)
        self.assertEqual(panel_trial.grade(self.inv, row, {}), dict(points=1, passed=True))
        with self.assertRaisesRegex(ValueError, 'offline submission'):
            panel_trial.grade(self.inv, dict(row, reply='1.0'), {})
