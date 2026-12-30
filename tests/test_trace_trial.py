"""Protocol and report tests use replacement outcomes and original examples exclusively."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from bench import questions, study
from tools import reasoning_eval as evaluation, trace_protocol as trace, trace_trial as trial


def records(plan):
    return [dict(task=item['id'], stratum=item['suite'], outcome='correct') for item in plan['questions']]


class PythonTrial(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = evaluation.manifest()
        cls.plan = trial.sampling(cls.engine)

    def test_validation_reconstructs_every_field_and_enforces_order(self):
        data = trial.build(self.engine, records(self.plan))
        self.assertEqual(trial.validate(data, self.engine)['summary']['crux']['all']['total'], 800)
        for change in ('swapped', 'extra', 'dropped', 'status', 'sample', 'engine', 'outcome', 'type'):
            forged = deepcopy(data)
            del forged['id']
            rows = forged['records']
            if change == 'swapped':
                rows[37], rows[15] = rows[15], rows[37]
            elif change == 'extra':
                rows[2]['text'] = 'forbidden'
            elif change == 'dropped':
                rows.pop()
            elif change == 'status':
                rows[8]['outcome'] = 'omitted'
            elif change == 'sample':
                forged['plan'] = 'e' * 64
            elif change == 'engine':
                forged['engine'] = 'd' * 64
            elif change == 'outcome':
                rows[123]['outcome'] = 'error'
            elif change == 'type':
                forged['summary']['crux']['all']['outcomes']['error'] = False
            with self.subTest(change=change), self.assertRaises(ValueError):
                trial.validate(study._seal(forged), self.engine)

    def test_distinct_keeps_first_and_all_outcomes_count(self):
        rows = records(self.plan)
        seen = set()
        for info, r in zip(self.plan['questions'], rows):
            if info['sha256'] in seen:
                r['outcome'] = 'incorrect'
            seen.add(info['sha256'])
        for idx, outcome in enumerate(('needs_model', 'incorrect', 'error')):
            rows[idx]['outcome'] = outcome
        view = trial.build(self.engine, rows)['summary']
        self.assertEqual(view['crux']['all'], dict(total=800, local=798, outcomes=dict(correct=797, incorrect=1,
                                                                                     needs_model=1, error=1)))
        self.assertEqual(view['execution']['all']['outcomes']['incorrect'], 1)
        self.assertEqual(view['execution']['distinct']['outcomes']['incorrect'], 0)
        self.assertEqual(view['execution']['distinct']['total'], 478)
        for key in ('tools/trace_protocol.py', 'tools/trace_trial.py', 'benchmarks/016/trace-plan.json'):
            different = deepcopy(self.engine)
            different['sources'][key] = 'e' * 64
            with self.assertRaisesRegex(ValueError, 'changed'):
                trial.build(different, rows)

    def test_end_to_end_on_stand_in_release_with_no_network(self):
        here = Path(self.enterContext(TemporaryDirectory()))
        lock, out = here / 'engine.json', here / 'trial.json'
        study._write(lock, self.engine)
        args = ['--data', str(here), '--result', str(out), '--engine', str(lock)]
        prompt = trace.TEMPLATE.format(source='def shift(n): return n + 4', call='shift(10)')
        examples = [questions.Question(q['suite'], q['id'], q['suite'], prompt, '14')
                    for q in self.plan['questions']]
        examples[5] = questions.Question('crux', 'crux-5', 'crux', prompt, '14.0')
        examples[6] = questions.Question('crux', 'crux-6', 'crux', 'Variable definition missing', 'no')
        self.enterContext(patch.object(trace, 'check', return_value=self.plan))
        self.enterContext(patch.object(trace, 'protocol', return_value=self.plan))
        loader = self.enterContext(patch.object(trace, 'inventory', return_value=examples))
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch('bench.panel.credential', side_effect=AssertionError('No credentials')))
        self.assertEqual(trial.main(['run', *args]), 0)
        loader.assert_called_once_with(here, labels=True)
        data = trial.report(out, lock)
        self.assertEqual(data['summary']['crux']['all']['outcomes'], dict(correct=798, incorrect=1,
                                                                           needs_model=1, error=0))
        self.assertNotIn('shift', out.read_text(encoding='utf8'))
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            trial.main(['run', *args])
        self.assertEqual(trial.main(['check', *args]), 0)
        self.assertEqual(trial.main(['report', *args]), 0)
        original = out.read_bytes()
        changed = json.loads(original)['records']
        changed[4]['outcome'] = 'incorrect'
        out.write_bytes(study._bytes(trial.build(self.engine, changed)) + b'\n')
        with self.assertRaisesRegex(ValueError, 'crux-4'):
            trial.main(['check', *args])
        lock.write_bytes(b'{}')
        with self.assertRaisesRegex(ValueError, 'changed'):
            trial.measure(here, lock)
