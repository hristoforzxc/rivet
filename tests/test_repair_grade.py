import os
from pathlib import Path
import unittest
from unittest.mock import patch

from bench import study
from tools import repair_grade as grade


def synthetic():
    wrong = 'def add(a, b): return a-b'
    correct = 'def add(a, b): return a+b'
    programs = {
        'good': correct, 'bad': wrong, 'repeat': wrong,
        'error': 'def add(a,b): return 1/0',
        'loop': 'def add(a,b):\n    while True: pass',
        'memory': 'def add(a,b): return bytearray(1024**3)',
        'isolated': ("import os\nassert os.geteuid() == 65534\nassert os.listdir('/sys/class/net') == ['lo']\n"
                     "assert not os.access('/run/cases.json', os.R_OK)\n" + correct),
        'mixed': 'def add(a,b): return a+a',
    }
    task = dict(key='synthetic', entry='add', pack='assert add(3,2)==5',
                plus='import numpy as np\ndef check(candidate):\n    assert candidate(3,3)==6 and np.abs(-6)==6',
                programs=programs)
    return study._seal(dict(cases=[task], limit=grade.LIMIT))


def result(data):
    outcomes = dict(good='pass', bad='assertion', repeat='assertion', error='exception', loop='timeout',
                    memory='memory', isolated='pass')
    return dict(batch=data['id'], python=grade.PYTHON, numpy=grade.NUMPY,
                grades={'synthetic.' + k: [v, v] for k, v in outcomes.items()} |
                       {'synthetic.mixed': ['assertion', 'pass']})


class RepairGraderTests(unittest.TestCase):
    def test_only_exact_identified_verdicts_are_accepted(self):
        data = synthetic()
        expected = result(data)
        self.assertEqual(grade.validate(data, expected), expected)
        for field in ('batch', 'python', 'numpy'):
            with self.assertRaises(ValueError):
                grade.validate(data, {**expected, field: 'other'})
        for key, pair in [('bad', ['pass', 'pass']), ('good', [0, 'pass']), ('error', ['timeout']),
                          ('extra', ['pass', 'pass']), ('loop', ['blank', 'blank'])]:
            changed = result(data)
            changed['grades']['synthetic.' + key] = pair
            with self.assertRaises(ValueError):
                grade.validate(data, changed)
        del expected['grades']['synthetic.good']
        with self.assertRaises(ValueError):
            grade.validate(data, expected)

    @unittest.skipUnless(os.getenv('RIVET_REPAIR_SOURCE'), 'set RIVET_REPAIR_SOURCE for pinned data')
    def test_grade_request_keeps_the_two_suites_separate(self):
        source = Path(os.environ['RIVET_REPAIR_SOURCE'])
        record = grade.batch(source, {'Python/0': {'guided': 'def example(): return False'}})
        task, = record['cases']
        self.assertEqual(set(task['programs']), {'original', 'guided', 'control', 'plus_control'})
        self.assertNotEqual(task['pack'], task['plus'])
        for programs in ({'other': 'bad'}, {'guided': task['programs']['original']}, {'simple': ''}):
            with self.assertRaises(ValueError):
                grade.batch(source, {'Python/0': programs})

    @unittest.skipUnless(os.getenv('RIVET_REPAIR_GUEST'), 'set RIVET_REPAIR_GUEST for isolated Linux grading')
    @patch.object(grade, 'LIMIT', 2)
    def test_guest_is_unprivileged_offline_and_resource_limited(self):
        data = synthetic()
        self.assertEqual(grade.run(os.environ['RIVET_REPAIR_GUEST'], data), result(data))
