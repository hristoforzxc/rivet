"""Check that explanation of a disagreement cannot change a primary grade."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from bench import study
from tools import plan_alternatives as audit, plan_split as split, plan_trial as trial


class PlanningAlternatives(TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.calendar, self.meetings, self.trip = split.SETS
        self.data = {self.calendar: {'slot': {'golden_plan': 'Here is the proposed time: Friday, 14:00 - 15:00'}},
                     self.trip: {'route': {'cities': 'Lima**Quito**Cusco', 'durations': '2**3**1', 'num_cities': 3}}}
        self.view = {'id': 'fixture', 'cross': {s: dict(constraints_only=int(s != self.meetings), original_only=0)
                                                for s in split.SETS}}
        self.run = {'id': 'fixture', 'records': [dict(task=t, suite=s, strict=True, outcome='incorrect',
                                                     answer_sha256='a'*64)
                                                for s, t in zip((self.calendar, self.trip), ('slot', 'route'), strict=True)]}
        self.path = self.folder / 'replay.json'
        study._write(self.path, self.run)
        self.enterContext(patch.object(trial, 'RESULT', self.path))
        self.enterContext(patch.object(audit.report, 'read', return_value=self.view))
        self.enterContext(patch.object(trial, 'measure', return_value=self.run))
        self.enterContext(patch.object(split, 'source', side_effect=lambda folder, suite: self.data[suite]))
        self.score = self.enterContext(patch.object(trial, 'score', side_effect=lambda folder, s, a: {k: [True, True] for k in a}))

    def test_independent_replay_shared_travel_day_and_no_regrading(self):
        before = self.path.read_bytes()
        self.assertEqual(audit.compare(self.folder), {self.calendar: 1, self.trip: 1})
        self.assertEqual(self.score.call_args_list[0].args[2], {'slot': 'Friday, 14:00 - 15:00'})
        self.assertEqual(self.score.call_args_list[1].args[2], {'route': (
            'Days 1-2: Lima.\nDay 2: Fly from Lima to Quito.\nDays 2-4: Quito.\n'
            'Day 4: Fly from Quito to Cusco.\nDays 4-4: Cusco.')})
        self.assertEqual(self.path.read_bytes(), before)
        self.assertTrue(all(r['outcome'] == 'incorrect' for r in self.run['records']))

    def test_inconsistent_or_identical_reference_fails_closed(self):
        self.score.side_effect = lambda folder, s, a: {k: [True, False] for k in a}
        with self.assertRaisesRegex(ValueError, 'both checks'):
            audit.compare(self.folder)
        self.score.side_effect = lambda folder, s, a: {k: [True, True] for k in a}
        self.run['records'][0]['answer_sha256'] = sha256(b'Friday, 14:00 - 15:00').hexdigest()
        with self.assertRaisesRegex(ValueError, 'Different run'):
            audit.compare(self.folder)
        study._write(self.path, self.run, replace=True)
        with self.assertRaisesRegex(ValueError, 'Identical answers'):
            audit.compare(self.folder)

    def test_unaccounted_or_missing_disputes_stop_the_audit(self):
        self.view['cross'][self.meetings]['constraints_only'] = 1
        with self.assertRaisesRegex(ValueError, 'Additional disagreements'):
            audit.compare(self.folder)
        self.view['cross'][self.calendar]['constraints_only'] = 2
        with self.assertRaisesRegex(ValueError, 'Different disagreement count'):
            audit.compare(self.folder)

    def test_invalid_reference_shape(self):
        with self.assertRaisesRegex(ValueError, 'calendar reference'):
            audit.calendar_reference({'golden_plan': 'not a reference'})
        for extra in ({'durations': '1**2'}, {'num_cities': 4}, {'cities': 'Lima**Lima**Cusco'},
                      {'durations': '1**0**1'}):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, 'trip reference'):
                audit.trip_reference({**self.data[self.trip]['route'], **extra})
