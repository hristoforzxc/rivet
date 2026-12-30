"""Check the offline trial boundary, complete accounting and independent plan replay."""

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, call

from bench import study
from tools import plan_grade as grade, plan_split as split, plan_trial as trial


CALENDAR = '''TASK: You need to schedule a meeting for Jo and Li for half an hour between the work hours of 8:00 to 11:00 on either Monday or Tuesday.
Here are the existing schedules for everyone during the days:
Jo has meetings on Monday during 8:00 to 10:30, Tuesday during 9:00 to 9:30;
Li has no meetings the whole week.
Li cannot meet on Monday after 10:30. Tuesday before 8:30. Find a time that works for everyone.
SOLUTION:'''
TOUR = '''SOLUTION:
You start at Library at 11:40AM.
You travel to Bank in 12 minutes and arrive at 11:52AM.
You wait until 12:00PM.
You meet Mia for 45 minutes from 12:00PM to 12:45PM.'''
INPUT = {'constraints': [['Library', '11:40AM'], ['Mia', 'Bank', '12:00PM to 1:00PM', 45]],
         'dist_matrix': {'Bank': {'Library': 18}, 'Library': {'Bank': 12}}}
ROUTE = '''Days 1-3: A.
Day 3: Fly from A to B.
Days 3-6: B.
Day 6: Fly from B to C.
Days 6-8: C.'''
TRIP = {'cities': 'C**B**A', 'durations': '3**4**3',
        'prompt_0shot': 'You plan to visit 3 European cities for 8 days in total. You want to meet a friend in B '
                        'between day 3 and day 6. Here are the cities that have direct flights:\nA and B, B and C.'}


class IndependentChecks(unittest.TestCase):
    def test_calendar_alternative_minutes_continuations_clipping_and_priority(self):
        for clock in ('Tuesday, 08:30 - 09:00', 'Tuesday, 09:30 - 10:00', 'Tuesday, 10:30 - 11:00'):
            self.assertTrue(grade.feasible_slot(clock, CALENDAR))
        early = CALENDAR.replace('Find a time', 'The group would like to meet at their earliest availability. Find a time')
        self.assertTrue(grade.feasible_slot('Tuesday, 08:30 - 09:00', early))
        self.assertFalse(grade.feasible_slot('Tuesday, 10:30 - 11:00', early))
        for response in ('Tuesday, 8:00 - 8:30', 'Monday, 10:30 - 11:00', 'Tuesday, 11:00 - 11:30',
                         'Tuesday, 08:31 - 09:01', 'Tuesday, 09:31 - 10:00', 'Monday, 08:30 - 09:00',
                         'Monday, 08:30 - 09:00 or Tuesday, 08:30 - 09:00'):
            self.assertFalse(grade.feasible_slot(response, CALENDAR), response)

    def test_tour_must_replay_including_time_and_end_of_plan(self):
        self.assertTrue(grade.full_tour(TOUR, INPUT, 1))
        for text in (TOUR.replace('11:52', '11:51'), TOUR.replace('12 minutes', '18 minutes'),
                     TOUR.replace('45 minutes', '20 minutes'), TOUR.replace('12:45PM', '12:46PM'),
                     TOUR.replace('12:00PM', '12:00AM'), TOUR.replace('at Library', 'at Bank'),
                     TOUR.replace('Mia', 'Eva'), TOUR + '\nYou wait until 12:00PM.', TOUR + '\nUnknown suffix.',
                     TOUR + '\n' + TOUR.splitlines()[-1], TOUR.split('\nYou wait')[0]):
            self.assertFalse(grade.full_tour(text, INPUT, 1))
        self.assertFalse(grade.full_tour(TOUR, INPUT, 2))

    def test_itinerary_accepts_an_alternate_permutation_but_checks_every_date_and_link(self):
        self.assertTrue(grade.full_itinerary(ROUTE, TRIP))
        for text in (ROUTE.replace('1-3', '1-2'), ROUTE.replace('Day 6:', 'Day 5:'), ROUTE.replace('B to C', 'A to C'),
                     ROUTE.replace('Days 3-6: B', 'Days 3-6: A'), ROUTE + '\nDays 8-9: D.', ROUTE.split('\nDay 6:')[0]):
            self.assertFalse(grade.full_itinerary(text, TRIP))
        for before, after in (('day 3', 'day 2'), ('day 6', 'day 7'), ('8 days', '9 days'),
                              ('A and B', 'from B to A'), ('B and C', 'A and C')):
            self.assertFalse(grade.full_itinerary(ROUTE, dict(TRIP, prompt_0shot=TRIP['prompt_0shot'].replace(before, after))))

    def test_changed_evaluator_never_runs(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (folder/'evaluate_trip_planning.py').write_text('raise AssertionError()', encoding='utf8')
        with self.assertRaisesRegex(ValueError, 'Unexpected Natural Plan'):
            grade.evaluator(folder, split.SETS[2])


class TrialAccounting(unittest.TestCase):
    def test_only_unmodified_prompt_reaches_inference_and_all_failures_count(self):
        cases = [(split.SETS[0], dict(task=str(i), size='2p', group='first'), f'raw {i}\n ') for i in range(4)]
        run = Mock(side_effect=['answer', trial.routing.NeedsModel, ValueError('private'), ''])
        records, answers = trial.predict(cases, run)
        self.assertEqual(run.call_args_list, [call(text) for _, _, text in cases])
        self.assertEqual([r['outcome'] for r in records], [None, 'needs_model', 'error', 'error'])
        self.assertEqual(answers[split.SETS[0]], {'0': 'answer'})
        for token in ('answer"', 'raw ', 'private'):
            self.assertNotIn(token, json.dumps(records))
        def no_child(_):
            subprocess.Popen(['not-allowed'])
        self.assertEqual(trial.predict(cases[:1], no_child)[0][0]['outcome'], 'error')

    def test_records_are_sealed_complete_ordered_and_redacted(self):
        engine = trial.evaluation.manifest()
        plan = trial.sampling(engine)
        rows = [dict(task=q['task'], suite=s, size=q['size'], group=q['group'], outcome='needs_model',
                     strict=False, answer_sha256=None) for s in split.SETS for q in plan['questions'][s]
                if q['group'] in trial.ROUNDS]
        rows[1].update(outcome='incorrect', strict=True, answer_sha256='a'*64)
        result = trial.build(plan, engine, rows)
        self.assertEqual(len(result['records']), 3240)
        self.assertEqual(result['summary'][split.SETS[0]]['all'], dict(total=900, strict=1, outcomes=dict(
            correct=0, incorrect=1, needs_model=899, error=0)))
        for bad in (rows[:-1], rows+[rows[0]], rows[::-1], [rows[1]]+rows[1:],
                    [dict(rows[0], strict=True)]+rows[1:], [dict(rows[0], prompt='x')]+rows[1:],
                    [dict(rows[0], outcome='correct')]+rows[1:]):
            with self.assertRaises(ValueError):
                trial.build(plan, engine, bad)
        with self.assertRaises(ValueError):
            trial.build(plan, engine, rows, ('reserve',))
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        study._write(folder/'result.json', result)
        study._write(folder/'lock.json', engine)
        self.assertEqual(trial.report(folder/'result.json', folder/'lock.json')['id'], result['id'])
        modified = deepcopy(result)
        modified['summary'][split.SETS[0]]['all']['strict'] += 1
        del modified['id']
        study._write(folder/'bad.json', study._seal(modified))
        with self.assertRaises(ValueError):
            trial.report(folder/'bad.json', folder/'lock.json')

    @unittest.skipUnless(os.getenv('RIVET_PLAN_SOURCE'), 'Set RIVET_PLAN_SOURCE to run the pinned evaluators')
    def test_development_group_only_uses_all_three_original_graders(self):
        result = trial.measure(Path(os.environ['RIVET_PLAN_SOURCE']), development=True)
        self.assertEqual(len(result['records']), 180)
        self.assertEqual({row['group'] for row in result['records']}, {'development'})
        for name, n in zip(split.SETS, (50, 50, 80), strict=True):
            stats = result['summary'][name]['all']
            self.assertEqual(stats['total'], n)
            self.assertEqual(stats['strict'], n)
            self.assertGreaterEqual(stats['outcomes']['correct'], 0.9*n)
            self.assertEqual(stats['outcomes']['error'], 0)
