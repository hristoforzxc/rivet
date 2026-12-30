"""End-to-end checks on independent questions, not dataset records."""

from dataclasses import replace
from threading import Event
import unittest
from unittest.mock import patch

from rivet import answer, calculation, constraints, plan_text


SLOT = """Schedule a meeting for Ana and Mo for 45 minutes between 08:15 and 16:45 on Monday or Tuesday.
Ana is busy on Monday during 08:00 to 09:15, 09:40 to 16:10, Tuesday during 11:15 to 12:00.
Mo has meetings on Tuesday during 9:40 to 11:30.
Mo cannot meet on Tuesday before 09:00. Find the earliest time."""
VISIT = """Meet as many friends as possible.
Travel times in minutes:
Home to North Pier: 8.
North Pier to Home: 22.
North Pier to Cafe: 3.
Cafe to North Pier: 24.
Home to Cafe: 20.
Cafe to Home: 6.
You arrive at Home at 11:45AM. Jane will be at North Pier from 12:00PM to 12:15PM.
You'd like to meet Jane for a minimum of 15 minutes. Kai will be at Cafe from 12:10PM to 12:30PM.
You'd like to meet Kai for a minimum of 12 minutes.
Your response should start with 'SOLUTION:'."""
TRIP = """You plan to visit 3 cities for 8 days in total. You only take direct flights to commute between cities.
You would like to visit Blue Bay for 4 days. You have to attend a workshop in Blue Bay between day 2 and day 5.
You want to spend 4 days in East. You plan to stay in West for 2 days.
Direct flights:
from West to Blue Bay, East and Blue Bay.
Find a trip plan."""


class PlanningText(unittest.TestCase):
    def local(self, task):
        with patch('rivet.answer.Client', side_effect=AssertionError('unexpected provider')):
            result = answer.answer(task, local_first=True)
        self.assertEqual((result['skill'], result['model'], result['usage']['calls']), ('plan', None, 0))
        self.assertEqual(result['format_warnings'], [])
        return result['answer']

    def test_earliest_time_intersects_every_calendar_and_preference(self):
        self.assertEqual(self.local(SLOT), 'Tuesday, 12:00 - 12:45')
        self.assertEqual(self.local(SLOT.replace('09:00.', '08:55.')), 'Tuesday, 08:55 - 09:40')
        self.assertEqual(self.local(SLOT.replace('09:00.', '08:55. Tuesday after 09:40.')),
                         'Tuesday, 08:55 - 09:40')
        self.assertEqual(self.local(SLOT.replace('08:15', '08:00').replace('45 minutes', '30 minutes')),
                         'Monday, 16:10 - 16:40')

    def test_asymmetric_trip_and_midday_boundary(self):
        self.assertEqual(self.local(VISIT), '''SOLUTION:
You start at Home at 11:45AM.
You travel to North Pier in 8 minutes and arrive at 11:53AM.
You wait until 12:00PM.
You meet Jane for 15 minutes from 12:00PM to 12:15PM.
You travel to Cafe in 3 minutes and arrive at 12:18PM.
You meet Kai for 12 minutes from 12:18PM to 12:30PM.''')
        self.assertNotIn('meet Kai', self.local(VISIT.replace('12 minutes', '13 minutes')))
        self.assertIn('12:00AM', self.local(VISIT.replace('11:45AM', '12:00AM')))

    def test_all_stays_and_directed_links(self):
        self.assertEqual(self.local(TRIP), '''Days 1-2: West.
Day 2: Fly from West to Blue Bay.
Days 2-5: Blue Bay.
Day 5: Fly from Blue Bay to East.
Days 5-8: East.''')
        self.assertIsNone(calculation.for_prompt(TRIP.replace('from West to Blue Bay', 'from Blue Bay to West')))

    def test_decline_ambiguity_missing_information_and_unsupported_clauses(self):
        cases = [SLOT.replace('Mo has', 'Ana has'), SLOT.replace('Mo cannot', 'Lou cannot'),
                 SLOT.replace('08:15', '08:66'), SLOT.replace('9:40', '19:40'),
                 SLOT.replace('45 minutes', '45 or 60 minutes'), SLOT.replace('Mo has', 'Mo might have'),
                 SLOT.replace('Monday or Tuesday', 'Monday'), VISIT.replace('12:10PM', '13:10PM'),
                 VISIT.replace('meet Jane', 'meet Jennifer'), VISIT.replace('Cafe to Home: 6.', ''),
                 VISIT.replace('Home to Cafe: 20.', 'Home to Cafe: 20.\nHome to Cafe: 3.'),
                 TRIP.replace('8 days', '7 days'), TRIP.replace('West for 2', 'East for 2'),
                 TRIP.replace('in Blue Bay between', 'in South between'),
                 TRIP.replace('day 5.', 'day 9.'), TRIP.replace('East and', 'East or')]
        for task in cases:
            with self.subTest(task=task[:42]):
                self.assertIsNone(calculation.for_prompt(task))
        for task in (SLOT, VISIT, TRIP):
            for suffix in ('\nReturn JSON.', '\nExplain.', ' Avoid Tuesdays.', '\nNo tools.', '\n' + task):
                self.assertIsNone(calculation.for_prompt(task + suffix))
            self.assertIsNone(calculation.for_prompt('~~~\n' + task + '\n~~~'))

    def test_no_cross_request_replay_or_unchecked_output(self):
        for task in (SLOT, VISIT, TRIP):
            item = calculation.for_prompt(task)
            self.assertIsNotNone(item)
            request = constraints.directives(task)
            self.assertEqual(calculation.direct_result(task, request, item), item.value)
            self.assertIsNone(calculation.direct_result(task + '\n> quote', request, item))
            self.assertIsNone(calculation.direct_result(task, request + 'x', item))
            self.assertIsNone(calculation.direct_result(task, request, replace(item, value=item.value + 'x')))
            self.assertIsNone(calculation.direct_result(task, request,
                                                       calculation.Calculation(item.method, item.facts, item.value)))
            cancel = Event()
            cancel.set()
            self.assertIsNone(calculation.for_prompt(task, cancel=cancel))
            self.assertIsNone(calculation.for_prompt(task, seconds=0))

    def test_format_and_skill(self):
        self.assertIn('travel', answer._guidance('plan'))
        self.assertIsNone(plan_text.solve('What time is it in London?'))
        self.assertEqual(answer.choose_skill('Schedule a meeting with Pat from the attached calendar.'), 'plan')
        self.assertEqual(answer.choose_skill('Составь маршрут поездки по этим городам.'), 'plan')
        self.assertEqual(answer.choose_skill(TRIP, visual=True), 'read-chart')
        self.assertNotEqual(answer.choose_skill('How many days in a year?'), 'plan')
        self.assertEqual(answer.choose_skill('Write exactly 60 words about direct flights.'), 'constrained-writing')
        self.assertEqual(answer.choose_skill('Find a trip plan.\n(A) Rome\n(B) Lima\n(C) Seoul'), 'choose')

    def test_optional_plain_text_formats_are_scoped_and_complete(self):
        for task, kind in ((SLOT, 'slot'), (VISIT, 'tour'), (TRIP, 'trip')):
            formatted = task + '\n\n' + plan_text.FORMATS[kind]
            self.assertEqual(self.local(formatted), self.local(task))
            self.assertIsNone(calculation.for_prompt(formatted + ' Then explain.'))
            for other, style in plan_text.FORMATS.items():
                if other != kind:
                    self.assertIsNone(calculation.for_prompt(task + '\n' + style))

    def test_reject_case_aliases_and_malformed_requests(self):
        for task in (SLOT.replace('Mo ', 'ana '), VISIT.replace('Kai', 'JANE'), TRIP.replace('West', 'EAST'),
                     'Meeting for 12 minutes', 'Meet as many friends as possible.',
                     'You are an expert at scheduling meetings.', 'Find a trip plan.' + ' ' * 48_000,
                     VISIT.replace('11:45AM', '0:30PM'), SLOT.replace('09:15', '24:00')):
            self.assertIsNone(plan_text.solve(task))

    def test_compact_shared_calendar_in_two_languages(self):
        ru = '''Встреча на 35 минут
Среда 08:00–10:00
Анна занята 08:20–09:00, 09:25–10:00
Ким свободен
Четверг 09:00–17:00
Ким занят 09:00–10:15
Анна занята 10:30–11:00, 13:00–14:00'''
        self.assertEqual(self.local(ru), 'Четверг, 11:00 - 11:35')
        en = '''Meeting for 35 minutes
Thursday 09:00-17:00
Lee busy 09:00-10:15
Sam busy 10:30-11:00, 13:00-14:00'''
        self.assertEqual(self.local(en), 'Thursday, 11:00 - 11:35')
        for change in (ru.replace('Ким свободен', ''), ru.replace('Ким занят', 'Анна занята'),
                       ru.replace('Четверг', 'Среда'), ru.replace('Среда', 'Ноябрь'),
                       ru.replace('Ким свободен', 'Ким свободен до 09:30'), ru + '\nПосле обеда нельзя.'):
            self.assertIsNone(calculation.for_prompt(change))

    def test_checked_long_schedule_and_no_location_override(self):
        places = ['Depot'] + ['North Waterfront Convention Center Building ' + chr(65+i) for i in range(12)]
        travel = [f'{a} to {b}: 2.' for a in places for b in places if a != b]
        jobs = [f'P{i} is at {p} from {i+7}:00 to {i+7}:55. Meet P{i} for 20 minutes.'
                for i, p in enumerate(places[1:])]
        task = '\n'.join(['Meet as many people as possible.', 'Travel times in minutes:', *travel,
                          'You start at Depot at 06:00.', *jobs])
        result = self.local(task)
        self.assertGreater(len(result), 1800)
        self.assertEqual(result.count('You meet '), 12)
        self.assertIsNone(calculation.for_prompt(task + '\nYou start at Airport at 06:30.'))
