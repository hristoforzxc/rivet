"""Check sign, precision and permutations against independent date/time operations."""

from datetime import datetime, timedelta, timezone
from random import Random
from unittest import TestCase

from rivet import calculation, dates


class TemporalOrder(TestCase):
    def test_forward_and_retrospective_dates_are_distinct(self):
        for years in (1, 18, 37, 99):
            ahead = f'It was established on 2020-09-18. In what year will they celebrate their {years}th anniversary?'
            past = f'Their {years}th anniversary is 2020-09-18. In what year were they established?'
            self.assertEqual(dates._calendar(ahead), 2020 + years)
            self.assertEqual(dates._calendar(past), 2020 - years)
        self.assertIsNone(dates._calendar('The 8th anniversary was 2020-09-18. What year was that?'))
        self.assertEqual(dates._calendar('The pass expires on 2020-02-27. What date is 3 days from expiry?'),
                         '2020-03-01')
        self.assertIsNone(dates._calendar('The pass was sold on 2020-02-27. What date is 3 days from expiry?'))

    def test_compare_ages_in_either_order(self):
        prefix = 'Bo was born on 2024-03-02 and Ana was born on 2024-02-28. How many days is '
        for query in ('Ana older than Bo?', 'Bo younger than Ana?'):
            self.assertEqual(dates._calendar(prefix + query), 3)
        for query in ('Bo older than Ana?', 'Ana older than Lee?', 'Ana older than Ana?'):
            self.assertIsNone(dates._calendar(prefix + query))

    def test_duration_across_zones_matches_aware_datetimes(self):
        rng = Random(5)
        for _ in range(250):
            zone_a, zone_b = [timezone(timedelta(minutes=rng.randrange(-48, 57)*15)) for _ in range(2)]
            departure = datetime(2024, 8, 9, rng.randrange(24), rng.randrange(60), rng.randrange(60), tzinfo=zone_a)
            h, m, s = rng.randrange(120), rng.randrange(60), rng.randrange(60)
            stamp = (departure + timedelta(hours=h, minutes=m, seconds=s)).astimezone(zone_b)
            day = (stamp.date() - departure.date()).days
            expected = ('same_day' if not day else f'{day:+d}') + stamp.strftime(', %H:%M:%S')
            query = (f'A train leaves at {departure:%H:%M:%S} (24hr) UTC{departure:%z} and arrives '
                     f'{h}:{m}:{s} (hh:mm:ss) later. What time is it in UTC{stamp:%z}?')
            self.assertEqual(dates._zone(query), expected, query)

    def test_unparsed_duration_is_never_zero(self):
        for delay in ('2 days later', '11:69:05 later', '05:30 later and 00:12 later', '3 hours earlier'):
            q = f'What time is it in location B if I leave at 4 PM UTC+0000 and arrive {delay} in UTC+0330?'
            self.assertIsNone(dates._zone(q))
        self.assertEqual(dates._elapsed('It ended at 1:05 AM and started at 11:45 PM on the prior day. '
                                        'Assume the end to be on the next day.'), (1, 20, 0))

    def test_weekday_with_and_without_a_clock(self):
        for hour in range(24):
            for duration in (1, 12, 25, 174, 589):
                now = datetime(2000, 1, 3, hour, 57)
                text = f'If it is {hour}:57 (24hr) on Monday, what day will it be {duration} hours from now?'
                self.assertEqual(dates._weekday(text), dates._DAYS[(now + timedelta(hours=duration)).weekday()])
        self.assertEqual(dates._weekday('If it is Friday, what day is it 20 hours from now? Reply unanswerable '
                                        'if ambiguous.'), 'unanswerable')

    def test_possessive_letter_is_not_a_variable(self):
        prompt = ("Let the answer to Question1 be X.\nQuestion1: I was born on 2020-03-07. What is my age in "
                  "days on 2020-03-15?\nLet X' = X + 3.\nQuestion2: It is X':25 (24hr) in Location A's "
                  "timezone UTC+0600. What is the time in Location B UTC-0700?")
        self.assertEqual(calculation.inspect(prompt).value, '-1, 22:25')
        self.assertIsNone(calculation.inspect(prompt.replace("X':25", "U':25")))

    def test_strict_cutoff_keeps_ties_out_and_checks_precision(self):
        prefix = 'Ben, Kai, Ana have their exams at (times): 08:10 AM; 8:30 AM; 8 AM respectively. '
        for word, expected in [('after', '[Kai]'), ('before', '[Ana]')]:
            self.assertEqual(dates._rank(prefix + f'Find those strictly {word} the cut-off time of 08:10 AM.'),
                             expected)
        self.assertEqual(dates._rank(prefix + 'Find those strictly after the cutoff time of 09 AM.'), '[]')
        with self.assertRaises(ValueError):
            dates._rank(prefix + 'Find those strictly after the cut-off time of tomorrow.')
        self.assertIsNone(dates._rank(prefix.replace('8 AM', '8:30 AM') + 'Arrange them in ascending order.'))
        self.assertIsNone(dates._rank(prefix.replace('8 AM', 'on 2020-04-07 at 8 AM') + 'Arrange in ascending order.'))

    def test_calendar_cutoff_respects_mixed_orders_and_missing_day(self):
        text = ('Ben, Kai, Ana have their exams at the following date/times( separated by ;): '
                'on 18-06-2021 at 3 PM; in June 2021; and on 06-23-2021 at 2 AM respectively. '
                'Find those strictly before the cut off date/time of 2021-06-21 03:00 (24hr). '
                'Assume the earliest value for missing dates.')
        self.assertEqual(dates._rank(text), '[Ben, Kai]')
        for bad in (text.replace('earliest', 'latest'), text.replace('in June 2021', 'on 06-02-2021 at 2 AM'),
                    text.replace('2 AM', '2 AM UTC'), text.replace('3 PM', '3 PM tomorrow')):
            with self.assertRaises(ValueError):
                dates._rank(bad)
