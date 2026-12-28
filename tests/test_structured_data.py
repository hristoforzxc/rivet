"""Checks against constructed calendars, drawings, inventories and tables."""

from datetime import date, timedelta
import random
from unittest import TestCase

from rivet import calculation, collections_log, dates, geometry, paths, quantities, schedules, tables


class Calendars(TestCase):
    def test_month_end_leap_day_and_day_order(self):
        leap = date(2024, 2, 29)
        self.assertEqual(dates.shift(date(2024, 1, 29), 1, 'month'), leap)
        self.assertEqual(dates.shift(leap, -2, 'week'), leap - timedelta(days=14))
        for current, amount, unit in [(leap, 1, 'year'), (date(2024, 1, 31), 1, 'month')]:
            with self.assertRaises(dates.InvalidDate):
                dates.shift(current, amount, unit)
        self.assertEqual(dates._read_date('29/02/2024', 'dm'), leap)
        self.assertEqual(dates._read_date('2024-Feb-29', None), leap)
        self.assertEqual(dates._read_date('Feb 29, 2024', None), leap)
        self.assertEqual(dates._write_date(leap, '2023-Apr-28', None), '2024-Feb-29')
        self.assertEqual(dates._calendar('Today is 04/05/2024. What is 1 day from now in dd/mm/yyyy?'), '05/05/2024')
        self.assertEqual(dates._calendar('Today is 04/05/2024. What is 1 day from now in mm/dd/yyyy?'), '04/06/2024')
        with self.assertRaises(ValueError):
            dates._order(['13/01/2023', '01/14/2023'])
        for token in ('12/05/2020', '2023-02-29', '13/12-2022', '2024-13-12', 'January 34, 2024'):
            with self.assertRaises(ValueError):
                dates._read_date(token, None)

    def test_midnight_offsets_and_duration(self):
        for stamp, seconds in [('12:01 AM', 60), ('12 PM', 43200), ('23:59:59 (24hr)', 86399)]:
            self.assertEqual(dates._clock(dates._CLOCK.fullmatch(stamp)), seconds)
        for stamp in ('00 AM', '24:00 (24hr)', '1:60 PM', '04:30:61 AM'):
            with self.assertRaises(ValueError):
                dates._clock(dates._CLOCK.fullmatch(stamp))
        self.assertEqual(dates._zone('What time is 12:10 AM UTC+0530 in UTC+0100?'), '-1, 19:40')
        self.assertEqual(dates._zone('What time is 11:40 PM UTC-0300 in UTC+0330?'), '+1, 06:10')
        self.assertIsNone(dates._zone('What time is 11:40 PM UTC-0300 in UTC+1430?'))
        self.assertEqual(dates._elapsed('started 11:55 PM and finished at 01:05 AM the next day'), (1,10,0))
        self.assertEqual(dates._elapsed('started 7 AM and finished at 8 AM the next day'), (25,0,0))
        self.assertIsNone(dates._elapsed('started 11 PM and finished at 01 AM'))
        self.assertEqual(dates._elapsed('average time 0:40:00 and 1:30:00'), (1,5,0))
        with self.assertRaises(ValueError):
            dates._elapsed('average time 0:00:00 and 0:00:01')

    def test_substitutions_are_ordered_and_unbound_or_negative_numbers_never_wrap(self):
        q = ("Let the answer to Question1 be X.\nQuestion1: I was born on 2020-02-25. "
             "What is my age in days on 2020-03-01?\nLet X' = X - 1.\n"
             "Question2: If today is Friday, what day of the week is it X' days from now?")
        self.assertEqual(calculation.inspect(q).value, 'Tuesday')
        self.assertEqual(calculation.inspect(q).facts['bindings'], {'X':5, "X'":4})
        for bad in (q.replace('X - 1', 'X - 8'), q.replace('X - 1', 'Y - 1'),
                    q.replace('Question2:', 'Question3:'), q.replace("X' days", "Z' days")):
            self.assertIsNone(calculation.inspect(bad))
        self.assertIsNone(calculation.inspect(q.split('Question2')[0]).value)

    def test_availability_against_minute_by_minute_search(self):
        rng = random.Random(83972)
        for _ in range(20):
            people, calendars = [], []
            for j in range(3):
                free = {m for m in range(540, 1020) if rng.randrange(9) > 0}
                before, after = rng.randrange(3), rng.randrange(3)
                offset, maximum = 30*j, rng.randrange(3,45)
                calendars.append((free,before,after,offset,maximum))
                people.append(schedules.Window(sum(1<<m for m in free), offset=offset, maximum=maximum,
                                               before=before, after=after))
            expected = {}
            for start in range(0,1440,30):
                for size in range(1,46):
                    if all(size <= cap and set(range(start+z-b, start+z+size+a)) <= f
                           for f,b,a,z,cap in calendars):
                        expected[start] = size
                    else:
                        break
            best = max(expected.values(), default=0)
            self.assertEqual(schedules.longest({'M': people}), (best,[('M',s) for s,v in expected.items() if v==best]))

    def test_schedule_checks_every_day_and_ties(self):
        line = 'Free only at the following times: from 10:00 to 11:10'
        rows = '\n'.join(day + ': ' + line for day in schedules._DAYS)
        q = ('Ira and Max work from 9 to 5 their local time on weekdays.\n' +
             ''.join(f"The schedule for {name}'s week in their local time is as follows:\n{rows}\n"
                     for name in ('Ira', 'Max')) +
             'Let X be the length of the longest meeting starting on the hour or half hour. '
             'Y is the number of possible options. Compute X and Y.')
        self.assertEqual(calculation.inspect(q).value, '70, 5')
        self.assertIsNone(calculation.inspect(q.replace('Friday: '+line, '', 1)))
        with self.assertRaises(ValueError):
            schedules._intervals(line + ', from 11:00 to 11:40', 0)
        w = schedules.Window(schedules._span(540, 600) | schedules._span(605,635), missed=5)
        self.assertEqual(w.duration(540), 95)


class DrawingAndMaps(TestCase):
    def test_crossing_a_stroke_is_distinct_from_joining_at_a_shared_endpoint(self):
        path = 'M 0 0 L 3 0 L 3 3 L 0 3 Z M -1 1 L 4 1'
        self.assertEqual(geometry.polygons(path), {'rectangle': 2})
        self.assertEqual(geometry.polygons(path, endpoints_only=True), {'square': 1})
        query = ('SVG path element: ' + path + ' . Select the shapes:\n1. square\n'
                 '2. rectangle that is not a square\n3. right triangle\n(A) only 1\n(B) only 3')
        result = geometry.drawing(query)
        self.assertIsNone(result.value)
        self.assertEqual(result.facts['joining_only_shared_endpoints'], {'matched_labels': ['1'], 'options': ['(A)']})
        result = geometry.drawing(query + '\n(C) only 2')
        self.assertEqual(result.value, '(C)')
        self.assertNotIn('joining_only_shared_endpoints', result.facts)
        self.assertIsNone(geometry.drawing(query + '\n(A) only 2'))

    def test_shapes_are_undirected_and_collinear_nodes_are_removed(self):
        for path, shapes in [('M 0 0 L 1,0 L 2 0 L 2 2 L 0 2 Z', {'square':1}),
                             ('M 0 0 L 0 2 L 5 2 L 5 0 Z', {'rectangle':1}),
                             ('M 0 0 L 4 0 L 2 3 Z', {'non-right triangle':1}),
                             ('M 0 0 L 4 0 L 4 4 L 0 4 Z M 0 0 L 4 4', {'right triangle':2}),
                             ('M0,0 L1,1 M10,10 L9,9 M5,9 L9,5', {})]:
            self.assertEqual(geometry.polygons(path), shapes)

    def test_svg_never_interprets_document_markup_or_partial_commands(self):
        for path in ('<svg/>', 'M 1 1 l 0 2', 'M 0 0 Q 0 1 4 4 Z', 'L 1 1 L 2 1 L 1 2 Z',
                     'M 0 0 L 2 0 L 0 2 Z garbage', 'M 0 0 L 0.00001 0 L 2 1 Z',
                     'M 0 0 ' + 'L 1 2 L 0 0 ' * 83):
            with self.assertRaises(ValueError):
                geometry.polygons(path)
        q = ('SVG path element: M 0 0 L 1 0 L 1 1 L 0 1 Z . Select the shapes:\n'
             '1. right triangle\n2. square with no diagonals drawn\n(A) only 2\n(B) only 1')
        self.assertEqual(geometry.drawing(q).value, '(A)')
        self.assertIsNone(geometry.drawing(q + '\n(C) only 2').value)

    def test_walk_checks_landmark_consistency_and_translations(self):
        q = ('A rhombus tile map. Initially, you are positioned at the corner, where you find a bike. '
             'You move up-left by one step and see a hat. You move down-right by one step. What will you find?')
        self.assertEqual(calculation.inspect(q).value, 'bike')
        self.assertIsNone(calculation.inspect(q.replace('one step. What', 'one step and see a hat. What')))
        self.assertEqual(paths._translate([{(0, 0): 'car', (1,1):'bird'}, {(7,7):'car'}], True)[(8,8)], 'bird')
        with self.assertRaises(ValueError):
            paths._translate([{(0,0): 'car'}, {(0,0):'leaf'}], True)

    def test_tree_rejects_cycles_and_contradictions(self):
        q = ('pine has two children: leaf and root. leaf has two children: red and orange. '
             'root has two children: one and two. What are the cousins of red?')
        self.assertEqual(calculation.inspect(q).value, 'one, two')
        for bad in ('red has two children: pine and apple. ', 'pine has no children. ',
                    'pine has no grandchildren. ', 'oak has two children: root and apple. '):
            self.assertIsNone(calculation.inspect(bad + q))

    def test_ring_direction_size_and_wrap(self):
        q = ('A circular path consisting of 3 connected dots. Start where you find a cat. '
             'Moving in a clockwise direction from the cat, the elements on the path are a dog, and a cow. '
             'Starting from the dog, you move around the ring by 8 steps in a counter-clockwise direction.')
        self.assertEqual(calculation.inspect(q).value, 'cow')
        self.assertIsNone(calculation.inspect(q.replace('3 connected', '4 connected')))


class StructuredData(TestCase):
    def test_ignore_retrospectives_and_other_owners_but_keep_unknowns(self):
        q = ('I have 4 peaches (I had 17 but I am left with 4). My friend has 10 apples. '
             'I also have 2 bass guitars. What is the sum of the number of fruits and musical instruments that I have?')
        self.assertEqual(calculation.inspect(q).value, '6')
        self.assertIsNone(calculation.inspect(q.replace('left with 4', 'left with 6')))
        uncertain = calculation.inspect(q.replace('peaches', 'boxes'))
        self.assertIsNone(uncertain.value)
        self.assertEqual(uncertain.facts['unclassified'], {'boxes': 4})
        self.assertEqual(quantities.category('geese'), 'animals/insects')
        self.assertEqual(quantities.category('accordion'), 'musical instruments')
        self.assertIsNone(quantities.category('orange juice'))
        self.assertIsNone(quantities.category('duck, lemon'))

    def test_inventory_uncertainty_is_not_arbitrarily_resolved(self):
        q = ('A collection of 2 items. Initially, I had a small German book made of paper with a smell of pine, '
             'a small Italian hat made of cotton with a smell of mint. The color of the items was respectively '
             'as follows: the first 1 was blue, the next 1 was red. Then, I lost one of the small items in my '
             'collection. In my current collection, how many items have the following attributes: color is red? '
             'When ambiguous, return "unknown".')
        result = calculation.inspect(q)
        self.assertEqual(result.value, 'unknown')
        self.assertEqual(result.facts['possible_counts'], [0, 1])
        self.assertEqual(calculation.inspect(q.replace('color is red', 'size is small')).value, '1')
        self.assertIsNone(calculation.inspect(q.replace('collection of 2', 'collection of 3')))
        self.assertIsNone(calculation.inspect(q.replace('the small items', 'the giant items')))

    def test_marginals_prove_exactly_one_substitution(self):
        a = collections_log.Item('s', 'East', 'cap', 'paper', 'mint', None)
        items = [a, a, a._replace(color='red')]
        result = collections_log._resolve(items, 'color', '2 blue item(s), 1 red item(s)')
        self.assertEqual([i.color for i in result], ['blue', 'blue', 'red'])
        for bad in ('1 blue item(s), 1 red item(s)', '1 red item(s), 1 blue item(s), 1 green item(s)'):
            with self.assertRaises(ValueError):
                collections_log._resolve(items, 'color', bad)

    def test_row_and_column_major_and_omissions(self):
        prefix = '3 rows (including header) and 2 columns. '
        a = tables.restore(prefix + 'row-major [A, B, 1, 2, 3, 4]')
        b = tables.restore(prefix + 'column-major [A, 1, 3, B, 2, 4]')
        self.assertEqual(a, b)
        c = tables.restore(prefix + 'column-major [A, 3, B, 2, 4] 0-indexed null [(1, 0)]')
        self.assertEqual(c.data, [['null', '2'],['3','4']])
        for bad in ('row-major [A,B,1,2,3]', 'row-major [A,A,1,2,3,4]',
                    'row-major [A,B,1,3,4] 0-indexed null [(3,0)]'):
            with self.assertRaises(ValueError):
                tables.restore(prefix + bad)

    def test_checked_aggregates_unknown_and_missing_values(self):
        q = ('A table with 4 rows (including the header) and 3 columns.\n|a|b|c|\n|---|---|---|\n'
             '|1|3|5|\n|5|4|10|\n|3|null|7|\nFind the absolute difference between the mean of column a '
             'and column b, only looking at rows where c is greater than 5. Round the result to 1 decimal place.')
        answer = calculation.inspect(q)
        self.assertEqual(float(answer.value), 0)
        self.assertEqual(answer.facts['row_numbers_from_1'], [2,3])
        self.assertEqual([col['n'] for col in answer.facts['aggregates']], [2,1])
        for bad in (q.replace('c is', 'd is'), q.replace('4 rows', '5 rows'), q.replace('than 5', 'than 15')):
            self.assertIsNone(calculation.inspect(bad))
