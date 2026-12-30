"""Independent enumeration of small scheduling problems and edge cases."""

from itertools import permutations
import random
import unittest
from unittest.mock import patch

from rivet import planning as p


class Windows(unittest.TestCase):
    def test_union_overlaps_meeting_can_touch_busy_endpoints(self):
        week = {'Fri': (0, 60), 'Sat': (0, 100)}
        blocks = {'Fri': [(39, 60), (0, 18), (5, 22)], 'Sat': [(20, 50), (41, 70)]}
        self.assertEqual(p.common_slot(week, blocks, 17), ('Fri', 22, 39))
        self.assertEqual(p.common_slot(week, blocks, 20), ('Sat', 0, 20))
        self.assertEqual(p.common_slot(week, blocks, 21), ('Sat', 70, 91))
        self.assertIsNone(p.common_slot(week, blocks, 31))

    def test_unavailable_day_absolute_time_clipping_and_invalid_bounds(self):
        days = {'Tu': (520, 720), 'We': (540, 690)}
        self.assertEqual(p.common_slot(days, {'Tu': [(400, 800)], 'We': [(700, 720)]}, 150), ('We', 540, 690))
        for blocks, duration in [({'Tu': [(720, 700)]}, 30), ({'Fr': []}, 10), ({}, True), ({}, 0)]:
            with self.assertRaises(ValueError):
                p.common_slot(days, blocks, duration)

    def test_each_minute_matches_linear_oracle(self):
        rng = random.Random(805)
        for _ in range(500):
            blocks = [tuple(sorted(rng.sample(range(200), 2))) for _ in range(rng.randrange(10))]
            length = rng.randint(1, 70)
            want = next((('D', i, i + length) for i in range(20, 181 - length)
                         if all(b <= i or i + length <= a for a, b in blocks)), None)
            self.assertEqual(p.common_slot({'D': (20, 180)}, {'D': blocks}, length), want)


class Visits(unittest.TestCase):
    def test_wait_asymmetry_and_return_deadline(self):
        appointments = [p.Visit('A', 'gate', 65, 90, 25), p.Visit('B', 'cafe', 20, 50, 15),
                        p.Visit('C', 'gate', 30, 65, 25)]
        costs = {('home', 'gate'): 33, ('home', 'cafe'): 5, ('cafe', 'gate'): 4,
                 ('gate', 'cafe'): 19, ('gate', 'home'): 12, ('cafe', 'home'): 9}
        expected = (p.Stop('B', 'cafe', 5, 20, 35), p.Stop('C', 'gate', 39, 39, 64),
                    p.Stop('A', 'gate', 64, 65, 90))
        full = p.visits('home', 0, appointments, costs)
        self.assertEqual((full.stops, full.finish), (expected, 90))
        short = p.visits('home', 0, appointments, costs, until=101, destination='home')
        self.assertEqual((short.stops, short.finish), (expected[:2], 76))
        self.assertEqual(p.visits('home', 0, appointments, costs, until=102, destination='home').finish, 102)

    def test_decline_ill_defined_jobs_and_edges(self):
        v = p.Visit('Eva', 'K', 1, 30, 5)
        for jobs, edges in [([v, v], {}), ([p.Visit('A', 'B', 60, 20, 5)], {}),
                            ([v], {('A', 'K'): -1}), ([v], {('A', 'K'): True}),
                            ([p.Visit(str(i), 'K', 1, 30, 1) for i in range(25)], {})]:
            with self.assertRaises(ValueError):
                p.visits('A', 0, jobs, edges)
        self.assertIsNone(p.visits('A', 0, [v], {}, destination='K'))
        self.assertEqual(p.visits('A', 0, [v], {}).stops, ())
        with patch.object(p, 'checkpoint', side_effect=TimeoutError):
            with self.assertRaises(TimeoutError):
                p.visits('A', 0, [v], {('A', 'K'): 1})

    def test_dominated_greedy_and_tied_states_match_exhaustive_search(self):
        rng = random.Random(813504)
        for i in range(245):
            n = 1 + i % 7
            sites = list('abcde')
            travel = {(a, b): rng.randrange(18) for a in sites for b in sites if a != b and rng.random() > .13}
            todo = [p.Visit(str(k), rng.choice(sites), rng.randrange(50), rng.randrange(51, 120), rng.randint(3, 19))
                    for k in range(n)]
            end = rng.choice(['a', 'c', None, None])
            expected = None
            for count in range(n, -1, -1):
                for order in permutations(todo, count):
                    here, t = 'a', 4
                    for item in order:
                        if here != item.site:
                            t += travel.get((here, item.site), 999)
                        t = max(t, item.opens) + item.duration
                        if t > item.closes or t > 98:
                            break
                        here = item.site
                    else:
                        if end and here != end:
                            t += travel.get((here, end), 999)
                        if t <= 98 and (expected is None or t < expected[1]):
                            expected = (count, t)
                if expected is not None:
                    break
            got = p.visits('a', 4, todo, travel, until=98, destination=end)
            self.assertEqual(None if got is None else (len(got.stops), got.finish), expected, i)
            if got:
                self.assertEqual(len({x.name for x in got.stops}), len(got.stops))
                here, t = 'a', 4
                for stop in got.stops:
                    v = todo[int(stop.name)]
                    self.assertEqual((stop.site, stop.arrival), (v.site, t + travel.get((here, v.site), 0)))
                    self.assertTrue(max(stop.arrival, v.opens) <= stop.start < stop.end <= v.closes)
                    self.assertEqual(stop.end - stop.start, v.duration)
                    here, t = stop.site, stop.end


class Stays(unittest.TestCase):
    def test_days_count_in_both_places_and_all_anchors_matter(self):
        stays = [p.Stay('A', 3, ((3, 3), (5, 5))), p.Stay('B', 3), p.Stay('C', 2)]
        edges = {('B', 'A'), ('A', 'C'), ('A', 'B'), ('B', 'C')}
        result = p.itinerary(stays, edges, 6)
        self.assertEqual(result, (p.Leg('B', 1, 3), p.Leg('A', 3, 5), p.Leg('C', 5, 6)))
        self.assertIsNone(p.itinerary(stays, edges, 7))
        self.assertIsNone(p.itinerary(stays, edges - {('B', 'A')}, 6))
        self.assertEqual(p.itinerary([p.Stay('Mon', 1)], set(), 1), (p.Leg('Mon', 1, 1),))
        with self.assertRaises(ValueError):
            p.itinerary(stays, edges | {('A', 'Z')}, 6)
        with self.assertRaises(ValueError):
            p.itinerary([p.Stay('A', -2)], set(), 1)
        with patch.object(p, 'checkpoint', side_effect=TimeoutError):
            with self.assertRaises(TimeoutError):
                p.itinerary(stays, edges, 6)

    def test_compare_feasibility_and_dates_to_every_permutation(self):
        rng = random.Random(330573)
        for i in range(210):
            names = 'WXYZKAB'[:1+i%7]
            lengths = {name: rng.randint(1, 5) for name in names}
            total = 1 + sum(n-1 for n in lengths.values())
            anchors = {name: rng.randint(1, total) for name in names if rng.random() < 0.35}
            links = {(a, b) for a in names for b in names if a != b and rng.random() < .65}
            tasks = [p.Stay(x, lengths[x], ((anchors[x], anchors[x]),) if x in anchors else ()) for x in names]

            def valid(order):
                if any(edge not in links for edge in zip(order, order[1:])):
                    return False
                day = 1
                for x in order:
                    if not day <= anchors.get(x, day) < day + lengths[x]:
                        return False
                    day += lengths[x]-1
                return True

            result = p.itinerary(tasks, links, total)
            self.assertEqual(result is not None, any(map(valid, permutations(names))), i)
            if result:
                self.assertTrue(valid([item.site for item in result]))
                self.assertEqual(sorted(x.site for x in result), sorted(names))
                self.assertEqual((result[0].first, result[-1].last), (1, total))
                for leg in result:
                    self.assertEqual(leg.last - leg.first + 1, lengths[leg.site])
