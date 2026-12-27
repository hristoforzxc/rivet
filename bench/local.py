"""Original, offline workshop cases. Only prompt and files belong in a candidate's workspace."""

from textwrap import dedent


def _case(slug: str, prompt: str, files: dict[str, str], tests: str) -> dict:
    return {
        "id": f"workshop-{slug}",
        "suite": "workshop",
        "prompt": dedent(prompt).strip() + (
            "\n\nMake the changes in the working directory. Use only Python 3.12 and its "
            "standard library. The named modules must be importable from the project root."
        ),
        "files": {name: dedent(source).strip() + "\n" for name, source in files.items()},
        "tests": dedent(tests).strip() + "\n",
    }


def _picking() -> dict:
    return _case(
        "picking",
        """
        Warehouse picks are consuming expired batches and failed orders are leaking stock.
        Fix both public functions, keeping the following API.

        lots.take(lots, sku, units, today): lots maps lot ID to (SKU, expiry day, units left).
        IDs and SKUs are strings, days are integers, counts are nonnegative integers and the
        requested units are positive. Take only matching stock, earliest expiry first, then
        lexicographically smallest ID. Stock is usable THROUGH its expiry day. Return a list
        of (lot ID, positive units taken) in pick order, updating lots in place and retaining
        depleted entries at zero. If short, return None without changing anything.

        packing.pack(lots, orders): process the supplied list in order, without modifying
        either input. Each order is (ticket string, day, list of (SKU, positive units)).
        Sum repeated SKUs, then pick in lexicographic SKU order using the rules above.
        An order commits all its picks or none. Return (outcomes, remaining_lots), where
        outcomes maps each ticket to one flat pick list ([] for an empty order) or None for
        a shortage. Continue after a shortage. Repeated tickets, even rejected ones, are
        retries: ignore if day AND per-SKU totals match the original, else raise ValueError.
        """,
        {
            "lots.py": """
                def take(lots, sku, units, today):
                    picks = []
                    for name, (item, expiry, stock) in lots.items():
                        if item != sku or stock == 0:
                            continue
                        count = min(units, stock)
                        lots[name] = (item, expiry, stock - count)
                        picks.append((name, count))
                        units -= count
                        if not units:
                            return picks
                    return None
            """,
            "packing.py": """
                from lots import take


                def pack(lots, orders):
                    outcomes = {}
                    for ticket, day, lines in orders:
                        picks = []
                        for item, count in lines:
                            part = take(lots, item, count, day)
                            if part is None:
                                picks = None
                                break
                            picks.extend(part)
                        outcomes[ticket] = picks
                    return outcomes, lots
            """,
        },
        """
            from copy import deepcopy
            from unittest import TestCase
            from lots import take
            from packing import pack

            t = TestCase()
            stock = {'z': ('tea', 5, 3), 'a': ('tea', 5, 2), 'old': ('tea', 3, 7),
                     'b': ('tea', 4, 1), 'empty': ('tea', 4, 0), 'other': ('rice', 4, 9)}
            t.assertEqual(take(stock, 'tea', 4, 4), [('b', 1), ('a', 2), ('z', 1)])
            expected = {'z': ('tea', 5, 2), 'a': ('tea', 5, 0), 'old': ('tea', 3, 7),
                        'b': ('tea', 4, 0), 'empty': ('tea', 4, 0), 'other': ('rice', 4, 9)}
            t.assertEqual(stock, expected)
            t.assertIsNone(take(stock, 'tea', 3, 4))
            t.assertIsNone(take(stock, 'salt', 1, 2))
            t.assertEqual(stock, expected)
            t.assertEqual(take(stock, 'tea', 2, 5), [('z', 2)])

            stock = {'late': ('pear', 8, 5), 'first': ('pear', 7, 3),
                     'x': ('apple', 6, 5), 'old': ('apple', 3, 9)}
            orders = [('t2', 5, [('pear', 1), ('apple', 2), ('pear', 3), ('apple', 1)]),
                      ('bad', 6, [('apple', 2), ('pear', 5)]),
                      ('t1', 6, [('pear', 2), ('apple', 2)]), ('empty', 7, []),
                      ('t2', 5, [('apple', 3), ('pear', 4)]), ('late', 9, [('pear', 1)])]
            snapshot = deepcopy((stock, orders))
            t.assertEqual(pack(stock, orders), (
                {'t2': [('x', 3), ('first', 3), ('late', 1)], 'bad': None,
                 't1': [('x', 2), ('late', 2)], 'empty': [], 'late': None},
                {'late': ('pear', 8, 2), 'first': ('pear', 7, 0),
                 'x': ('apple', 6, 0), 'old': ('apple', 3, 9)}))
            t.assertEqual((stock, orders), snapshot)
            t.assertEqual(pack({}, []), ({}, {}))
            t.assertEqual(pack({}, [('n', 1, [('x', 2)]), ('n', 1, [('x', 1), ('x', 1)])]),
                          ({'n': None}, {}))
            retry = ('n', 1, [('x', 2)])
            t.assertEqual(pack({'lot': ('x', 1, 6)}, [retry, retry]),
                          ({'n': [('lot', 2)]}, {'lot': ('x', 1, 4)}))
            with t.assertRaises(ValueError):
                pack(stock, [('a', 4, [('pear', 1)]), ('a', 5, [('pear', 1)])])
            with t.assertRaises(ValueError):
                pack(stock, [('b', 4, [('pear', 10)]), ('b', 4, [('pear', 1)])])
            t.assertEqual(stock, snapshot[0])
        """,
    )


def _grants() -> dict:
    return _case(
        "grants",
        """
        Add funding.py with allocate(budget, bids) for a community fund. budget and caps
        are integer cents. bids is a list of grants.Bid records with string codes and
        integer fields. Return (payments, unspent), a dict from EVERY code to its integer
        payment, including zeros, and the cents left after all tiers. Do not change bids.
        Raise ValueError for a negative budget, tier or cap, a nonpositive weight, or a
        duplicate code anywhere, even for bids that would receive nothing.

        Spend on the lowest numbered tier first, up to the sum of that tier's caps, then
        pass any surplus to the next tier. Within a tier split its pool in proportion to
        weight. If any exact, unrounded shares meet or exceed their caps, pay those bids
        their caps, remove them, and re-split the remainder among the others. Repeat until
        no caps bind. Round only this final split: floor each exact share, then give the
        remaining cents, one per bid, in descending order of fractional remainder, ties by
        ascending code (Python string order). Values can exceed 2**60; preserve integer
        precision and avoid loops proportional to the number of cents.
        """,
        {
            "grants.py": """
                from dataclasses import dataclass


                @dataclass(frozen=True)
                class Bid:
                    code: str
                    tier: int
                    weight: int
                    cap: int
            """,
        },
        """
            from unittest import TestCase
            from grants import Bid
            from funding import allocate

            t = TestCase()
            bids = [Bid('b', 2, 2, 30), Bid('z', 1, 4, 6), Bid('m', 0, 1, 4),
                    Bid('a', 1, 1, 7), Bid('x', 1, 9, 0)]
            before = bids[:]
            t.assertEqual(allocate(40, bids), ({'b': 23, 'z': 6, 'm': 4, 'a': 7, 'x': 0}, 0))
            t.assertEqual(allocate(60, bids), ({'b': 30, 'z': 6, 'm': 4, 'a': 7, 'x': 0}, 13))
            t.assertEqual(allocate(0, bids), ({'b': 0, 'z': 0, 'm': 0, 'a': 0, 'x': 0}, 0))
            t.assertEqual(bids, before)
            t.assertEqual(allocate(9, []), ({}, 9))

            cascade = [Bid('d', 3, 1, 20), Bid('a', 3, 10, 3), Bid('c', 3, 3, 20),
                       Bid('b', 3, 5, 9), Bid('e', 3, 1, 0), Bid('f', 4, 1, 8)]
            expected = {'a': 3, 'b': 9, 'c': 10, 'd': 3, 'e': 0, 'f': 0}
            for group in [cascade, cascade[::-1]]:
                t.assertEqual(allocate(25, group), (expected, 0))
            tied = [Bid(code, 5, 2, 9) for code in ['z', 'a2', 'a10']]
            t.assertEqual(allocate(1, tied), ({'a10': 1, 'a2': 0, 'z': 0}, 0))
            t.assertEqual(allocate(2, tied), ({'a10': 1, 'a2': 1, 'z': 0}, 0))
            t.assertEqual(allocate(1, [Bid('a', 0, 2**60, 3), Bid('z', 0, 2**60 + 1, 3)]),
                          ({'a': 0, 'z': 1}, 0))
            money, spare = allocate(10**18 + 57, [Bid(k, 0, 1, 10**20) for k in 'ba'])
            t.assertEqual((money, spare), ({'a': 500000000000000029, 'b': 500000000000000028}, 0))
            t.assertTrue(all(type(x) is int for x in [*money.values(), spare]))
            for bad in [Bid('b', 9, 3, 5), Bid('new', -1, 3, 5), Bid('new', 9, 0, 5),
                        Bid('new', 9, -3, 5), Bid('new', 9, 3, -1)]:
                with t.assertRaises(ValueError):
                    allocate(0, bids + [bad])
            with t.assertRaises(ValueError):
                allocate(-1, [])
        """,
    )


def _rollout() -> dict:
    return _case(
        "rollout",
        """
        Repair the incremental deployment planner in manifest.py and rollout.py. Names are
        strings. graph maps a package to a list of prerequisites. targets is a list of
        packages, installed is a set. There are at most 200 packages. Ignore duplicates
        in dependency and target lists. Don't mutate inputs.

        manifest.pending(graph, targets, installed) must return the set of packages still
        required, including targets and their transitive prerequisites. Stop traversal at
        installed packages: they are satisfied even when missing from the manifest or
        their own dependencies are broken. Raise ValueError for a missing package or a
        cycle only in the traversed, uninstalled part. Ignore unrelated manifest errors.

        rollout.batches(graph, locks, targets, installed, width) performs the same checks
        and returns a list of nonempty deployment waves (lists of names). width is an int;
        reject width < 1 with ValueError even for no work. locks maps names to sets of
        exclusive resource strings, default empty. At each wave's start take all remaining
        packages whose prerequisites have finished. Scan them in ascending Python string
        order, adding each unless it shares a lock with an already selected package; skip
        conflicts and keep scanning until width is reached or the scan ends. Mark all
        selected packages finished and release locks only at the wave boundary.
        """,
        {
            "manifest.py": """
                def pending(graph, targets, installed):
                    required = set(targets)
                    for name in targets:
                        required.update(graph[name])
                    return required - installed
            """,
            "rollout.py": """
                from manifest import pending


                def batches(graph, locks, targets, installed, width):
                    queue = sorted(pending(graph, targets, installed))
                    return [queue[i:i + width] for i in range(0, len(queue), width)]
            """,
        },
        """
            from copy import deepcopy
            from unittest import TestCase
            from manifest import pending
            from rollout import batches

            t = TestCase()
            graph = {'app': ['api', 'db', 'api'], 'api': ['base'], 'db': ['base'],
                     'base': [], 'orphan': ['missing']}
            t.assertEqual(pending(graph, ['app', 'app'], {'db'}), {'app', 'api', 'base'})
            t.assertEqual(pending(graph, ['app'], {'api', 'db'}), {'app'})
            t.assertEqual(pending({}, ['external'], {'external'}), set())
            t.assertEqual(pending({'x': ['x']}, ['x'], {'x'}), set())
            t.assertEqual(batches({}, {}, [], set(), 2), [])
            t.assertEqual(batches(graph, {}, ['app'], {'base'}, 1), [['api'], ['db'], ['app']])

            graph = {'bundle': ['app', 'docs', 'lint', 'smoke', 'test'],
                     'app': ['core', 'db', 'db', 'runtime'], 'test': ['app', 'docs'],
                     'core': [], 'db': [], 'docs': [], 'lint': [], 'smoke': [], 'loop': ['loop']}
            locks = {'core': {'io', 'gpu'}, 'db': {'io'}, 'docs': {'net'},
                     'lint': {'net'}, 'smoke': {'cpu'}, 'test': {'cpu'}}
            args = graph, locks, ['bundle', 'test'], {'runtime'}
            before = deepcopy(args)
            t.assertEqual(batches(*args, 4), [['core', 'docs', 'smoke'], ['db', 'lint'],
                                              ['app'], ['test'], ['bundle']])
            t.assertEqual(batches(*args, 2), [['core', 'docs'], ['db', 'lint'],
                                              ['app', 'smoke'], ['test'], ['bundle']])
            t.assertEqual(args, before)
            t.assertEqual(batches({'a': ['b'], 'b': ['a']}, {}, ['a'], {'b'}, 3), [['a']])
            for bad in [{}, {'a': ['b'], 'b': ['missing']}, {'a': ['a']},
                        {'a': ['b', 'c'], 'b': [], 'c': ['d'], 'd': ['c']}]:
                with t.assertRaises(ValueError):
                    pending(bad, ['a'], set())
                with t.assertRaises(ValueError):
                    batches(bad, {}, ['a'], set(), 2)
            for width in [0, -1]:
                with t.assertRaises(ValueError):
                    batches({}, {}, [], set(), width)
        """,
    )


def _feed() -> dict:
    return _case(
        "feed",
        r"""
        A legacy meter feed has an encoder in feed_writer.py. Add feed_reader.py with
        decode(chunks), an iterator of records (each a list of strings). chunks is a
        one-pass iterable of arbitrary text fragments, including empty strings. It can
        split an escape or line ending anywhere. Stream results: emit each complete
        record before requesting another chunk or reporting an error in a later record,
        even if that error is in the same chunk. Keep only the current record and chunk.

        Unescaped | separates fields. LF or CRLF ends a record; a bare CR is invalid.
        The only backslash escapes are \| for a literal pipe, \\ for one backslash,
        \n for an embedded LF and \r for an embedded CR. No quoting, trimming or other
        line separators. Keep empty fields: a blank line gives ['']. A nonempty last
        record without a terminator is valid, including one ending in |. Empty input
        produces nothing, and a final terminator does not start another record.

        For a bare CR, unknown escape (including a backslash followed by an actual
        line break), or unfinished escape at EOF, raise ValueError(n) with the 1-based
        record number as its sole argument. Escaped line breaks do not increment n.
        """,
        {
            "feed_writer.py": r'''
                def encode(fields):
                    """Encode one nonempty sequence of text fields."""
                    escapes = {'\\': '\\\\', '|': '\\|', '\n': '\\n', '\r': '\\r'}
                    return '|'.join(''.join(escapes.get(c, c) for c in s) for s in fields) + '\n'
            ''',
        },
        r"""
            from unittest import TestCase
            from feed_reader import decode

            t = TestCase()
            data = 'a\\|b|x\\\\y|one\\ntwo|\\r|\r\n\n \u03a9 |\t|\u2028\nlast||'
            rows = [['a|b', 'x\\y', 'one\ntwo', '\r', ''], [''],
                    [' \u03a9 ', '\t', '\u2028'], ['last', '', '']]
            for i in range(len(data) + 1):
                t.assertEqual(list(decode(iter([data[:i], '', data[i:]]))), rows)
            t.assertEqual(list(decode(iter(data))), rows)
            t.assertEqual(list(decode(['', ''])), [])
            t.assertEqual(list(decode([])), [])
            t.assertEqual(list(decode(['\r', '\n|\n', '\n'])), [[''], ['', ''], ['']])
            t.assertEqual(list(decode(['xx\\', '\\n|\\|'])), [['xx\\n', '|']])

            pulled = []
            def chunks():
                pulled.append(1)
                yield 'ready|1\npar'
                pulled.append(2)
                yield 't\r\nlast'
            stream = decode(chunks())
            t.assertIs(iter(stream), stream)
            t.assertEqual(next(stream), ['ready', '1'])
            t.assertEqual(pulled, [1])
            t.assertEqual(list(stream), [['part'], ['last']])

            for bad in ['\\x', 'a|\\', 'ab\rc', '\r', '\\' + '\n', '\\' + '\r\n']:
                for fragments in [['a|b\\n\r\n\nbad' + bad], list('a|b\\n\r\n\nbad' + bad)]:
                    stream = decode(iter(fragments))
                    t.assertEqual(next(stream), ['a', 'b\n'])
                    t.assertEqual(next(stream), [''])
                    with t.assertRaises(ValueError) as error:
                        next(stream)
                    t.assertEqual(error.exception.args, (3,))
            with t.assertRaises(ValueError) as error:
                list(decode(['\r', '', '|']))
            t.assertEqual(error.exception.args, (1,))
        """,
    )


def _sla() -> dict:
    return _case(
        "sla",
        """
        Fix the support team's service clock in rota.py and service.py. All datetimes
        are naive and minute-aligned, all ranges half-open. Inputs must not be mutated.

        rota.windows(day, weekly, overrides) returns the working intervals STARTING on
        day (a date), as sorted (datetime, datetime) tuples in a list. weekly maps weekday
        ints (Monday=0) to lists of shifts, missing means closed. A date key in overrides
        replaces that day's list, including when empty. A shift is (start, stop) in integer
        minutes from midnight, each 0..1439. If stop <= start it ends on the following day
        (equal means 24 hours). Merge overlapping or touching intervals. Do not truncate at
        midnight: the next day's override cannot cancel the tail of a shift already begun.

        service.deadline(opened, minutes, weekly, overrides, pauses, until) returns the
        earliest datetime when minutes of service have accrued in [opened, until), or None
        if insufficient. Count the union of all working intervals, including carry-in
        from the previous day, minus the union of pauses (an unsorted list of possibly
        overlapping datetime pairs). Count each minute at most once. Finishing exactly
        at a shift end, pause start or until is valid. Zero minutes returns opened even
        outside shifts; negative minutes raises ValueError. minutes is an int; opened and
        until are datetimes in 2000..2099 with opened <= until, at most 90 days apart.
        """,
        {
            "rota.py": """
                from datetime import datetime, time, timedelta


                def windows(day, weekly, overrides):
                    start = datetime.combine(day, time())
                    shifts = overrides.get(day) or weekly.get(day.weekday(), [])
                    return [(start + timedelta(minutes=a), start + timedelta(minutes=b))
                            for a, b in shifts]
            """,
            "service.py": """
                from datetime import timedelta
                from rota import windows


                def deadline(opened, minutes, weekly, overrides, pauses, until):
                    remaining = timedelta(minutes=minutes)
                    for start, stop in windows(opened.date(), weekly, overrides):
                        start = max(start, opened)
                        if start < stop:
                            if start + remaining <= stop:
                                return start + remaining
                            remaining -= stop - start
                    return None
            """,
        },
        """
            from copy import deepcopy
            from datetime import datetime
            from unittest import TestCase
            from rota import windows
            from service import deadline

            t = TestCase()
            def at(day, hour=0, minute=0):
                return datetime(2024, 1, day, hour, minute)

            mon, tue, wed = at(1).date(), at(2).date(), at(3).date()
            weekly = {0: [(1380, 120), (540, 630), (480, 540), (510, 570), (1390, 30)],
                      1: [(60, 180), (240, 300)]}
            before = deepcopy(weekly)
            t.assertEqual(windows(mon, weekly, {}),
                          [(at(1, 8), at(1, 10, 30)), (at(1, 23), at(2, 2))])
            t.assertEqual(windows(mon, weekly, {mon: [(60, 60)]}), [(at(1, 1), at(2, 1))])
            t.assertEqual(windows(tue, weekly, {tue: []}), [])
            t.assertEqual(windows(wed, weekly, {}), [])
            t.assertEqual(windows(wed, weekly, {wed: [(120, 240), (0, 120)]}),
                          [(at(3), at(3, 4))])
            t.assertEqual(windows(mon, weekly, {mon: [(1260, 0), (1261, 30)]}),
                          [(at(1, 21), at(2, 0, 30))])

            overrides = {tue: [], wed: [(180, 210)]}
            original_overrides = deepcopy(overrides)
            for minutes, want in [(90, at(2, 2)), (91, at(3, 3, 1)), (121, None)]:
                t.assertEqual(deadline(at(2, 0, 30), minutes, weekly, overrides, [], at(3, 8)), want)
            t.assertEqual(overrides, original_overrides)
            t.assertEqual(deadline(at(2, 1), 120, weekly, {}, [], at(2, 3)), at(2, 3))
            t.assertIsNone(deadline(at(2, 1), 121, weekly, {}, [], at(2, 3)))

            pauses = [(at(2, 2, 30), at(2, 4, 15)), (at(2, 1, 10), at(2, 2)),
                      (at(1), at(1, 10)), (at(2, 0, 50), at(2, 1, 20))]
            original_pauses = pauses[:]
            for minutes, want in [(80, at(2, 0, 50)), (81, at(2, 2, 1)), (110, at(2, 2, 30)),
                                  (111, at(2, 4, 16)), (155, at(2, 5)), (156, None)]:
                t.assertEqual(deadline(at(1, 23, 30), minutes, weekly, {}, pauses, at(2, 5)), want)
            t.assertEqual(deadline(at(1, 8), 10, weekly, {}, [(at(1), at(1, 9))], at(1, 9, 10)),
                          at(1, 9, 10))
            t.assertIsNone(deadline(at(1, 8), 30, weekly, {}, [], at(1, 8, 29)))
            t.assertEqual(deadline(at(3), 0, {}, {}, [], at(3)), at(3))
            t.assertIsNone(deadline(at(3), 1, {}, {}, [], at(3)))
            with t.assertRaises(ValueError):
                deadline(at(1), -1, weekly, {}, [], at(2))
            t.assertEqual(weekly, before)
            t.assertEqual(pauses, original_pauses)
        """,
    )


def _interchange() -> dict:
    return _case(
        "interchange",
        """
        Add journey.py with best(rides, origin, destination, earliest, change, limit) for
        a timetable app. rides is an unsorted list of timetable.Ride records. Each ride
        goes directly between named stops. Codes are unique strings; stop names are
        strings. Times are absolute integer minutes, including beyond midnight, and
        leaves < arrives. Don't modify the list. There are at most 400 rides.

        Start at origin at earliest. Board the first ride at or after earliest. Every
        subsequent ride must leave the previous arrival stop at least change minutes
        after arrival. Waiting is unlimited; change is a nonnegative integer. Use at most
        limit rides (0..12), not transfers. When origin == destination, return (earliest, ()).

        Return None if unreachable, otherwise (arrival_minute, tuple_of_ride_codes).
        Minimize final arrival time, then number of rides, then the entire code tuple in
        Python's lexicographic order. A later arrival at an intermediate stop can still
        produce a better complete journey. Handle dense schedules without enumerating
        all possible itineraries.
        """,
        {
            "timetable.py": """
                from dataclasses import dataclass


                @dataclass(frozen=True)
                class Ride:
                    code: str
                    origin: str
                    destination: str
                    leaves: int
                    arrives: int
            """,
        },
        """
            from unittest import TestCase
            from timetable import Ride
            from journey import best

            t = TestCase()
            rides = [Ride('M', 'B', 'C', 22, 28), Ride('Z', 'A', 'B', 10, 15),
                     Ride('D', 'A', 'C', 15, 30), Ride('A', 'A', 'B', 11, 19),
                     Ride('N', 'B', 'C', 17, 20), Ride('Q', 'A', 'C', 9, 10)]
            before = rides[:]
            t.assertEqual(best(rides, 'A', 'C', 10, 3, 2), (28, ('A', 'M')))
            t.assertEqual(best(rides, 'A', 'C', 10, 4, 2), (28, ('Z', 'M')))
            t.assertEqual(best(rides, 'A', 'C', 10, 2, 2), (20, ('Z', 'N')))
            t.assertEqual(best(rides, 'A', 'C', 10, 3, 1), (30, ('D',)))
            t.assertEqual(best(rides, 'A', 'C', 15, 90, 1), (30, ('D',)))
            t.assertIsNone(best(rides, 'A', 'C', 16, 0, 4))
            t.assertIsNone(best(rides, 'A', 'C', 10, 0, 0))
            t.assertIsNone(best(rides, 'C', 'A', 0, 0, 4))
            t.assertEqual(best([], 'X', 'X', 55, 5, 0), (55, ()))
            t.assertEqual(rides, before)

            feeders = [Ride('a', 'S', 'A', 2, 3), Ride('b', 'A', 'H', 4, 5),
                       Ride('c', 'H', 'T', 10, 15), Ride('z', 'S', 'H', 3, 9)]
            for limit in [2, 3]:
                t.assertEqual(best(feeders, 'S', 'T', 0, 1, limit), (15, ('z', 'c')))
            t.assertEqual(best(feeders + [Ride('zz', 'S', 'T', 4, 15)], 'S', 'T', 0, 1, 4),
                          (15, ('zz',)))
            chain = [Ride('a', 'S', 'A', 0, 3), Ride('b', 'A', 'B', 5, 8),
                     Ride('x', 'B', 'C', 9, 12), Ride('c', 'B', 'C', 10, 13),
                     Ride('y', 'C', 'T', 14, 17), Ride('d', 'C', 'T', 15, 18)]
            t.assertEqual(best(chain, 'S', 'C', 0, 2, 3), (13, ('a', 'b', 'c')))
            t.assertEqual(best(chain, 'S', 'T', 0, 2, 4), (18, ('a', 'b', 'c', 'd')))
            # Each connecting ride has a tempting faster alternative one minute too early.
            route = [Ride('0', '0', '1', 0, 1)]
            for i in range(1, 12):
                route += [Ride(str(i), str(i), str(i+1), 4*i, 4*i+1),
                          Ride('early'+str(i), str(i), str(i+1), 4*i-1, 4*i)]
                t.assertEqual(best(route, '0', str(i+1), 0, 3, i+1),
                              (4*i+1, tuple(map(str, range(i+1)))))
            night = [Ride('q', 'Y', 'Z', 1440, 1500), Ride('m', 'X', 'Y', 1430, 1440),
                     Ride('p', 'Y', 'Z', 1441, 1500), Ride('n', 'Y', 'X', 1440, 1441)]
            t.assertEqual(best(night[:2], 'X', 'Z', 1420, 0, 2), (1500, ('m', 'q')))
            t.assertEqual(best(night, 'X', 'Z', 1430, 0, 6), (1500, ('m', 'p')))
            t.assertIsNone(best(night, 'X', 'Z', 1430, 2, 6))
            crossing = [Ride('r', 'S', 'X', 3, 5), Ride('a', 'X', 'T', 6, 9),
                        Ride('b', 'S', 'Y', 2, 5), Ride('z', 'Y', 'T', 7, 9)]
            t.assertEqual(best(crossing, 'S', 'T', 0, 1, 2), (9, ('b', 'z')))
            dense = [Ride(f'{i}-{k}', str(i), str(i+1), 2*i, 2*i+1)
                     for i in reversed(range(10)) for k in 'fedcba']
            t.assertEqual(best(dense, '0', '10', 0, 1, 10),
                          (19, ('0-a', '1-a', '2-a', '3-a', '4-a',
                                '5-a', '6-a', '7-a', '8-a', '9-a')))
        """,
    )


def _reconcile() -> dict:
    return _case(
        "reconcile",
        """
        Repair the offline catalog's three-way merge in pointer.py and merge.py. Inputs
        are JSON values made from dicts with string keys, lists, strings, integers,
        booleans and None. Equality is structural, dict order irrelevant, list order
        significant; booleans differ from integers even inside containers. An absent key
        means deletion or nonexistence, different from a key whose value is None.

        pointer.child(path, key) appends '/' and the escaped key to a JSON Pointer. In
        the key encode '~' as '~0' and '/' as '~1', leaving everything else unchanged.
        The root path is the empty string. Do not re-escape the parent path.

        merge.reconcile(base, local, remote) returns (merged, conflicts). At each path,
        including the root, take matching local/remote versions once. If only one side
        differs from base, take that change (including a deletion). Otherwise if both
        sides are dicts and base is a dict or ABSENT, recurse by key across their union
        with base, treating an absent base as an empty dict here. In all other cases of
        divergent changes record just this path and take the local version, including
        local deletion. Lists are atomic; don't merge by index. Return conflicts as a
        list of JSON Pointers sorted by the encoded strings in Python order. Never mutate
        inputs or share mutable containers between merged and any input.
        """,
        {
            "pointer.py": """
                def child(path, key):
                    return path + '/' + key
            """,
            "merge.py": """
                from pointer import child


                def reconcile(base, local, remote):
                    result = base.copy()
                    conflicts = []
                    for key, value in remote.items():
                        if key in local and local[key] != value:
                            conflicts.append(child('', key))
                        result[key] = value
                    result.update(local)
                    return result, conflicts
            """,
        },
        """
            from copy import deepcopy
            from unittest import TestCase
            from pointer import child
            from merge import reconcile

            t = TestCase()
            t.assertEqual(child('/a~1b', '~/~0'), '/a~1b/~0~1~00')
            t.assertEqual(child('', ''), '/')
            t.assertEqual(child('/top', 'a b%23'), '/top/a b%23')
            base = {'title': 'v', 'prefs': {'font': 1, 'theme': 'x', 'drop': False},
                    'retire': 1, 'null': None}
            local = {'title': 'draft', 'prefs': {'font': 2, 'theme': 'x'}, 'null': None,
                     'new': {'left': 0}}
            remote = {'title': 'v', 'prefs': {'font': 1, 'theme': 'night', 'drop': False},
                      'retire': 1, 'new': {'right': None}}
            t.assertEqual(reconcile(base, local, remote),
                          ({'title': 'draft', 'prefs': {'font': 2, 'theme': 'night'},
                            'new': {'left': 0, 'right': None}}, []))
            base = {'a': {'x/y': 0, '~1': 1}, 'gone': {'x': 1}, 'edited': None,
                    'seq': [{'id': 1}], '': 0}
            local = {'a': {'x/y': 1, '~1': False}, 'edited': 0, 'seq': [{'id': 2}],
                     '': [], 'extra': None}
            remote = {'a': {'x/y': 2, '~1': None}, 'gone': {'x': 2}, 'seq': [{'id': 1, 'q': 2}],
                      '': {}, 'extra': False}
            before = deepcopy((base, local, remote))
            value, paths = reconcile(base, local, remote)
            t.assertEqual(paths, ['/', '/a/x~1y', '/a/~01', '/edited', '/extra', '/gone', '/seq'])
            t.assertEqual(value, before[1])
            value['seq'][0]['id'] = 99
            t.assertEqual((base, local, remote), before)
            t.assertEqual(reconcile(None, {'x': 0}, {'y': 1}), ({'x': 0}, ['']))
            t.assertEqual(reconcile({'x': 1}, {}, {}), ({}, []))
            t.assertEqual(reconcile({}, {'x': None}, {}), ({'x': None}, []))
            t.assertEqual(reconcile({'/': 0, 'a': 0}, {'/': 1, 'a': 1}, {'/': 2, 'a': 2}),
                          ({'/': 1, 'a': 1}, ['/a', '/~1']))
            versions = [{'a': {'/': n}, 'a-': n} for n in range(3)]
            t.assertEqual(reconcile(*versions), (versions[1], ['/a-', '/a/~1']))
            t.assertEqual(reconcile([1, 2], [2, 1], [1, 3]), ([2, 1], ['']))
            t.assertEqual(reconcile({'k': [True]}, {'k': [1]}, {'k': [False]}),
                          ({'k': [1]}, ['/k']))
            t.assertIs(reconcile(0, False, 0)[0], False)
            t.assertEqual(reconcile([{'a': 1, 'b': 2}], [{'b': 2, 'a': 1}], []), ([], []))
            old, ours, theirs = {'k': []}, {'k': []}, {'k': [], 'x': [{'a': 1}]}
            result, paths = reconcile(old, ours, theirs)
            t.assertEqual((result, paths), ({'k': [], 'x': [{'a': 1}]}, []))
            result['k'].append(1)
            result['x'][0].clear()
            t.assertEqual((old, ours, theirs), ({'k': []}, {'k': []}, {'k': [], 'x': [{'a': 1}]}))
        """,
    )


def _buffer() -> dict:
    return _case(
        "buffer",
        """
        Fix the editor bridge in positions.py and editor.py. The client sends positions
        as (zero-based line, zero-based UTF-16 code units on that line), both integers.
        Text is a Python str of Unicode scalar values. Recognize CRLF as one line break,
        and lone CR and LF as breaks too. No other characters break a line. A trailing
        break creates an empty final line. Empty text has one empty line.

        positions.offset(text, position) returns the Python string index. Line end just
        before the terminator is valid. Raise ValueError for negative coordinates, missing
        lines, columns beyond line end or a column splitting a two-unit character. Don't
        normalize text, count graphemes or include line breaks in a line's column count.

        editor.apply(text, edits) returns a new string from an unsorted list of (start,
        end, replacement_string) triples. Each half-open range uses the ORIGINAL text's
        positions. Insertions have start == end. Raise ValueError for invalid positions,
        reversed ranges, overlapping nonempty ranges, or an insertion strictly inside a
        nonempty range. Touching ranges are fine. At a shared boundary, emit insertions in
        input order, after a replacement ending there and before one starting there.
        Preserve the edits list, replacement text and untouched line endings exactly.
        """,
        {
            "positions.py": r"""
                def offset(text, position):
                    line, column = position
                    lines = text.split('\n')
                    return sum(len(s) + 1 for s in lines[:line]) + column
            """,
            "editor.py": """
                from positions import offset


                def apply(text, edits):
                    for start, end, replacement in edits:
                        a, b = offset(text, start), offset(text, end)
                        text = text[:a] + replacement + text[b:]
                    return text
            """,
        },
        r"""
            from unittest import TestCase
            from positions import offset
            from editor import apply

            t = TestCase()
            text = 'A\U0001f600e\u0301\r\n\nx\u2028y\rZ\n'
            for pos, index in [((0, 3), 2), ((0, 1), 1), ((0, 4), 3), ((0, 5), 4),
                               ((1, 0), 6), ((2, 2), 9), ((2, 3), 10), ((3, 1), 12), ((4, 0), 13)]:
                t.assertEqual(offset(text, pos), index)
            t.assertEqual(offset('', (0, 0)), 0)
            for bad in [(0, 2), (0, 6), (1, 1), (4, 1), (5, 0), (-1, 0), (0, -1)]:
                with t.assertRaises(ValueError):
                    offset(text, bad)
                with t.assertRaises(ValueError):
                    apply(text, [(bad, bad, 'x')])

            edits = [((1, 1), (2, 0), '!'), ((0, 1), (1, 1), '_'),
                     ((1, 1), (1, 1), 'Z'), ((0, 1), (0, 1), 'X'),
                     ((1, 1), (1, 1), 'A'), ((3, 0), (3, 0), '\u2022')]
            before = edits[:]
            t.assertEqual(apply('ab\r\ncd\ref\n', edits), 'aX_ZA!ef\n\u2022')
            t.assertEqual(edits, before)
            t.assertEqual(apply('A\U0001f600B\r\nC', [((0, 1), (0, 3), '\u03a9'),
                          ((1, 1), (1, 1), '!'), ((0, 4), (1, 0), '')]), 'A\u03a9BC!')
            t.assertEqual(apply('', [((0, 0), (0, 0), '\r\n\n')]), '\r\n\n')
            t.assertEqual(apply(text, []), text)
            t.assertEqual(apply('a\r\nb\rc\n', [((1, 0), (1, 1), 'd\ne')]), 'a\r\nd\ne\rc\n')
            block = ((0, 1), (1, 1), 'R')
            for bad in [[block, ((0, 2), (0, 2), 'i')], [block, block],
                        [((1, 0), (1, 2), ''), block], [((1, 0), (0, 2), 'x')],
                        [((0, 2), (0, 1), '')], [((0, 0), (1, 4), 'x')]]:
                with t.assertRaises(ValueError):
                    apply('abc\r\ndef', bad)
        """,
    )


def tasks() -> list[dict]:
    """Build fresh, serializable cases in a stable order for the study manifest."""
    return [
        _picking(), _grants(), _rollout(), _feed(),
        _sla(), _interchange(), _reconcile(), _buffer(),
    ]
