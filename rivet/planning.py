"""Exact, bounded scheduling over minutes and inclusive day ranges.

The solvers work on data, independently of the text interface. No clocks,
calendars, travel services or user files are consulted.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache

from .calculation import checkpoint


DAY = 24 * 60
MAX_STOPS = 14


def _require(ok):
    if not ok:
        raise ValueError('Invalid scheduling input')


def _integer(n, low=0, high=DAY):
    _require(type(n) is int and low <= n <= high)
    return n


def _name(s):
    _require(type(s) is str and 0 < len(s) <= 120 and s.strip() == s and s.isprintable())
    return s


def _sequence(seq, limit):
    _require(isinstance(seq, (tuple, list)) and len(seq) <= limit)
    return seq


def _range(pair, *, days=False):
    a, b = _sequence(pair, 2)
    if days:
        _require(_integer(a, 1, 3660) <= _integer(b, 1, 3660))
    else:
        _require(_integer(a) < _integer(b))
    return a, b


def common_slot(week, blocks, duration):
    """First free half-open interval in the given day order, or None.

    Each day has one opening window. Blocks from any number of people can
    overlap, touch, or extend outside that window. Validate even later days.
    """
    checkpoint()
    _integer(duration, 1)
    _require(isinstance(week, Mapping) and 0 < len(week) <= 366)
    _require(isinstance(blocks, Mapping) and len(blocks) <= len(week) and blocks.keys() <= week.keys())
    answer = None
    count = 0
    for day, hours in week.items():
        checkpoint()
        _name(day)
        cursor, end = _range(hours)
        busy = _sequence(blocks.get(day, ()), 8192)
        count += len(busy)
        _require(count <= 8192)
        for left, right in sorted(map(_range, busy)):
            if cursor + duration <= left:
                break
            cursor = max(cursor, right)
        if answer is None and cursor + duration <= end:
            answer = day, cursor, cursor + duration
    return answer


@dataclass(frozen=True, slots=True)
class Visit:
    name: str
    site: str
    opens: int
    closes: int
    duration: int


@dataclass(frozen=True, slots=True)
class Stop:
    name: str
    site: str
    arrival: int
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class Tour:
    stops: tuple[Stop, ...]
    finish: int


def visits(origin, start, appointments, travel, *, until=DAY, destination=None):
    """Maximize distinct visits, breaking ties by earliest final arrival.

    Times are minutes on one day. Waiting is allowed. Missing directed
    connections are unavailable. Only scheduled stops can act as waypoints.
    An empty tour is legal. None means even the final destination cannot be
    reached by the deadline.
    """
    checkpoint()
    _name(origin)
    _require(_integer(start) <= _integer(until))
    if destination is not None:
        _name(destination)
    jobs = tuple(_sequence(appointments, MAX_STOPS))
    for job in jobs:
        _require(isinstance(job, Visit))
        _name(job.name)
        _name(job.site)
        _range((job.opens, job.closes))
        _integer(job.duration, 1)
    _require(len({job.name for job in jobs}) == len(jobs))
    _require(isinstance(travel, Mapping) and len(travel) <= 4096)
    for edge, weight in travel.items():
        _require(isinstance(edge, tuple) and len(edge) == 2)
        a, b = map(_name, edge)
        _require(_integer(weight) == 0 or a != b)

    def minutes(a, b):
        return 0 if b is None or a == b else travel.get((a, b), DAY + 1)

    # For a given (set, site), the earliest finish dominates all later
    # finishes: waiting can always reproduce the rest of a later tour. Work
    # one cardinality at a time so a state is final before it has children.
    root = (0, origin)
    frontier = {root: start}
    parent = {}
    best = None
    while frontier:
        following = {}
        for state, t in frontier.items():
            checkpoint()
            mask, site = state
            finish = t + minutes(site, destination)
            rank = (-mask.bit_count(), finish)
            if finish <= until and (best is None or rank < best[0]):
                best = rank, state
            for i, job in enumerate(jobs):
                bit = 1 << i
                if mask & bit:
                    continue
                arrival = t + minutes(site, job.site)
                begin = max(arrival, job.opens)
                end = begin + job.duration
                if end > until or end > job.closes:
                    continue
                key = (mask | bit, job.site)
                if end < following.get(key, DAY + 1):
                    following[key] = end
                    parent[key] = state, Stop(job.name, job.site, arrival, begin, end)
        frontier = following
    if best is None:
        return None
    (_, finish), state = best
    stops = []
    while state != root:
        state, stop = parent[state]
        stops.append(stop)
    return Tour(tuple(reversed(stops)), finish)


@dataclass(frozen=True, slots=True)
class Stay:
    site: str
    days: int
    required: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True, slots=True)
class Leg:
    site: str
    first: int
    last: int


def itinerary(stays, edges, total):
    """Find a direct route visiting every site once, or None if infeasible.

    The transfer day counts at both ends of a directed connection. All
    required intervals are inclusive and must fit entirely inside a stay.
    """
    checkpoint()
    _integer(total, 1, 3660)
    jobs = tuple(_sequence(stays, MAX_STOPS))
    _require(bool(jobs))
    windows = []
    for job in jobs:
        _require(isinstance(job, Stay))
        _name(job.site)
        _integer(job.days, 1, 3660)
        earliest, latest = 1, total - job.days + 1
        for interval in _sequence(job.required, 128):
            a, b = _range(interval, days=True)
            earliest = max(earliest, b - job.days + 1)
            latest = min(latest, a)
        windows.append((earliest, latest))
    ids = {job.site: i for i, job in enumerate(jobs)}
    _require(len(ids) == len(jobs))
    _require(isinstance(edges, (set, frozenset, tuple, list)) and len(edges) <= MAX_STOPS ** 2)
    outgoing = [0] * len(jobs)
    for edge in edges:
        a, b = _sequence(edge, 2)
        _require(_name(a) in ids and _name(b) in ids and a != b)
        outgoing[ids[a]] |= 1 << ids[b]
    if 1 + sum(job.days - 1 for job in jobs) != total or any(a > b for a, b in windows):
        return None
    all_sites = (1 << len(jobs)) - 1

    # The start day is fixed by the visited set. Cache dead ends instead
    # of re-enumerating all orderings of the same prefix.
    @lru_cache(maxsize=None)
    def extend(remaining, last, day):
        checkpoint()
        if not remaining:
            return () if day == total else None
        if any(day > high and remaining & (1 << i) for i, (_, high) in enumerate(windows)):
            return None
        choices = remaining if last is None else remaining & outgoing[last]
        while choices:
            bit = choices & -choices
            choices ^= bit
            i = bit.bit_length() - 1
            if windows[i][0] <= day <= windows[i][1]:
                end = day + jobs[i].days - 1
                rest = extend(remaining ^ bit, i, end)
                if rest is not None:
                    return (Leg(jobs[i].site, day, end),) + rest
        return None

    try:
        return extend(all_sites, None, 1)
    finally:
        extend.cache_clear()
