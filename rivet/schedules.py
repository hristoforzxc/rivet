"""Intersect local calendars using half-open intervals and minute-resolution availability."""

from dataclasses import dataclass
import re

from .calculation import Calculation


_DAYS = ('Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday')
_CLOCK = r'\d{1,2}:\d{2}'
_RANGE = re.compile(fr'from ({_CLOCK}) to ({_CLOCK})|anytime (after|before) ({_CLOCK})')
_OPEN, _CLOSE = 9*60, 17*60


def _time(token, *, afternoon=False):
    m = re.fullmatch(r'(\d{1,2})(?::([0-5]\d))?(am|pm)?', token)
    if not m:
        raise ValueError('Unknown time')
    hour = int(m[1])
    if m[3]:
        if not 1 <= hour <= 12:
            raise ValueError('Invalid hour')
        hour = hour % 12 + 12*(m[3]=='pm')
    elif afternoon and hour < 9:
        hour += 12
    if hour >= 24:
        raise ValueError('Invalid hour')
    return hour*60 + int(m[2] or 0)


def _span(lo, hi):
    if not 0 <= lo <= hi <= 1440:
        raise ValueError('Invalid meeting interval')
    return (1 << hi) - (1 << lo)


def _intervals(line, clear):
    mode, sep, listing = line.partition(' at the following times: ')
    if not sep or mode not in ('Booked', 'Free only'):
        raise ValueError('Missing availability type')
    busy = mode == 'Booked'
    spans = []
    for token in listing.split(', '):
        m = _RANGE.fullmatch(token)
        if not m:
            raise ValueError('Unsupported interval')
        if m[1]:
            a, b = _time(m[1]), _time(m[2])
        elif m[3]=='after':
            a, b = _time(m[4]), _CLOSE
        else:
            a, b = _OPEN, _time(m[4])
        if not _OPEN <= a <= b <= _CLOSE:
            raise ValueError('Outside office hours')
        spans.append((a, b))
    spans.sort()
    if any(c < b for (_, b), (c, _) in zip(spans, spans[1:])):
        raise ValueError('Overlapping intervals')
    if not busy:
        spans = [(a, b) for (_, a), (b, _) in zip([(_OPEN, _OPEN)] + spans, spans + [(_CLOSE, _CLOSE)])]
    available = _span(_OPEN, _CLOSE)
    for a, b in spans:
        if b-a > clear:
            available &= ~_span(a, b)
    return available


@dataclass
class Window:
    free: int
    offset: int = 0
    minimum: int = 1
    maximum: int = 1440
    before: int = 0
    after: int = 0
    missed: int = 0
    late: int = 0
    end: int = _CLOSE

    def duration(self, start):
        """Maximal duration for one attendee, in minutes from a shared start time."""
        local = start + self.offset
        if not _OPEN <= local - self.before or local >= self.end:
            return 0
        if _span(local-self.before, local) & ~self.free:
            return 0
        # Trailing zeroes in the occupied mask count consecutive available minutes.
        busy = (~self.free) >> local
        for _ in range(self.missed):
            busy &= busy-1
        free = (busy & -busy).bit_length()-1
        return max(0, min(self.maximum, self.end-local, free - self.after + self.late))


def longest(week, spacing=30):
    """Return the common maximum and every (weekday, start minute) attaining it."""
    if not 1 <= spacing <= 1440 or not week or not all(week.values()):
        raise ValueError('Invalid schedule')
    best, starts = 0, []
    for day, people in week.items():
        minimum = max(person.minimum for person in people)
        for start in range(0, 1440, spacing):
            length = min(person.duration(start) for person in people)
            if length < max(minimum, best):
                continue
            if length > best:
                best, starts = length, []
            starts.append((day, start))
    return best, starts


def _rule(days, text):
    clear = re.fullmatch(r'can clear any meeting of (\d{1,3}) minutes or less from their schedule '
                         r'to accommodate the meeting', text)
    windows = {day: Window(_intervals(line, int(clear[1]) if clear else 0)) for day, line in days.items()}
    if clear or not text:
        return windows
    if m := re.fullmatch(r'needs a break for lunch on (\w+) from ('+_CLOCK+r') to ('+_CLOCK+r')', text):
        if m[1] not in _DAYS:
            raise ValueError
        windows[m[1]].free &= ~_span(_time(m[2]), _time(m[3], afternoon=True))
        return windows
    limit = re.fullmatch(r'prefers (?:short|long) meetings on (\w+)s and (\w+)s and accepts new meetings '
                         r'on these two days only if they are at (least|most) (\d{1,3}) (minutes?|hours?) long', text)
    if limit:
        amount = int(limit[4]) * (60 if limit[5].startswith('hour') else 1)
        for day in limit[1], limit[2]:
            if day not in _DAYS or not amount:
                raise ValueError
            if limit[3] == 'least':
                windows[day].minimum = amount
            else:
                windows[day].maximum = amount
        return windows
    for w in windows.values():
        if text == 'is in a timezone that is one hour ahead of other participants':
            w.offset = 60
        elif m := re.fullmatch(r'is fine to stay until (\d\d?pm) to accommodate the meeting', text):
            w.end = _time(m[1])
            w.free |= _span(_CLOSE, w.end)
        elif m := re.fullmatch(r'feels tired late in the day and requires the meeting to end before (\d\d?pm)', text):
            w.end = _time(m[1])
        elif m := re.fullmatch(r'can clear their morning schedule from ('+_CLOCK+r') to ('+_CLOCK+
                               r') \(if blocked\) everyday if needed', text):
            w.free |= _span(_time(m[1]), _time(m[2]))
        elif m := re.fullmatch(r'is flexible to miss (the last )?\(at most\) (\d{1,3}) minutes of the meeting', text):
            if m[1]:
                w.late = int(m[2])
            else:
                w.missed = int(m[2])
        elif m := re.fullmatch(r'asks the meeting to be scheduled such that (?:s?he|they) ha(?:s|ve) at least '
                               r'(\d{1,3}) minutes of free time (before|after) the meeting '
                               r'\(the free time must fall within (?:her|his|their) 9am to 5pm\)', text):
            if m[2] == 'before':
                w.before = int(m[1])
            else:
                w.after = int(m[1])
        else:
            raise ValueError('Unsupported scheduling condition')
    return windows


def meeting(text):
    if 'longest meeting' not in text or 'on the hour or half hour' not in text:
        return None
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    header, sep, _ = lines[0].partition(' work from 9 to 5 their local time on weekdays.')
    names = re.split(r', (?:and )?| and ', header)
    if (not sep or not 2 <= len(names) <= 24 or len(set(names)) != len(names)
            or not all(re.fullmatch(r'[\w-]{1,40}', n) for n in names)):
        return None
    data, rules, owner = {}, {}, None
    for line in lines[1:]:
        if line.startswith('Let X be the length of the longest meeting'):
            if 'number of possible options' not in line or 'X and Y' not in line:
                return None
            break
        if m := re.fullmatch(r"The schedule for ([\w-]+)'s week in their local time is as follows:", line):
            owner = m[1]
            if owner not in names or owner in data:
                return None
            data[owner] = {}
        elif line.partition(': ')[0] in _DAYS:
            day, _, body = line.partition(': ')
            if not owner or day in data[owner]:
                return None
            data[owner][day] = body
        else:
            name, _, body = line.partition(' ')
            if name not in names or name in rules or not body:
                return None
            rules[name] = body
    else:
        return None
    if data.keys() != set(names) or not all(days.keys() == set(_DAYS) for days in data.values()):
        return None
    people = [_rule(data[name], rules.get(name, '')) for name in names]
    length, starts = longest({day: [person[day] for person in people] for day in _DAYS})
    facts = {'people': len(people), 'minutes': length, 'options': len(starts),
             'first_starts': [f'{day} {t//60:02d}:{t%60:02d}' for day, t in starts[:10]]}
    return Calculation('intersection of weekday schedules', facts, f'{length}, {len(starts)}')
