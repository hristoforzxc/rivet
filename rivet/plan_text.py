"""Parse a complete scheduling request and replay its solution before returning it.

Unknown constraints are not optional. An unparsed line, contradictory units,
missing attendee or incomplete matrix sends the question back to the caller.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import re

from .calculation import Calculation, checkpoint
from .planning import DAY, MAX_STOPS, Visit, Stay, common_slot, itinerary, visits


METHODS = ('earliest common time', 'maximum visits with travel', 'direct multi-city itinerary')
# Optional plain-text contracts. Each describes a complete rendering. Never
# discard an unrecognized format instruction or apply it to another plan type.
FORMATS = {
    'slot': 'Return only the slot as Weekday, HH:MM - HH:MM (24-hour clock).',
    'tour': ('Return only SOLUTION: followed by one sentence per step. Use a 12-hour clock with AM or PM '
             'attached, no spaces. Use these sentences as needed, replacing the placeholders: '
             'You start at PLACE at TIME. You travel to PLACE in N minutes and arrive at TIME. '
             'You wait until TIME. You meet NAME for N minutes from TIME to TIME.'),
    'trip': ('Return only the itinerary. Write each stay on its own line as Days FIRST-LAST: CITY. '
             'Between consecutive stays write a separate line as Day N: Fly from CITY to CITY. '
             'Use numbers for FIRST, LAST and N. Count the flight day in both cities.'),
}
_CLOCK = r'[0-9]{1,2}:[0-5][0-9](?:[AaPp][Mm])?'
_PERSON = r"[^\W\d_][\w'’-]{0,39}"
_SITE = rf'{_PERSON}(?: {_PERSON}){{0,5}}'
_DAY = r'Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday'
_RU_DAY = r'понедельник|вторник|среда|четверг|пятница|суббота|воскресенье'
_HINT = re.compile(r"\b(?:schedul(?:e|ing) (?:a |the )?meetings?|(?:find|pick) (?:a |the )?common (?:slot|time)|"
                   r"meeting for [0-9]+ min(?:utes?)?|"
                   r"meet as many (?:friends|people)|travel (?:distances|times) (?:\(in |in )minutes|"
                   r"(?:plan|find) (?:a |the )?(?:trip|itinerary)|direct flights|"
                   r"составь(?:те)? (?:маршрут|расписание|план поездки)|(?:назнач\w*|запланиру\w*) встреч\w*|"
                   r"най(?:ди|дите) (?:общее время|свободное окно)|встреча на [0-9]+ мин(?:ут[аы]?)?)\b", re.I)


def relevant(text):
    return len(text) <= 48_000 and bool(_HINT.search(text))


def _need(condition):
    if not condition:
        raise ValueError('Incomplete or inconsistent planning request')


def _match(pattern, text):
    found = re.fullmatch(pattern, text)
    _need(found)
    return found


def _time(value):
    m = _match(r'([0-9]{1,2}):([0-5][0-9])([AaPp][Mm])?', value)
    hour = int(m[1])
    if m[3]:
        _need(1 <= hour <= 12)
        hour = hour % 12 + 12 * (m[3].lower() == 'pm')
    _need(hour < 24)
    return hour * 60 + int(m[2])


def _clock(minute, am_pm=False):
    h, m = divmod(minute, 60)
    if am_pm:
        return f'{h % 12 or 12}:{m:02d}' + ('AM' if h < 12 else 'PM')
    return f'{h:02d}:{m:02d}'


def _bind(method, request, value):
    return sha256('\0'.join((method, request, value)).encode('utf8')).digest()


@dataclass(frozen=True)
class CheckedPlan(Calculation):
    binding: bytes = b''

    def matches(self, request):
        return bool(self.value and self.method in METHODS and self.binding == _bind(self.method, request, self.value))


def _slot(days, blocks, duration, people):
    found = common_slot(days, blocks, duration)
    _need(found)
    day, start, end = found
    _need(days[day][0] <= start < end <= days[day][1] and end - start == duration)
    _need(all(end <= left or right <= start for left, right in blocks.get(day, ())))
    return METHODS[0], dict(people=people, days=len(days), minutes=duration), f'{day}, {_clock(start)} - {_clock(end)}'


def _short_calendar(lines):
    """One opening window per day and one line per attendee, in either language."""
    title = _match(r'(?i)(?:Встреча на ([0-9]{1,4}) мин(?:ут[аы]?)?|Meeting for ([0-9]{1,4}) min(?:utes?)?)\.?',
                   lines.pop(0))
    ru = title[1] is not None
    duration = int(title[1] or title[2])
    span = rf'({_CLOCK}) ?[-–—] ?({_CLOCK})'
    weekdays = _RU_DAY if ru else _DAY
    free = r'свобод(?:ен|на|ны)' if ru else 'free'
    occupied = r'занят[аы]?' if ru else 'busy'
    days, groups, blocks = {}, {}, defaultdict(list)
    day = None
    for line in lines:
        if m := re.fullmatch(rf'({weekdays})[: ]+{span}', line, re.I):
            day = m[1].capitalize()
            _need(day not in days)
            days[day] = (_time(m[2]), _time(m[3]))
            groups[day] = set()
            continue
        m = _match(rf'(?i)({_PERSON}) (?:{free}|{occupied} (.+))', line)
        name = m[1].casefold()
        _need(day and name not in groups[day])
        groups[day].add(name)
        if m[2]:
            for interval in m[2].split(','):
                a, b = _match(span, interval.strip()).groups()
                blocks[day].append((_time(a), _time(b)))
    _need(day and groups[day] and all(g == groups[day] for g in groups.values()))
    return _slot(days, blocks, duration, len(groups[day]))


_INTRO = (
    'You are an expert at scheduling meetings.',
    'You are given a few constraints on the existing schedule of each participant, the meeting duration, '
    'and possibly some preferences on the meeting time.',
    'Note there exists a solution that works with existing schedule of every participant.',
    'Here are a few example tasks and solutions:',
    'TASK:',
)
_FREE = r"(?: ?has no meetings the whole| is free the entire|'s calendar is wide open the entire) (day|week)\."
_BUSY = r' (?:has blocked their calendar|is busy|has meetings) on (.+?)[;.]?'
_PREF = (rf'({_PERSON}) (?:can ?not meet|would rather not meet|(?:do|does) not want to meet|'
         r'would like to avoid more meetings) on (.+)')
_EARLY = (r'(?:The group|You|We) would like to (?:meet|schedule the meeting) '
          r'at (?:their|our|your) earli(?:e)?st availability')


def _calendar(lines):
    # Delimit the list of people before interpreting any time or preference.
    while lines and lines[0].startswith(_INTRO):
        for phrase in _INTRO:
            if lines[0].startswith(phrase):
                lines[0] = lines[0][len(phrase):].strip()
                if not lines[0]:
                    lines.pop(0)
                break
    title = _match(r'(?:You need to schedule|Schedule|Find a time for) a meeting for (.{1,1200}?) '
                   r'for (half an hour|one hour|an hour|[0-9]{1,4} minutes?) between (?:the work hours of )?'
                   rf'({_CLOCK}) (?:to|and) ({_CLOCK}) on (?:either )?(.{{1,128}})\.', lines.pop(0))
    names = re.split(r', (?:and )?| and ', title[1])
    _need(1 <= len(names) <= 32 and len({n.casefold() for n in names}) == len(names)
          and all(re.fullmatch(_PERSON, n) for n in names))
    duration = {'half an hour': 30, 'one hour': 60, 'an hour': 60}.get(title[2])
    if duration is None:
        duration = int(title[2].split()[0])
    day_list = re.split(r', (?:or )?| or ', title[5])
    hours = _time(title[3]), _time(title[4])
    days = dict.fromkeys(day_list, hours)
    _need(len(day_list) == len(days) and all(re.fullmatch(_DAY, d) for d in days))
    if re.fullmatch(r'Here are the existing schedules for everyone during the days?:', lines[0]):
        lines.pop(0)
    pending = set(names)
    blocks = defaultdict(list)
    while pending:
        line = lines.pop(0)
        candidates = [n for n in pending if line.startswith((n + ' ', n + "'s ", n + 'has no meetings '))]
        _need(len(candidates) == 1)
        name = candidates[0]
        pending.remove(name)
        body = line[len(name):]
        if free := re.fullmatch(_FREE, body):
            _need(free[1] == 'week' or len(days) == 1)
            continue
        day = None
        for entry in _match(_BUSY, body)[1].split(', '):
            if ' during ' in entry:
                day, entry = entry.split(' during ', 1)
            _need(day in days)
            interval = _match(rf'({_CLOCK}) (?:to|-) ({_CLOCK})', entry)
            blocks[day].append((_time(interval[1]), _time(interval[2])))
    if lines and lines[-1] == 'SOLUTION:':
        lines.pop()
    tail = ' '.join(lines)
    _need(tail.endswith('.'))
    clauses = tail[:-1].split('. ')
    _need(re.fullmatch(r"Find (?:a time that works for everyone's schedule and constraints|the earliest time|"
                       r"a common time|the earliest available slot)|" + _EARLY, clauses.pop()))
    if clauses and re.fullmatch(_EARLY, clauses[-1]):
        clauses.pop()
    # A continuation such as "Tuesday. Wednesday after 14:00." belongs to
    # the preceding restriction. A bare day without that context is ambiguous.
    owner = None
    for clause in clauses:
        if m := re.fullmatch(_PREF, clause):
            owner, clause = m.groups()
        _need(owner in names)
        m = _match(rf'({_DAY})(?: (before|after) ({_CLOCK}))?', clause)
        _need(m[1] in days)
        a, b = 0, DAY
        if m[2] == 'after':
            a = _time(m[3])
        if m[2] == 'before':
            b = _time(m[3])
        if a < b:
            blocks[m[1]].append((a, b))
    return _slot(days, blocks, duration, len(names))


def _tour(origin, start, jobs, travel):
    locations = {origin} | {job.site for job in jobs}
    _need(len({s.casefold() for s in locations}) == len(locations))
    _need(len({job.name.casefold() for job in jobs}) == len(jobs))
    _need(set(travel) == {(a, b) for a in locations for b in locations if a != b})
    result = visits(origin, start, jobs, travel)
    _need(result is not None)
    here, t = origin, start
    pending = {job.name: job for job in jobs}
    lines = ['SOLUTION:', f'You start at {origin} at {_clock(start, True)}.']
    for stop in result.stops:
        job = pending.pop(stop.name)
        _need(job.site == stop.site)
        if here != stop.site:
            cost = travel[here, stop.site]
            t += cost
            here = stop.site
            lines.append(f'You travel to {here} in {cost} minutes and arrive at {_clock(t, True)}.')
        _need(t == stop.arrival and t <= stop.start)
        if t < stop.start:
            lines.append(f'You wait until {_clock(stop.start, True)}.')
        _need(job.opens <= stop.start < stop.end <= job.closes and stop.end - stop.start == job.duration)
        t = stop.end
        lines.append(f'You meet {job.name} for {job.duration} minutes from {_clock(stop.start, True)} to {_clock(t, True)}.')
    _need(t == result.finish)
    return METHODS[1], dict(available=len(jobs), met=len(result.stops), finish=_clock(t)), '\n'.join(lines)


def _appointments(lines):
    _match(rf'(?:You are visiting {_SITE} for the day and want to meet|Meet) as many (?:friends|people) as possible\.'
           r'(?: Solve the problem by considering various different schedules and picking the best one to optimize your goals\.)?',
           lines.pop(0))
    _match(r'Travel (?:distances|times) (?:\(in minutes\)|in minutes):', lines.pop(0))
    travel = {}
    while lines and (m := re.fullmatch(rf'({_SITE}) to ({_SITE}): ([0-9]{{1,4}})\.?', lines[0])):
        _need(len(travel) < MAX_STOPS * (MAX_STOPS+1) and (m[1], m[2]) not in travel)
        travel[m[1], m[2]] = int(m[3])
        lines.pop(0)
    if lines and lines[-1] == "Your response should start with 'SOLUTION:'.":
        lines.pop()
    body = ' '.join(lines).removeprefix('CONSTRAINTS: ')
    _need(body.endswith('.'))
    sentences = body[:-1].split('. ')
    m = _match(rf'You (?:arrive|start) at ({_SITE}) at ({_CLOCK})', sentences.pop(0))
    origin, start = m[1], _time(m[2])
    _need(2 <= len(sentences) <= 2 * MAX_STOPS and not len(sentences) % 2)
    jobs = []
    for i in range(0, len(sentences), 2):
        w = _match(rf'({_PERSON}) (?:will be|is) at ({_SITE}) from ({_CLOCK}) to ({_CLOCK})', sentences[i])
        n = _match(rf"(?:You'd like to meet|Meet) ({_PERSON}) for (?:a minimum of |at least )?([0-9]{{1,4}}) minutes?",
                   sentences[i+1])
        _need(w[1] == n[1])
        jobs.append(Visit(w[1], w[2], _time(w[3]), _time(w[4]), int(n[2])))
    return _tour(origin, start, jobs, travel)


_EVENTS = (
    rf'(?:You (?:plan to visit relatives|are going to attend a wedding|want to meet a friend|have to attend a workshop) in|'
    rf'You would like to meet your friends at) (?P<city>{_SITE}) between day (?P<a>[0-9]{{1,4}}) and day (?P<b>[0-9]{{1,4}})'
    r'(?: to tour together)?',
    rf'From day (?P<a>[0-9]{{1,4}}) to day (?P<b>[0-9]{{1,4}}), there is an? annual show you want to attend in (?P<city>{_SITE})',
    rf'During day (?P<a>[0-9]{{1,4}}) and day (?P<b>[0-9]{{1,4}}), you have to attend a conference in (?P<city>{_SITE})',
    rf'You must be in (?P<city>{_SITE}) from day (?P<a>[0-9]{{1,4}}) to day (?P<b>[0-9]{{1,4}})',
)


def _route(lengths, required, edges, total):
    _need(required.keys() <= lengths.keys())
    _need(len({s.casefold() for s in lengths}) == len(lengths))
    plan = itinerary([Stay(s, n, tuple(required.get(s, ()))) for s, n in lengths.items()], edges, total)
    _need(plan and len(plan) == len(lengths) and {x.site for x in plan} == lengths.keys())
    prev = None
    day = 1
    lines = []
    for leg in plan:
        _need(day == leg.first and leg.last - day + 1 == lengths[leg.site])
        _need(all(day <= a <= b <= leg.last for a, b in required.get(leg.site, ())))
        if prev is not None:
            _need((prev, leg.site) in edges)
            lines.append(f'Day {day}: Fly from {prev} to {leg.site}.')
        lines.append(f'Days {day}-{leg.last}: {leg.site}.')
        prev, day = leg.site, leg.last
    _need(day == total)
    return METHODS[2], dict(cities=len(plan), days=total, shared_transfer_days=True), '\n'.join(lines)


def _trip(lines):
    _need(len(lines) >= 4 and lines[-3] in ('Here are the cities that have direct flights:', 'Direct flights:'))
    body = ' '.join(lines[:-3])
    _need(body.endswith('.'))
    clauses = body[:-1].split('. ')
    m = _match(r'You plan to visit ([0-9]{1,2}) (?:European )?cities for ([0-9]{1,4}) days in total', clauses.pop(0))
    count, total = int(m[1]), int(m[2])
    _need(2 <= count <= MAX_STOPS and len(clauses) <= 128)
    _need(clauses.pop(0) == 'You only take direct flights to commute between cities')
    _need(lines[-1] in ('Find a trip plan.', f'Find a trip plan of visiting the cities for {total} days '
                        'by taking direct flights to commute between them.'))
    lengths, required = {}, defaultdict(list)
    for clause in clauses:
        if m := re.fullmatch(rf'You (?:would like to visit|plan to stay in) ({_SITE}) for ([0-9]{{1,4}}) days?', clause):
            city, n = m[1], int(m[2])
        elif m := re.fullmatch(rf'You want to spend ([0-9]{{1,4}}) days? in ({_SITE})', clause):
            city, n = m[2], int(m[1])
        else:
            for event in _EVENTS:
                if m := re.fullmatch(event, clause):
                    required[m['city']].append((int(m['a']), int(m['b'])))
                    break
            else:
                raise ValueError('Unknown trip requirement')
            continue
        _need(city not in lengths)
        lengths[city] = n
    _need(len(lengths) == count)
    edges = set()
    for link in lines[-2].removesuffix('.').split(', '):
        if link.startswith('from '):
            a, b = link[5:].split(' to ')
        else:
            a, b = link.split(' and ')
            edges.add((b, a))
        edges.add((a, b))
    return _route(lengths, required, edges, total)


def solve(request):
    if not 0 < len(request) <= 48_000 or not relevant(request):
        return None
    lines = [' '.join(line.split()) for line in request.splitlines() if line.strip()]
    if not lines or len(lines) > 300:
        return None
    checkpoint()
    try:
        first = lines[0]
        if first.lower().startswith(('встреча на ', 'meeting for ')):
            kind, parser = 'slot', _short_calendar
        elif first.startswith('You plan to visit '):
            kind, parser = 'trip', _trip
        elif first.startswith(('You are visiting ', 'Meet as many ')):
            kind, parser = 'tour', _appointments
        else:
            kind, parser = 'slot', _calendar
        if lines[-1] == FORMATS[kind]:
            lines.pop()
        method, facts, value = parser(lines)
    except (ValueError, LookupError):
        return None
    checkpoint()
    return CheckedPlan(method, facts, value, _bind(method, request, value))
