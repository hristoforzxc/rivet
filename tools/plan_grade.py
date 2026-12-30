"""Grade completed Natural Plan answers in a separate process for each suite.

Only the three source-verified evaluator programs are loaded. Generated text
is always data. The second check requires every printed step to be valid,
including timestamps that the upstream text scorer does not read.
"""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import re
import sys
from types import ModuleType

from . import plan_split as split
from .scorecard import require


_TIME = r'(?:0?[1-9]|1[0-2]):[0-5][0-9](?:AM|PM)'
_SLOT = r'([A-Za-z]+), ((?:[01]?[0-9]|2[0-3]):[0-5][0-9]) - ((?:[01]?[0-9]|2[0-3]):[0-5][0-9])'


def evaluator(folder, suite):
    require(suite in split.SETS, 'Unknown evaluation suite')
    name = f'evaluate_{suite}.py'
    raw = split.load(folder, name)
    module = ModuleType('pinned_' + suite)
    exec(compile(raw, name, 'exec'), module.__dict__)
    return module


def minutes(value):
    h, m = value.split(':')
    if m.endswith(('AM', 'PM')):
        require(re.fullmatch(_TIME, value), 'Invalid 12-hour clock')
        return (int(h) % 12 + 12 * (m.endswith('PM'))) * 60 + int(m[:2])
    require(re.fullmatch(r'(?:[01]?[0-9]|2[0-3]):[0-5][0-9]', value), 'Invalid 24-hour clock')
    return 60 * int(h) + int(m)


def feasible_slot(text, prompt):
    """Reconstruct occupied minutes independently, including all personal restrictions."""
    m = re.fullmatch(r'(?:SOLUTION:\s*)?' + _SLOT + r'\.?', text.strip())
    if not m:
        return False
    day, start, end = m[1], minutes(m[2]), minutes(m[3])
    task = prompt.split('TASK:')[-1].strip()
    lines = [line.strip() for line in task.splitlines() if line.strip()]
    title = re.search(r'for (one|half an) hour between the work hours of (\d+:\d+) to (\d+:\d+) on (.+)\.', lines[0])
    if not title or not lines[1].startswith('Here are the existing schedules'):
        return False
    length = 60 if title[1] == 'one' else 30
    first, last = minutes(title[2]), minutes(title[3])
    days = re.findall(r'\b[A-Za-z]+day\b', title[4])
    if not (day in days and end - start == length and first <= start < end <= last):
        return False
    blocked = {d: bytearray(1440) for d in days}

    def block(d, a, b):
        require(0 <= a <= b <= 1440 and d in blocked, 'Inconsistent calendar restriction')
        blocked[d][a:b] = b'\x01' * (b-a)

    people = re.split(', | and ', lines[0].split('meeting for ')[1].split(' for ')[0])
    for row in lines[2:2+len(people)]:
        if ' during ' not in row:
            if not any(phrase in row for phrase in ('no meetings', 'free the entire', 'wide open')):
                return False
            continue
        d = None
        for item in row.rstrip(';').split(', '):
            if ' during ' in item:
                prefix, item = item.split(' during ')
                d = prefix.split()[-1]
            if d not in blocked or not re.fullmatch(r'\d+:\d+ to \d+:\d+', item):
                return False
            a, b = map(minutes, item.split(' to '))
            block(d, a, b)
    tail = ' '.join(lines[2+len(people):]).split('Find a time')[0]
    for clause in tail.strip().split('. '):
        if not clause or 'availability' in clause:
            continue
        r = re.fullmatch(r'(?:.+ on )?([a-zA-Z]+day)(?: (before|after) (\d+:\d+))?\.?', clause)
        if not r or r[1] not in blocked:
            return False
        block(r[1], minutes(r[3]) if r[2] == 'after' else 0, minutes(r[3]) if r[2] == 'before' else 1440)
    if any(blocked[day][start:end]):
        return False
    if 'availability' in tail:
        for d in days:
            earliest = blocked[d].find(bytes(length), first, last)
            if earliest >= 0:
                return (d, earliest) == (day, start)
    return True


def full_tour(text, row, target):
    """Replay every minute. A valid prefix does not excuse any invalid suffix."""
    (where, start), *constraints = row['constraints']
    pending = {name: (site, [minutes(x.strip()) for x in span.split('to')], int(length))
               for name, site, span, length in constraints}
    require(len(pending) == len(constraints), 'Ambiguous attendee reference')
    time = minutes(start)
    if not text.startswith('SOLUTION:') or not text.rstrip().endswith('.'):
        return False
    steps = [s.strip() for s in text[len('SOLUTION:'):].strip()[:-1].split('.')]
    start_step = re.fullmatch(rf'You start at (.+) at ({_TIME})', steps[0])
    if not start_step or start_step[1] != where or minutes(start_step[2]) != time:
        return False
    for step in steps[1:]:
        if m := re.fullmatch(rf'You travel to (.+) in ([0-9]{{1,4}}) minutes? and arrive at ({_TIME})', step):
            cost = row['dist_matrix'].get(where, {}).get(m[1])
            if cost is None or cost != int(m[2]) or time + cost != minutes(m[3]):
                return False
            where, time = m[1], time + cost
        elif m := re.fullmatch(rf'You wait until ({_TIME})', step):
            if minutes(m[1]) <= time:
                return False
            time = minutes(m[1])
        elif m := re.fullmatch(rf'You meet (.+) for ([0-9]{{1,4}}) minutes? from ({_TIME}) to ({_TIME})', step):
            if m[1] not in pending:
                return False
            site, (opens, closes), duration = pending.pop(m[1])
            end = minutes(m[4])
            if (site != where or time != minutes(m[3]) or end - time != int(m[2]) or end - time < duration
                    or time < opens or end > closes):
                return False
            time = end
        else:
            return False
    return len(constraints) - len(pending) == target


def full_itinerary(text, row):
    """Check printed legs, durations, dated events and connectivity, allowing alternate routes."""
    cities = [city for city in row['cities'].split('**') if city]
    lengths = [int(value) for value in row['durations'].split('**') if value]
    require(len(cities) == len(lengths) and len(cities) >= 2 and len(set(cities)) == len(cities)
            and min(lengths) > 0, 'Invalid trip reference')
    lines = text.strip().splitlines()
    if len(lines) != 2 * len(cities) - 1:
        return False
    asked, links = row['prompt_0shot'].split('Here are the cities that have direct flights:')
    edges = set()
    for link in links.strip().split('.')[0].split(', '):
        if link.startswith('from '):
            a, b = link[5:].split(' to ')
        else:
            a, b = link.split(' and ')
            edges.add((b, a))
        edges.add((a, b))
    durations = dict(zip(cities, lengths, strict=True))
    dates = {}
    day, prev = 1, None
    for i in range(len(cities)):
        m = re.fullmatch(r'Days ([0-9]+)-([0-9]+): ([\w -]+)\.', lines[2*i].strip())
        if not m or m[3] not in durations:
            return False
        city = m[3]
        length = durations.pop(city)
        end = day + length - 1
        if i and ((prev, city) not in edges or lines[2*i-1].strip() != f'Day {day}: Fly from {prev} to {city}.'):
            return False
        if (int(m[1]), int(m[2])) != (day, end):
            return False
        dates[city] = day, end
        prev, day = city, end
    for sentence in asked.split('.'):
        days = [int(n) for n in re.findall(r'\bday (\d+)\b', sentence)]
        if not days:
            continue
        mentioned = [c for c in dates if re.search(r'\b' + re.escape(c) + r'\b', sentence)]
        if len(mentioned) != 1 or len(days) != 2:
            return False
        a, b = dates[mentioned[0]]
        if not a <= days[0] <= days[1] <= b:
            return False
    return f' for {day} days in total.' in asked and not durations


def upstream(module, suite, row, text):
    """Run the pinned scorer. Only malformed predictions may receive a parsing failure."""
    require(suite in split.SETS, 'Unknown task')
    if not isinstance(text, str) or not text.strip() or len(text) > 10_000:
        return False, None
    if suite == split.SETS[0]:
        reference = row['golden_plan']
        try:
            return module.compute_solve_rate([text], [reference]) == 1, None
        except (OverflowError, ValueError):
            return False, None
    if suite == split.SETS[1]:
        (start, at), *appointments = row['constraints']
        args = module.process_constraints(appointments), start, at, row['dist_matrix']
        with redirect_stdout(io.StringIO()):
            target = module.validator_from_text(row['golden_plan'], *args)
            try:
                score = module.validator_from_text(module.parse_text_plan(text), *args)
            except (IndexError, KeyError, OverflowError, ValueError):
                return False, target
        return score == target, target
    cities, durations = row['cities'], row['durations']
    try:
        return module.compute_score([cities], [durations], [text]) == 1, None
    except (IndexError, OverflowError, ValueError):
        return False, None


def assess(module, suite, row, text):
    require(isinstance(text, str) and text.strip() and len(text) <= 10_000, 'Invalid answer')
    passed, target = upstream(module, suite, row, text)
    if suite == split.SETS[0]:
        strict = feasible_slot(text, row['prompt_0shot'])
    elif suite == split.SETS[1]:
        strict = full_tour(text, row, target)
    else:
        strict = full_itinerary(text, row)
    return passed, strict


def grade(folder, suite, answers, *, primary_only=False):
    module = evaluator(folder, suite)
    rows = split.source(folder, suite)
    if primary_only:
        return {key: upstream(module, suite, rows[key], text)[0] for key, text in answers.items()}
    return {key: assess(module, suite, rows[key], text) for key, text in answers.items()}


if __name__ == '__main__':
    directory, name, *flags = sys.argv[1:]
    require(flags in ([], ['--primary-only']), 'Unknown grader option')
    result = grade(Path(directory), name, json.load(sys.stdin.buffer), primary_only=bool(flags))
    print(json.dumps(result, ensure_ascii=True, allow_nan=False))
