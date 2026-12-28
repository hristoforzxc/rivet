"""Calendar and duration primitives for text with explicit chained assignments."""

from datetime import date, timedelta
import operator
import re

from .calculation import Calculation


_DAYS = 'Monday Tuesday Wednesday Thursday Friday Saturday Sunday'.split()
_MONTHS = ('January February March April May June July August September October November December').split()
_NAMES = {key: i for i, name in enumerate(_MONTHS, 1) for key in (name, name[:3])}
_MONTH = '(?:' + '|'.join(_NAMES) + ')'
_DATE = re.compile(fr'\b(?:\d{{4}}-(?:\d{{1,2}}|{_MONTH})-\d{{1,2}}|\d{{1,2}}[-/]\d{{1,2}}[-/]\d{{4}}|'
                   fr'{_MONTH} \d{{1,2}}, \d{{4}}|\d{{1,2}} {_MONTH},? \d{{4}})\b')
_WEEKDAY = re.compile(r'\b(' + '|'.join(_DAYS) + r')\b')
_HMS = re.compile(r'\b(\d{1,5}):(\d{1,2}):(\d{1,2})\b')
_TRAVEL = re.compile(r'\b(\d{1,5}):(\d{1,2})(?::(\d{1,2}))?\s*(?:\(hh:mm(?::ss)?\)\s*)?later\b', re.I)
_CLOCK = re.compile(r'(?<![\w:.-])(\d{1,2})(?::(\d{1,2})(?::(\d{1,2}))?)?\s*(AM|PM|\(24hr\))(?!\w)')
_UNIT = re.compile(r'\b(\d{1,6}) (days?|weeks?|months?|years?|hours?)\b')
_OFFSET = re.compile(r'([+-])(\d\d)([0-5]\d)\b')
_DIGITAL = re.compile(r'\b\d{1,2}[-/]\d{1,2}[-/]\d{4}\b')


class InvalidDate(ValueError):
    """A date is impossible under the specified calendar, not just underspecified."""


def _date(year, month, day):
    try:
        return date(int(year), int(month), int(day))
    except ValueError as exc:
        raise InvalidDate('Invalid calendar date') from exc


def _order(dates):
    orders = set()
    for value in dates:
        if _DIGITAL.fullmatch(value):
            if '-' in value and '/' in value:
                raise ValueError('Mixed date separators')
            first, second, _ = map(int, re.split('[-/]', value))
            if first > 12:
                orders.add('dm')
            if second > 12:
                orders.add('md')
    if len(orders) > 1:
        raise ValueError('Conflicting numeric date orders')
    return next(iter(orders), None)


def _read_date(token, order):
    if not _DATE.fullmatch(token) or order not in (None, 'md', 'dm') or '-' in token and '/' in token:
        raise ValueError('Unsupported date or order')
    a, b, c = re.split(r'[-/ ]', token.replace(',', ''))
    if len(a)==4 and a.isdigit():
        return _date(a, _NAMES.get(b, b), c)
    if a in _NAMES:
        return _date(c, _NAMES[a], b)
    if b in _NAMES:
        return _date(c, _NAMES[b], a)
    if order is None and int(a)!=int(b):
        raise ValueError('Ambiguous day and month')
    return _date(c, a, b) if order=='md' else _date(c, b, a)


def _write_date(value, template, order):
    y, m, d = value.year, value.month, value.day
    if re.match(r'^\d{4}-[A-Za-z]', template):
        month = _MONTHS[m - 1]
        if len(template.split('-')[1]) == 3:
            month = month[:3]
        return f'{y:04d}-{month}-{d:02d}'
    if template=='yyyy-mm-dd' or re.match(r'^\d{4}-', template):
        return value.isoformat()
    if _DIGITAL.fullmatch(template) or template in ('mm/dd/yyyy', 'dd/mm/yyyy', 'mm-dd-yyyy', 'dd-mm-yyyy'):
        if template.startswith(('mm', 'dd')):
            order = template[0] + ('d' if template[0] == 'm' else 'm')
        if order is None and d != m:
            raise ValueError('Output order cannot be inferred')
        a, b = (m, d) if order == 'md' else (d, m)
        return f'{a:02d}-{b:02d}-{y:04d}'.replace('-', '/' if '/' in template else '-')
    original = re.search(_MONTH, template)
    if not original:
        raise ValueError('Unsupported date format')
    month = _MONTHS[m-1]
    if len(original[0])==3:
        month = month[:3]
    lead = f'{d:02d} {month}' if template[0].isdigit() else f'{month} {d:02d}'
    return lead + (', ' if ',' in template else ' ') + str(y)


def shift(value, number, unit):
    if unit in ('day', 'week'):
        return value + timedelta(days=number * (7 if unit=='week' else 1))
    if unit not in ('year', 'month'):
        raise ValueError('Expected calendar units')
    year, month = divmod(value.year*12 + value.month-1 + number*(12 if unit=='year' else 1), 12)
    return _date(year, month+1, value.day)


def _calendar(text):
    tokens = _DATE.findall(text)
    if not 1 <= len(tokens) <= 2:
        return None
    order = _order(tokens)
    amounts = [(int(n), unit.rstrip('s')) for n, unit in _UNIT.findall(text)]
    lower = text.lower()
    formats = set(re.findall(r'\b(?:yyyy-mm-dd|mm/dd/yyyy|dd/mm/yyyy|dd-mm-yyyy|mm-dd-yyyy)\b', lower))
    if len(formats) > 1:
        return None
    template = next(iter(formats), tokens[0])
    if formats and template.startswith(('mm', 'dd')) and order is None:
        order = 'md' if template.startswith('mm') else 'dm'
    if len(tokens) == 1 and 'what year' in lower:
        # An ambiguous day/month can still yield a unique year. Validate at least one reading.
        _read_date(tokens[0], order or 'md')
        year = int(re.search(r'\b\d{4}\b', tokens[0])[0])
        if age := re.search(r'(\d{1,4})(?:st|nd|rd|th)? anniversary', lower):
            before, _, after = lower.partition('what year')
            if 'established' in before and 'anniversary' in after:
                return year + int(age[1])
            if 'anniversary' in before and 'established' in after:
                return year - int(age[1])
            return None
        if len(amounts)==1 and amounts[0][1]=='year' and 'construction' in lower:
            if 'started construction' in lower:
                return year+amounts[0][0]
            if 'ended construction' in lower:
                return year-amounts[0][0]
        return None
    values = [_read_date(token, order) for token in tokens]
    if len(values) == 2:
        a, b = values
        if not amounts and 'how many days' in lower:
            people = re.findall(r'\b(\w+) was born on ', lower)
            compare = re.search(r'how many days is (\w+) (older|younger) than (\w+)\?', lower)
            if compare and len(people) == 2 and set(people) == {compare[1], compare[3]} and len(set(people)) == 2:
                births = dict(zip(people, values))
                distance = (births[compare[3]] - births[compare[1]]).days
                distance *= 1 if compare[2] == 'older' else -1
                return distance if distance >= 0 else None
        if 'months' in lower and ('months old' in lower or 'months younger' in lower) and a.day==b.day:
            return abs((b.year-a.year)*12 + b.month-a.month)
        if 'years old' in lower and 'birthday' in lower and b>=a:
            return b.year-a.year - ((b.month,b.day)<(a.month,a.day))
        if period := re.search(r'\bevery (\d{1,5}) days?\b', text):
            step = int(period[1])
            if not step or 'next' not in lower or b<a:
                return None
            nxt = a + timedelta(days=((b-a).days//step + 1)*step)
            return _write_date(nxt, tokens[-1], order)
        if len(amounts)==1 and amounts[0][1]=='day':
            if 'were born' in lower and 'days old' in lower:
                names = re.search(r'(\w+) and (\w+) were born', text)
                if not names:
                    return None
                if 'When '+names[2]+' was' in text and 'was '+names[1]+' in days' in text:
                    return amounts[0][0] + (b-a).days
                if 'When '+names[1]+' was' in text and 'was '+names[2]+' in days' in text:
                    return amounts[0][0] + (a-b).days
                return None
            if 'days old on' in lower or 'been going on for' in lower:
                return amounts[0][0] + (b-a).days
        if 'in days' in lower and ('born' in lower or 'birthdate' in lower) and not amounts:
            return abs((b-a).days)
        return None
    if len(amounts) != 1:
        return None
    amount, unit = amounts[0]
    if re.search(r'\b(?:ago|before (?:it|me|now)|delivered on)\b', lower):
        amount = -amount
    elif not re.search(r'\b(?:from now|after (?:it|me|today)|moved forward)\b', lower) and not (
            'expires on' in lower and re.search(r'\bfrom expir(?:y|ation)\b', lower)):
        return None
    if ('yesterday' in lower and 'day after yesterday' not in lower or
            'tomorrow' in lower and 'day before tomorrow' not in lower):
        return None
    result = shift(values[0], amount, unit)
    return _write_date(result, template, order)


def _clock(match):
    hour, minute, second = (int(value or 0) for value in match.groups()[:3])
    if match[4] != '(24hr)':
        if not 1 <= hour <= 12:
            raise ValueError('Invalid 12-hour time')
        hour = hour%12 + 12*(match[4]=='PM')
    if hour >= 24 or minute >= 60 or second >= 60:
        raise ValueError('Invalid time')
    return hour*3600 + minute*60 + second


def _duration(seconds):
    h, rest = divmod(seconds, 3600)
    return h, *divmod(rest, 60)


def _zone(text):
    clocks = list(_CLOCK.finditer(text))
    offsets = [(1 if sign=='+' else -1) * (int(h)*60+int(m))*60 for sign,h,m in _OFFSET.findall(text)]
    if len(offsets)!=2 or any(abs(t)>14*3600 for t in offsets):
        return None
    if len(clocks) == 2 and 'duration' in text:
        delta = _clock(clocks[1]) - _clock(clocks[0]) + offsets[0] - offsets[1]
        if delta < 0:
            delta += 86400
        if delta < 0:
            return None
        days, tail = divmod(delta, 86400)
        return (days, *_duration(tail))
    if len(clocks) == 1 and re.search(r'\bwhat (?:is the )?time\b', text, re.I):
        duration = 0
        seconds = bool(clocks[0][3])
        if re.search(r'\b(?:later|earlier|after|before)\b', text, re.I):
            delays = _TRAVEL.findall(text)
            if len(delays) != 1 or len(re.findall(r'\b(?:later|earlier|after|before)\b', text, re.I)) != 1:
                return None
            hours, minutes, secs = delays[0]
            if max(int(minutes), int(secs or 0)) >= 60:
                return None
            duration = int(hours)*3600 + int(minutes)*60 + int(secs or 0)
            seconds |= bool(secs)
        day, sec = divmod(_clock(clocks[0]) + duration + offsets[1]-offsets[0], 86400)
        h,m,s = _duration(sec)
        return ('same_day' if not day else f'{day:+d}') + f', {h:02d}:{m:02d}' + (f':{s:02d}' if seconds else '')
    return None


def _elapsed(text):
    clocks = [_clock(m) for m in _CLOCK.finditer(text)]
    start = re.search(r'\b(?:s[tr]arted|began)\b', text)
    end = re.search(r'\b(?:finished|ended)\b', text)
    if len(clocks) == 2 and start and end:
        if start.start() > end.start():
            clocks.reverse()
        if re.search(r'\b(?:finished|ended) (?:at [^,?]{1,30} )?(?:on )?the next day\b', text):
            return _duration(86400 + clocks[1] - clocks[0])
        if clocks[0]>clocks[1] and 'next day' not in text:
            return None
        return _duration((clocks[1]-clocks[0])%86400)
    if clocks:
        return None
    digital = [tuple(map(int, m)) for m in _HMS.findall(text)]
    if digital:
        if any(m>=60 or s>=60 for h,m,s in digital):
            raise ValueError('Invalid duration')
        seconds = sum(h*3600+m*60+s for h,m,s in digital)
        if 'average' in text and len(digital)>1:
            if seconds % len(digital):
                raise ValueError('Nonintegral seconds')
            return _duration(seconds//len(digital))
        if len(digital)!=1:
            return None
        rest = _HMS.sub('', text)
    elif m := re.search(r'(?:(\d{1,4}) hours?, )?(\d{1,5}) minutes?,? and (\d{1,3}) seconds?', text):
        seconds = int(m[1] or 0)*3600 + int(m[2])*60 + int(m[3])
        rest = text[:m.start()] + text[m.end():]
    else:
        return None
    if not re.search(r'\b(?:same rate|same pace|on average|time taken|takes)\b', text, re.I):
        return None
    counts = list(map(int, re.findall(r'\b(\d{1,6})\s+[A-Za-z]+\b', rest)))
    if len(counts)==1 and re.search(r'\b(?:one|a|an) [a-z]+\b', rest):
        counts.insert(0, 1)
    if len(counts)!=2 or not counts[0] or seconds*counts[1] % counts[0]:
        return None
    return _duration(seconds*counts[1] // counts[0])


def _weekday(text):
    days, amounts = _WEEKDAY.findall(text), _UNIT.findall(text)
    if len(days)!=1 or len(amounts)!=1:
        return None
    start = _DAYS.index(days[0])
    n, unit = amounts[0]
    n = int(n)
    if unit.startswith('day'):
        if 'before now' in text or 'ago' in text:
            n = -n
        elif not re.search(r'\b(?:in \d+ days?|from now)\b', text):
            return None
        return _DAYS[(start+n)%7]
    if not unit.startswith('hour'):
        return None
    clocks = list(_CLOCK.finditer(text))
    if clocks:
        if len(clocks) != 1 or 'from now' not in text or 'noon' in text:
            return None
        low = high = _clock(clocks[0]) // 3600
    elif 'before noon' in text:
        low, high = 0, 11
    elif 'after noon' in text:
        low, high = 12, 23
    elif 'If it is ' in text and 'from now' in text:
        low, high = 0, 23
    else:
        return None
    possible = sorted({_DAYS[(start+(n+d)//24)%7] for d in (low, high)})
    if 'could' in text or 'day(s)' in text:
        return '['+', '.join(possible)+']'
    return possible[0] if len(possible)==1 else ('unanswerable' if 'unanswerable' in text else None)



def _stamp(entry, order, earliest):
    """Parse a whole entry, preserving the distinction between clock and calendar time."""
    entry = entry.strip().removeprefix('on ').removeprefix('at ').lstrip()
    if clock := _CLOCK.fullmatch(entry):
        return False, _clock(clock)
    if partial := re.fullmatch(r'in (' + _MONTH + r'),? (\d{4})', entry):
        if not earliest:
            raise ValueError('No day specified')
        return True, _date(partial[2], _NAMES[partial[1]], 1).toordinal() * 86400
    token = _DATE.match(entry)
    if not token:
        raise ValueError('Unsupported timestamp')
    current = _read_date(token[0], _order([token[0]]) or order)
    rest = entry[token.end():].strip().removeprefix('at ')
    clock = _CLOCK.fullmatch(rest)
    if not clock and (rest or not earliest):
        raise ValueError('Missing time or unsupported date suffix')
    return True, current.toordinal() * 86400 + (_clock(clock) if clock else 0)


_EXAMS = re.compile(r'^(?:If )?([\w ,]{1,350}) have their exams at (?:the following date/times)?'
                    r'\s*\([^)]{1,60}\):\s*(.{1,1800}?) respectively[,.]')
_ACTIVITY = re.compile(r'\bwas ([\w -]{1,50}?) ((?:at|on|in) .{1,65}?)\. (?:He|She) also did some '
                       r'([\w -]{1,60}?) and ([\w -]{1,60}?) ((?:at|on|in) .{1,65}?) and (.{1,65}?) '
                       r'respectively\. (?:He|She) was also ([\w -]{1,60}?) ((?:at|on|in) .{1,65}?) and '
                       r'([\w -]{1,60}?) ((?:at|on|in) .{1,65}?)\.')
_CUTOFF = re.compile(r'\bstrictly (after|before) the cut[ -]?off (?:date/time|time|date) of ([^.?!]{1,65})[.?!]')


def _rank(text):
    if group := _EXAMS.match(text):
        names = re.split(r', (?:and )?| and ', group[1])
        entries = [item.strip().removeprefix('and ') for item in group[2].split(';')]
    elif 'activities' in text and (group := _ACTIVITY.search(text)):
        names = [group[i] for i in (1, 3, 4, 7, 9)]
        entries = [group[i] for i in (2, 5, 6, 8, 10)]
    else:
        return None
    if not 2 <= len(entries) == len(names) == len(set(names)) <= 24 or not all(names):
        return None
    tail = text[group.end():]
    cutoff = _CUTOFF.search(tail)
    if cutoff:
        entries.append(cutoff[2])
    # A list may mix unambiguous dates such as 25-02-2024 and 07-24-2024.
    # Infer the order for 03-04-2024 only when the other entries agree.
    orders = {_order([token]) for entry in entries for token in _DATE.findall(entry)} - {None}
    order = next(iter(orders)) if len(orders) == 1 else None
    times = [_stamp(entry, order, 'earliest' in tail) for entry in entries]
    if len({dated for dated, _ in times}) != 1:
        return None
    stamps = [seconds for _, seconds in times]
    if cutoff:
        limit = stamps.pop()
        keep = operator.gt if cutoff[1] == 'after' else operator.lt
        selected = sorted(name for stamp, name in zip(stamps, names) if keep(stamp, limit))
    elif head := re.search(r'whose exam is (first|last)', tail):
        key = (min if head[1] == 'first' else max)(stamps)
        selected = sorted(name for stamp, name in zip(stamps, names) if stamp == key)
    elif (len(set(stamps)) == len(stamps) and ('ascending' in tail) != ('descending' in tail)
          and not re.search(r'\b(?:after|before|cut[ -]?off)\b', tail)):
        selected = [name for _, name in sorted(zip(stamps, names), reverse='descending' in tail)]
    else:
        return None
    return '[' + ', '.join(selected) + ']'


def _solve(text):
    problem = text.split('Your answer')[0].split('If the question asks')[0].split('Eg:')[0].strip()
    if 'exams at' in problem or 'activities' in problem:
        return _rank(problem)
    if _OFFSET.search(problem) and ('Location' in problem or 'location' in problem):
        return _zone(problem)
    if _DATE.search(problem):
        if 'mm/dd/yyyy' in text.partition('Your answer')[2] and 'if the question asks' not in text.lower():
            problem += ' mm/dd/yyyy'
        try:
            return _calendar(problem)
        except InvalidDate:
            if 'unanswerable' in text.lower():
                return 'unanswerable'
            raise
    if _WEEKDAY.search(problem):
        return _weekday(problem)
    return _elapsed(problem)


_BIND = re.compile(r'Let the answer to Question\s*(\d{1,2}) be ([A-Z](?:(?:, |/|-)[A-Z]){0,5})\.')
_ASSIGN = re.compile(r"([A-Z]') = ([A-Z]) ([+-]) (\d{1,6})")
_CHANGE = re.compile(r"([A-Z]') be the day of the week (\d{1,5}) days? (after|before) ([A-Z])")
_PART = re.compile(r'Question\s*(\d{1,2}): (.{1,2500})')


def _define(line, variables):
    for rule in re.split(r', (?:and )?| and ', line.removeprefix('Let ').removesuffix('.')):
        rule = rule.removeprefix('let ')
        if m := _ASSIGN.fullmatch(rule):
            value = variables.get(m[2])
            if type(value) is not int:
                raise ValueError('Not an integer variable')
            result = value + int(m[3]+m[4])
        elif m := _CHANGE.fullmatch(rule):
            index = _DAYS.index(variables.get(m[4]))
            result = _DAYS[(index+int(m[2])*(1 if m[3]=='after' else -1))%7]
        else:
            raise ValueError('Invalid assignment')
        if m[1] in variables:
            raise ValueError('Duplicate assignment')
        variables[m[1]] = result


def _expand(m, variables):
    if m[0] not in variables:
        raise ValueError('Unbound variable')
    value = variables[m[0]]
    if isinstance(value, int) and value < 0:
        raise ValueError('A negative quantity cannot be used as an unsigned time component')
    return str(value)


def chain(text):
    if 'Let the answer to Question' not in text or not re.search(r"\b[A-Z]' = [A-Z]", text):
        return None
    variables, answers, bindings = {}, [], {}
    complete = False
    for line in text.splitlines():
        if not line or line.startswith('Use these values to ') or not line.startswith(('Let ', 'Question')):
            continue
        if complete or len(answers)>=12:
            return None
        if m := _BIND.fullmatch(line):
            n = int(m[1])
            if n in bindings or n!=len(answers)+1:
                return None
            bindings[n] = re.split(r', |/|-', m[2])
        elif line.startswith('Let '):
            _define(line, variables)
        elif part := _PART.fullmatch(line):
            n = int(part[1])
            if n != len(answers)+1:
                return None
            question = re.sub(r"\b[A-Z]'(?![A-Za-z])", lambda m: _expand(m, variables), part[2])
            result = _solve(question)
            if result is None:
                break
            answers.append(result)
            names = bindings.get(n)
            if not names:
                complete = True
                continue
            if isinstance(result, tuple):
                values = result
            elif isinstance(result, str) and re.fullmatch(r'[0-9]+(?:[/-][0-9]+){2}',result):
                values = tuple(int(x) for x in re.split('[-/]',result))
            elif type(result) is int or result in _DAYS:
                values = (result,)
            else:
                return None
            for key, value in zip(names, values, strict=True):
                if key in variables:
                    return None
                variables[key] = value
        else:
            return None
    if not answers:
        return None
    last = answers[-1]
    output = ', '.join(map(str,last)) if isinstance(last, tuple) else str(last)
    facts = {'subanswers': answers, 'bindings': variables, 'complete': complete}
    return Calculation('calendar and duration substitutions', facts, output if complete else None)
