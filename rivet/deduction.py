"""Translate explicit truth claims and relative-position clues into finite domains."""

from collections import defaultdict
import operator
import re

from .calculation import Calculation
from .domains import Domains


_NAME = r'[A-Z][a-zA-Z\x27-]{0,39}'
_DIRECT = re.compile(r'(' + _NAME + r') (tells? the truth|lies?)')
_SPEAKER = re.compile(r'(' + _NAME + r') (?:says|claims)(?: that)? (.{1,240})')
_OBSERVATION = re.compile(_NAME + r' (?:(?:saw|noticed|heard|found) (?:an?|the) [a-z-]+(?: [a-z-]+){0,2}|'
                          r'(?:thinks|believes|suspects)(?: that)? (?:their (?:friend|neighbor|neighbour)|' +
                          _NAME + r') (?:is (?:telling the truth|lying)|lies|tells the truth))')
_QUERY = re.compile(r'\bDo(?:es)? (.{1,150}?) tell the truth\?')
_COUNT = re.compile(r'(?:(?:either )?(?:(only|exactly|all) (one|two|three) of ))?'
                    r'(' + _NAME + r'), (' + _NAME + r'),? and (' + _NAME + r')'
                    r' (all )?(lies?|tells? the truth)(.*)')
_NUMBERS = {'none': 0, 'one': 1, 'two': 2, 'three': 3}
_ALTERNATIVE = re.compile(r',? or (?:(?:all|only|exactly) )?(one|two|three|none) of them(?: (lies?|tells? the truth))?')


def _truth_claim(db, line, aliases):
    if fact := _DIRECT.fullmatch(line):
        root, invert = aliases[fact[1]]
        db.restrict(root, [int(fact[2].startswith('tell')) ^ invert])
        return True
    statement = _SPEAKER.fullmatch(line)
    if not statement:
        return False
    owner, claim = statement.groups()
    if _DIRECT.fullmatch(claim):
        return True
    group = _COUNT.fullmatch(claim)
    if not group:
        return False
    how, numeral, a, b, c, all_three, kind, tail = group.groups()
    if len({a,b,c}) != 3 or not (numeral or all_three) or how == 'all' and numeral != 'three':
        return False
    count = _NUMBERS.get(numeral, 3)
    allowed = {count if kind.startswith('tell') else 3-count}
    if tail:
        extra = _ALTERNATIVE.fullmatch(tail)
        if not extra:
            return False
        count = _NUMBERS[extra[1]]
        allowed.add(count if (extra[2] or kind).startswith('tell') else 3-count)
    keys, signs = zip(*(aliases[key] for key in (owner, a, b, c)))

    def check(*assignment):
        speaker, *others = (bit ^ sign for bit, sign in zip(assignment, signs))
        return speaker == (sum(others) in allowed)

    db.relation(keys, check)
    return True


def _equivalences(statements):
    """Collapse chains of agreements and denials before evaluating cardinality claims."""
    graph = defaultdict(list)
    for line in statements:
        for name in re.findall(r'\b' + _NAME + r'\b', line):
            graph.setdefault(name, [])
        speaker = _SPEAKER.fullmatch(line)
        if speaker and (claim := _DIRECT.fullmatch(speaker[2])):
            a, b = speaker[1], claim[1]
            invert = int(claim[2].startswith('lie'))
            graph[a].append((b, invert))
            graph[b].append((a, invert))
    aliases = {}
    for root in graph:
        if root in aliases:
            continue
        todo = [(root, 0)]
        while todo:
            name, bit = todo.pop()
            if name not in aliases:
                aliases[name] = root, bit
                todo.extend((other, bit ^ flip) for other, flip in graph[name])
            elif aliases[name] != (root, bit):
                raise ValueError('Inconsistent truth claims')
    return aliases


def truth(text):
    """An answer is unknown only if both truth values have consistent witnesses."""
    if 'tell the truth?' not in text or not re.search(r'(?i)always (?:lies|tells the truth)', text):
        return None
    before, sep, rest = text.partition('. ')
    if not sep or len(before) > 240 or 'always' not in before:
        return None
    locations = re.findall(r'\b(' + _NAME + r') is at the ([a-z -]{1,60})\.', rest)
    if locations:
        if (len(locations) > 320 or len({p for _, p in locations}) != len(locations)
                or len({n for n, _ in locations}) != len(locations)):
            return None
        rest = re.sub(r'\b' + _NAME + r' is at the [a-z -]{1,60}\.\s*', '', rest)
        names = {place: name for name, place in locations}
        places = '|'.join(map(re.escape, sorted(names, key=len, reverse=True)))
        rest = re.sub(r'\b[Tt]he person at the (' + places + r')\b', lambda m: names[m[1]], rest)
    queries = list(_QUERY.finditer(rest))
    if not queries:
        return None
    statements = [s.strip() for s in rest[:queries[0].start()].strip().removesuffix('.').split('.')]
    # A belief reported by the narrator is not a statement uttered by its subject.
    # Never discard an unknown quote or infer the truthfulness of the observer.
    count = len(statements)
    statements = [s for s in statements if not _OBSERVATION.fullmatch(s)]
    query = [name for q in queries for name in re.split(r',\s*(?:and )?| and ', q[1])]
    if not 1 <= len(query) <= 12 or not all(re.fullmatch(_NAME, name) for name in query):
        return None
    db = Domains(2)
    aliases = _equivalences(statements)
    if any(name not in aliases for name in query):
        return None
    for root, _ in aliases.values():
        db.var(root)
    if not all(_truth_claim(db, line, aliases) for line in statements):
        return None
    roots, signs = zip(*(aliases[name] for name in query))
    possibilities = [sorted(v ^ bit for v in possible)
                     for possible, bit in zip(db.possibilities(roots), signs)]
    labels = ['unknown' if len(group) > 1 else ('yes' if group[0] else 'no') for group in possibilities]
    return Calculation('consistent truth assignments', {'claims': len(statements), 'observations': count - len(statements),
                       'people': len(aliases),
                       'query': query, 'feasible_values': possibilities}, ', '.join(labels))


_CLUE = re.compile(r'(?i)^clue\s*\d{1,4}:\s*(.{1,480})\.\s*$')
_POSITION = re.compile(r'(?:the person )?at (?:the )?(\d{1,2})(?:st|nd|rd|th) position')
_ASK = re.compile(r'(?i)\bwhat position is (.{1,150}) at\?')
_RELATIONS = {'immediately to the left of ': lambda a, b: a+1 == b,
              'immediately to the right of ': lambda a, b: b+1 == a,
              'somewhere to the left of ': operator.lt, 'somewhere to the right of ': operator.gt,
              'next to ': lambda a, b: abs(a-b) == 1, 'not ': operator.ne, '': operator.eq}


def _aliases(item):
    yield item
    yield 'the ' + item
    yield 'the ' + item + ' player'
    yield 'the person who reads ' + item + ' books'
    yield 'the person who lives in the ' + item + ' house'
    for verb in ('likes', 'eats', 'drinks', 'supports the', 'owns a', 'owns an', 'drives the', 'smokes', 'plays'):
        yield 'the person who ' + verb + ' ' + item


def _resolve(db, names, label):
    targets = sorted(names.get(label, set()))
    if len(targets) == 1:
        return targets[0]
    if len(targets) == 2:
        # An unqualified label may refer to either of two categories. Keep
        # both readings at each occurrence, even for the queried item.
        proxy = ('ambiguous', len(db.variables))
        db.relation((proxy, *targets), lambda item, a, b: item in (a, b))
        return proxy
    raise ValueError('Unresolved item: ' + label)


def _clue(db, names, condition):
    def lookup(label):
        return _resolve(db, names, label)

    left, sep, right = condition.partition(' is ')
    if not sep:
        return False
    key = lookup(left)
    if right == 'at one of the ends':
        db.restrict(key, (0, db.size-1))
        return True
    if right.startswith('somewhere in between ') and right.endswith(' in that order'):
        body = right.removeprefix('somewhere in between ').removesuffix(' in that order')
        ways = [(body[:m.start()], body[m.end():]) for m in re.finditer(' and ', body)
                if body[:m.start()] in names and body[m.end():] in names]
        if len(ways) != 1:
            return False
        a, b = ways[0]
        db.relation((lookup(a), key), operator.lt)
        db.relation((key, lookup(b)), operator.lt)
        return True
    for prefix, predicate in _RELATIONS.items():
        if right.startswith(prefix):
            target = right.removeprefix(prefix)
            if pos := _POSITION.fullmatch(target):
                index = int(pos[1])-1
                if not 0 <= index < db.size:
                    return False
                db.restrict(key, (j for j in range(db.size) if predicate(j, index)))
            else:
                db.relation((key, lookup(target)), predicate)
            return True
    return False


def positions(text):
    """Require a complete interpretation of every labelled clue and every category."""
    questions = _ASK.findall(text)
    if len(questions) != 1 or 'clue' not in text.lower():
        return None
    categories, clues = [], []
    for line in text.lower().splitlines():
        if line.startswith('everyone '):
            head, sep, items = line.partition(': ')
            if not sep or 'different' not in head:
                return None
            fields = items.removesuffix('.').split(', ')
            if any(not 1 <= len(item) <= 72 for item in fields):
                return None
            categories.append(fields)
        elif line.startswith('clue'):
            row = _CLUE.fullmatch(line)
            if not row:
                return None
            clues.append(row[1])
    if not categories or not clues or len(categories) > 32:
        return None
    db = Domains(len(categories[0]))
    names = defaultdict(set)
    for pos in range(1, db.size+1):
        ordinal = str(pos) + {1: 'st', 2: 'nd', 3: 'rd'}.get(pos, 'th')
        key = ('fixed', pos)
        db.restrict(key, [pos-1])
        names['the person at the ' + ordinal + ' position'].add(key)
    for i, row in enumerate(categories):
        db.permutation([(i, item) for item in row])
        for item in row:
            for alias in _aliases(item):
                names[alias].add((i, item))
    if not all(_clue(db, names, line) for line in clues):
        return None
    target = _resolve(db, names, questions[0].lower())
    feasible = [v+1 for v in db.possibilities([target])[0]]
    return Calculation('position constraints and all-different groups', {'item': questions[0], 'clues': len(clues),
                       'categories': len(categories), 'feasible_positions': feasible},
                       str(feasible[0]) if len(feasible)==1 else None)
