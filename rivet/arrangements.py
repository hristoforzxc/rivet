"""Solve ordered attribute tables, with a complete parse and a uniqueness proof."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
import operator
import re

from .calculation import Calculation, checkpoint
from .domains import Domains


METHOD = 'unique ordered attribute table'
_UNIT = r'(?:house|seat|desk|box|slot|position|station|room|locker|shelf|stop|chair|table)'
_INTRO = re.compile(r'(?:there are )?([2-9]) (' + _UNIT + r')(?:s|es)(?: in a row)?'
                    r'(?:,? numbered (?:from )?1 to \1)?(?:,? from left to right)'
                    r'(?:, as seen from across the street)?\.'
                    r'(?: each \2 is occupied by a different person\.)? '
                    r'(?:each \2 has a unique attribute for each (?:of the following characteristics|category)|'
                    r'(?:all )?(?:values|attributes) in each (?:column|category) are (?:distinct|different|unique)|'
                    r'each column is a permutation)[:.]', re.I)
_GROUP = re.compile(r'(?:[-*] )?([\w\x27 -]{1,96}): (.+)')
_VALUE = re.compile(r'[\w][\w.\x27 +&/-]{0,50}')
_NUMBER = re.compile(r'(?:clue )?([1-9][0-9]{0,2})[.):] (.{1,380}?)\.?', re.I)
_ROWS = re.compile(r'(?:return|write|give|output) (?:only )?(?:a |the )?json array of rows in (' + _UNIT + r') order'
                   r'(?:, (?:with no|without a) header)?\. (?:in each row give|each row starts with) '
                   r'the (' + _UNIT + r') number as a string(?:,)? (?:followed by|then) the values in '
                   r'(?:the listed category order|column order|the order listed)\.(?: use the exact listed spelling\.)?', re.I)
_BARE = re.compile(r'(?:return|write|output) (?:only )?(?:a )?json array of rows from left to right '
                   r'in column order, without a header or position numbers\.', re.I)
_QUERY = re.compile(r'(?:which (' + _UNIT + r') is (.{1,192}) (?:at|in)|what is the position of (.{1,192}))'
                    r'\? (?:output|return|write) only an integer\.', re.I)
_ORDINALS = 'first second third fourth fifth sixth seventh eighth ninth'.split()
_CARDINALS = 'zero one two three four five six seven eight nine'.split()
_BETWEEN = re.compile(r'there (?:is|are) (?:exactly )?(\w+) (' + _UNIT + r')(?:s|es)? between (.+)')
_DISTANCE = re.compile(r' is (?:exactly )?([0-9]|' + '|'.join(_CARDINALS) + r') (' + _UNIT +
                       r')(?:s|es)? (?:to the )?(left|right) of ')
_RELATION = re.compile(r' is (?:((?:(?:directly|immediately) (?:to the )?|somewhere to the |to the )?'
                       r'(?:left|right) of|(?:immediately )?(?:before|after)|(?:not )?(?:next to|adjacent to)|'
                       r'(?:not )?(?:in|at)|not) )?')
_RELATIONS = {'': operator.eq, 'not': operator.ne, 'in': operator.eq, 'at': operator.eq,
              'not in': operator.ne, 'not at': operator.ne, 'left': operator.lt, 'right': operator.gt,
              'before': lambda a, b: a + 1 == b, 'after': lambda a, b: a == b + 1,
              'next': lambda a, b: abs(a - b) == 1, 'apart': lambda a, b: abs(a - b) != 1}


def _normal(text):
    text = text.casefold().replace('’', "'")
    text = re.sub(r'(?<=[a-z])-(?=[0-9])', '', text)
    return ' '.join(text.replace('-', ' ').split())


def _attributes(lines, size):
    categories, seen = [], set()
    for line in lines:
        match = _GROUP.fullmatch(line)
        if not match or _normal(match[1]) in seen or len(categories) >= 12:
            raise ValueError('Bad or repeated category')
        seen.add(_normal(match[1]))
        values = []
        for raw in match[2].removesuffix('.').split(','):
            raw = raw.strip()
            if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ('"', chr(96)):
                raw = raw[1:-1]
            if not _VALUE.fullmatch(raw) or raw != raw.strip():
                raise ValueError('Bad attribute')
            values.append(raw)
        if len(values) != size or len({_normal(v) for v in values}) != size:
            raise ValueError('Each category needs one distinct value per place')
        categories.append((match[1], values))
    if not categories:
        raise ValueError('Missing column definitions')
    return categories


def _vocabulary(columns, unit):
    from .descriptions import descriptions

    names = defaultdict(set)
    size = len(columns[0][1])
    for pos in range(size):
        for label in (unit, 'position'):
            names[f'the {_ORDINALS[pos]} {label}'].add(pos)
            names[f'{label} {pos + 1}'].add(pos)
            names[f'the person in the {_ORDINALS[pos]} {label}'].add(pos)
    for col, (heading, values) in enumerate(columns):
        checkpoint()
        for index, value in enumerate(values):
            names[f'{_normal(heading)} = {_normal(value)}'].add((col, index))
            for phrase in descriptions(_normal(heading), _normal(value)):
                names[phrase].add((col, index))
    return names


@dataclass(frozen=True)
class Clue:
    left: tuple[int, int] | int
    op: str | int | tuple[str, int]
    right: tuple[int, int] | int

    def matches(self, a, b):
        if isinstance(self.op, int):
            return abs(a - b) == self.op
        if isinstance(self.op, tuple):
            direction, distance = self.op
            return (b - a if direction == 'left' else a - b) == distance
        return _RELATIONS[self.op](a, b)


def _operator(phrase):
    if phrase in ('before', 'after'):
        return 'left' if phrase == 'before' else 'right'
    if phrase in ('immediately before', 'immediately after'):
        return phrase.split()[1]
    if phrase.endswith(('left of', 'right of')):
        left = phrase.endswith('left of')
        if phrase.startswith(('immediately ', 'directly ')):
            return 'before' if left else 'after'
        return 'left' if left else 'right'
    if phrase.endswith(('next to', 'adjacent to')):
        return 'apart' if phrase.startswith('not ') else 'next'
    return phrase


def _parse_clue(line, names, unit):
    """Try all grammatical splits, including copulas embedded in relative clauses."""
    interpretations = set()

    def add(left, op, right):
        for a in names.get(left, ()):
            for b in names.get(right, ()):
                interpretations.add(Clue(a, op, b))

    if gap := _BETWEEN.fullmatch(line):
        if gap[2] not in (unit, 'position'):
            raise ValueError('Unrelated distance unit')
        count = _CARDINALS.index(gap[1]) if gap[1] in _CARDINALS else int(gap[1])
        if not 0 <= count <= 7:
            raise ValueError('Invalid gap')
        both, op = gap[3], count + 1
    elif line.endswith(' are next to each other'):
        both, op = line.removesuffix(' are next to each other'), 'next'
    else:
        both = None
        for match in _DISTANCE.finditer(line):
            distance = _CARDINALS.index(match[1]) if match[1] in _CARDINALS else int(match[1])
            if 0 < distance < 9 and match[2] in (unit, 'position'):
                add(line[:match.start()], (match[3], distance), line[match.end():])
        for match in _RELATION.finditer(line):
            start, end = match.span()
            add(line[:start], _operator(match[1] or ''), line[end:])
    if both:
        for sep in re.finditer(' and ', both):
            add(both[:sep.start()], op, both[sep.end():])
    if len(interpretations) != 1:
        raise ValueError('Unknown or ambiguous clue')
    return interpretations.pop()


def _compile(columns, clues):
    """Pool equal positions before propagation. Keep identity information for projections."""
    size = len(columns[0][1])
    db = Domains(size)
    keys = [(c, i) for c in range(len(columns)) for i in range(size)]
    aliases = {v: v for v in keys}

    def root(v):
        while aliases[v] != v:
            v = aliases[v]
        return v

    for c in clues:
        if c.op == '' and isinstance(c.left, tuple) and isinstance(c.right, tuple):
            aliases[root(c.right)] = root(c.left)
    for j in range(len(columns)):
        db.permutation([root((j, i)) for i in range(size)])
    for c in clues:
        checkpoint()
        a, b = c.left, c.right
        if isinstance(a, int) and isinstance(b, int):
            if not c.matches(a, b):
                raise ValueError('Contradictory fixed positions')
        elif isinstance(a, int):
            db.restrict(root(b), [v for v in range(size) if c.matches(a, v)])
        elif isinstance(b, int):
            db.restrict(root(a), [v for v in range(size) if c.matches(v, b)])
        elif c.op != '':
            db.relation((root(a), root(b)), c.matches)
    return db, {v: root(v) for v in keys}


def solve(columns, clues):
    """Check the original clues and every permutation after solving the compressed table."""
    db, aliases = _compile(columns, clues)
    size = db.size
    solution = db.unique()
    if solution is None:
        return None

    def pos(v):
        return v if isinstance(v, int) else solution[aliases[v]]

    if not all(c.matches(pos(c.left), pos(c.right)) for c in clues):
        raise ValueError('Constraint replay mismatch')
    rows = [[str(i + 1)] for i in range(size)]
    for j, (_, values) in enumerate(columns):
        if sorted(pos((j, i)) for i in range(size)) != list(range(size)):
            raise ValueError('Permutation replay mismatch')
        for i, value in enumerate(values):
            rows[pos((j, i))].append(value)
    return rows


def arrange(text):
    if 'left to right' not in text.casefold():
        return None
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) < 5 or len(lines) > 215:
        return None
    intro = _INTRO.fullmatch(lines[0])
    output = _ROWS.fullmatch(lines[-1])
    projection = _QUERY.fullmatch(lines[-1])
    if not intro or not (output or projection or _BARE.fullmatch(lines[-1])):
        return None
    size, unit = int(intro[1]), intro[2].casefold()
    if output and any(w.casefold() not in (unit, 'position') for w in output.groups()):
        return None
    headings = [i for i, line in enumerate(lines) if re.fullmatch(r'(?:#{1,3} )?(?:clues|rules|constraints):?', line, re.I)]
    if len(headings) != 1 or headings[0] >= len(lines) - 2:
        return None
    index = headings[0]
    columns = _attributes(lines[1:index], size)
    names = _vocabulary(columns, unit)
    clues = []
    for i, line in enumerate(lines[index + 1:-1], 1):
        checkpoint()
        match = _NUMBER.fullmatch(line)
        if not match or int(match[1]) != i:
            return None
        clues.append(_parse_clue(_normal(match[2]), names, unit))
    evidence = dict(positions=size, categories=len(columns), clues=len(clues))
    if projection:
        if projection[1] and projection[1].casefold() not in (unit, 'position'):
            return None
        targets = names.get(_normal(projection[2] or projection[3]), set())
        if len(targets) != 1 or not isinstance(target := next(iter(targets)), tuple):
            return None
        db, aliases = _compile(columns, clues)
        feasible = [v + 1 for v in db.possibilities([aliases[target]])[0]]
        return Calculation('ordered attribute position', dict(evidence, feasible_positions=feasible),
                           str(feasible[0]) if len(feasible) == 1 else None)
    grid = solve(columns, clues)
    evidence['unique'] = grid is not None
    if grid is not None and not output:
        grid = [row[1:] for row in grid]
    return Calculation(METHOD, evidence, None if grid is None else json.dumps(grid, ensure_ascii=False, separators=(',', ':')))
