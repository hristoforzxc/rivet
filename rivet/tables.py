"""Reconstruct labelled matrices with an explicit storage error, then verify aggregates."""

from collections import namedtuple
import operator
import re
from statistics import mean, median, stdev, pstdev

from .calculation import Calculation


Table = namedtuple('Table', 'columns data repair')
_SHAPE = re.compile(r'\b(\d{1,4}) rows? \(including (?:the )?header\) and (\d{1,3}) columns?\b', re.I)
_COORD = re.compile(r'\(\s*(\d{1,4})\s*,\s*(\d{1,4})\s*\)')
_DIFFERENCE = re.compile(r'absolute difference between (?:the )?(mean|median|sum|stdev|pstdev) of '
                         r'column (\w+) and column (\w+), (?:only looking at (?:the )?(?:days|rows) |)'
                         r'where (.{1,480}?)\. Round (?:the result )?to (\d) decimal places?', re.I)
_OPERATIONS = {'greater than': operator.gt, 'less than': operator.lt, 'equal to': operator.eq,
               'at least': operator.ge, 'at most': operator.le}
_WEEKDAYS = 'monday tuesday wednesday thursday friday saturday sunday'.split()


def _flat(text, height, width):
    column_major = 'column-major' in text
    blocks = re.findall(r'\[([^\[\]]+)\]', text)
    if not blocks:
        raise ValueError
    cells = [v.strip() for v in blocks[0].split(',')]
    major, minor = (width, height) if column_major else (height, width)
    if '0-indexed' in text and 'null' in text and len(blocks) == 2:
        values = _COORD.findall(blocks[1])
        if re.sub(r'[\s,]', '', _COORD.sub('', blocks[1])):
            raise ValueError
        missing = {(int(r), int(c)) for r, c in values}
        if (len(missing) != len(values) or len(cells)+len(missing) != height*width or
                any(not 0 < r < height or not 0 <= c < width for r,c in missing)):
            raise ValueError('Invalid missing cell coordinates')
        stream = iter(cells)
        matrix = [['null' if ((j,i) if column_major else (i,j)) in missing else next(stream)
                   for j in range(minor)] for i in range(major)]
        kind = 'restore omitted cells'
    elif ('0-indexed' in text and 'i random values were appended' in text and
          ('i-th column' if column_major else 'i-th row') in text):
        if len(cells) != height*width + major*(major-1)//2:
            raise ValueError
        matrix, offset = [], 0
        for i in range(major):
            matrix.append(cells[offset:offset+minor])
            offset += minor+i
        kind = 'remove indexed padding'
    elif len(cells) == height*width and 'buggy' not in text:
        matrix = [cells[i:i+minor] for i in range(0, len(cells), minor)]
        kind = 'reshape'
    else:
        raise ValueError
    if column_major:
        matrix = [list(row) for row in zip(*matrix, strict=True)]
    return Table(matrix[0], matrix[1:], kind)


def _markdown(text, height, width):
    lines = [s.removesuffix('.').strip('|').split('|') for s in text.splitlines() if s.startswith('|')]
    if len(lines) < 3 or any(len(line) != width for line in lines):
        raise ValueError('Unexpected table width')
    header, divider, *data = [[s.strip() for s in row] for row in lines]
    if not all(re.fullmatch(r':?-{3,}:?', s) for s in divider):
        raise ValueError
    if 'merged every two rows' in text and ' && ' in text:
        restored = []
        for row in data:
            if not all(s.count(' && ')==1 for s in row):
                raise ValueError
            restored.extend([list(r) for r in zip(*(s.split(' && ') for s in row), strict=True)])
        if len(restored) == height and all(v == 'null' for v in restored[-1]):
            restored.pop()
        kind, data = 'split paired rows', restored
    elif 'were rotated down i times' in text:
        data = [[data[(i+j+1) % len(data)][j] for j in range(width)] for i in range(len(data))]
        kind = 'undo column rotations'
    elif 'were rotated to the right i times' in text:
        data = [[row[(i+j+1) % width] for j in range(width)] for i, row in enumerate(data)]
        kind = 'undo row rotations'
    elif '"ERROR"' in text:
        orders = re.findall(r'\b(row|column)-order\b', text)
        if len(orders) != 1 or re.search(r'\b(?:not|except) (?:in )?(?:row|column)-order\b', text, re.I):
            raise ValueError('Expected a single replacement order')
        blocks = re.findall(r'\[([^\[\]]+)\]', text)
        if len(blocks) != 1:
            raise ValueError
        cells = [v.strip() for v in blocks[0].split(',')]
        if len(cells) != sum(row.count('ERROR') for row in data):
            raise ValueError('Wrong number of replacements')
        if not all(v and v != 'ERROR' for v in cells):
            raise ValueError('Missing replacement')
        positions = [(row, col) for row, values in enumerate(data) for col, v in enumerate(values) if v == 'ERROR']
        column_first = orders[0] == 'column'
        if column_first:
            positions.sort(key=lambda p: (p[1], p[0]))
        for (row, col), value in zip(positions, cells, strict=True):
            data[row][col] = value
        kind = 'replace cells in column order' if column_first else 'replace cells in row order'
    elif 'buggy' not in text:
        kind = 'parse markdown'
    else:
        raise ValueError('Unspecified corruption')
    return Table(header, data, kind)


def restore(text):
    specs = _SHAPE.findall(text)
    if len(specs) != 1:
        raise ValueError('No unique dimensions')
    h, w = map(int, specs[0])
    if not 2 <= h <= 1500 or not 2 <= w <= 100 or h*w > 10_000:
        raise ValueError('Matrix too large')
    if ('column-major' in text) != ('row-major' in text):
        table = _flat(text, h, w)
    else:
        table = _markdown(text, h, w)
    if (len(table.data) != h-1 or len(set(table.columns)) != w or
            not all(re.fullmatch(r'\w{1,64}', field) for field in table.columns)):
        raise ValueError('Invalid headers or row count')
    return table


def _column(columns, label):
    label = label.removeprefix('the ').replace(' ', '_')
    names = {label, label.replace('number_of_', 'num_'), label.removeprefix('number_of_'), label + '_ml'}
    hits = [i for i,x in enumerate(columns) if x in names]
    if len(hits) != 1:
        raise ValueError('Missing or ambiguous column')
    return hits[0]


def _numeric(value):
    if not re.fullmatch(r'[+-]?\d{1,16}(?:\.\d{1,12})?', value):
        raise ValueError('Expected a number')
    return float(value) if '.' in value else int(value)


def _weekday(value):
    matches = [i for i, day in enumerate(_WEEKDAYS) if value.lower() in (day, day[:3])]
    if not matches:
        raise ValueError('Unknown day')
    return matches[0]


def _minutes(value):
    if not re.fullmatch(r'(?:[01]?\d|2[0-3]):[0-5]\d', value):
        raise ValueError('Expected time')
    h, m = map(int, value.split(':'))
    return 60*h+m


def _filter(table, clause, facts):
    if match := re.fullmatch(r'(?:the )?weekday is (\w+)', clause):
        key = _column(table.columns, 'weekday')
        want = _weekday(match[1])
        known = [(i, _weekday(row[key])) for i, row in enumerate(table.data) if row[key] != 'null']
        sequences = [(direction, offset) for direction in (1, -1) for offset in range(7)
                     if len(known)>=4 and all((i*direction + offset) % 7 == day for i, day in known)]
        if len(sequences)==1 and len(known)<len(table.data):
            step, first = sequences[0]
            facts['inferred_weekdays'] = len(table.data)-len(known)
            return {i for i in range(len(table.data)) if (i*step + first) % 7 == want}
        return {i for i, day in known if day==want}
    if match := re.fullmatch(r'(.{1,90}?) (?:was|is) between (\d+:\d+) and (\d+:\d+) \(inclusive\)', clause):
        key = _column(table.columns, match[1])
        low, high = _minutes(match[2]), _minutes(match[3])
        return {i for i, row in enumerate(table.data) if row[key] != 'null' and low <= _minutes(row[key]) <= high}
    term = re.fullmatch(r'(.{1,90}?) (?:was|is) (greater than|less than|equal to|at least|at most) '
                        r'([\d.+-]+)(?: ml)?', clause)
    if not term:
        raise ValueError('Unsupported filter')
    key = _column(table.columns, term[1])
    test = _OPERATIONS[term[2]]
    threshold = _numeric(term[3])
    return {i for i, row in enumerate(table.data) if row[key] != 'null' and test(_numeric(row[key]), threshold)}


def aggregate(text):
    queries = _DIFFERENCE.findall(text)
    if len(queries) != 1 or not _SHAPE.search(text):
        return None
    table = restore(text)
    op, left, right, clause, digits = queries[0]
    facts = {'repair': table.repair, 'rows_excluding_header': len(table.data), 'columns': len(table.columns)}
    selected = set(range(len(table.data)))
    for term in clause.lower().split(' and the '):
        selected &= _filter(table, term, facts)
    facts['selected'] = len(selected)
    if len(selected) <= 30:
        facts['row_numbers_from_1'] = [i+1 for i in sorted(selected)]
    fn = {'mean': mean, 'median': median, 'sum': sum, 'stdev': stdev, 'pstdev': pstdev}[op.lower()]
    parts = []
    for field in (left, right):
        index = table.columns.index(field)
        values = [_numeric(table.data[i][index]) for i in sorted(selected) if table.data[i][index] != 'null']
        if not values:
            if 'no values' not in text or '"0"' not in text:
                return None
            return Calculation('absolute difference of ' + op, {**facts, 'empty_column': field}, '0')
        if len(values)==1 and fn is stdev:
            if 'only one value' not in text:
                return None
            value = 0
        else:
            value = fn(values)
        parts.append({'field': field, 'n': len(values), 'sum': sum(values), 'value': value})
    facts['aggregates'] = parts
    return Calculation('absolute difference of ' + op, facts,
                       str(round(abs(parts[0]['value']-parts[1]['value']), int(digits))))
