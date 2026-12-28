"""Replay typed item changes. Resolve unknown attributes from complete marginal counts."""

from collections import Counter, namedtuple
import re

from .calculation import Calculation


Item = namedtuple('Item', 'size origin name material smell color')
_ATTRIBUTE = r'[\w-]+(?: [\w-]+){0,5}'
_ITEM = re.compile(fr'an? ([\w-]+) ([\w-]+) ({_ATTRIBUTE}) made of ({_ATTRIBUTE}) with a smell of ({_ATTRIBUTE})')
_GROUP = re.compile(r'the (first|next) (\d{1,3}) (?:were|was) ([\w-]+)')
_TOTALS = {'smell': fr'item\(s\) with ({_ATTRIBUTE}) smell',
           'material': fr'item\(s\) made of ({_ATTRIBUTE})',
           'color': r'([\w-]+) item\(s\)', 'size': r'([\w-]+) item\(s\)'}


def _initial(text):
    count = re.search(r'\bcollection of (\d{1,3}) (?:weird )?items\b', text)
    header, sep, listing = text.partition('Initially, I had ')
    if not count or not sep or count[0] not in header or not 1 <= int(count[1]) <= 256:
        raise ValueError('Missing inventory size')
    size = int(count[1])
    items, sep, colors = listing.partition('. The color of the items was respectively as follows: ')
    if not sep:
        raise ValueError('Missing color order')
    palette = []
    for group in colors.split(', '):
        m = _GROUP.fullmatch(group)
        if not m or (m[1]=='first') != (not palette) or not 0 < int(m[2]) <= size-len(palette):
            raise ValueError('Invalid color runs')
        palette.extend([m[3]] * int(m[2]))
    rows = items.split(', ')
    if not len(rows) == size == len(palette):
        raise ValueError('Inventory length mismatch')
    result = []
    for row, color in zip(rows, palette):
        m = _ITEM.fullmatch(row)
        if not m:
            raise ValueError('Unrecognized item')
        result.append(Item(*m.groups(), color))
    return result


def _resolve(items, field, raw, *, remove=False, exclude=()):
    """The difference between two histograms must have exactly one nonzero bin."""
    expected = Counter()
    for entry in raw.split(', '):
        m = re.fullmatch(r'(\d{1,5}) ' + _TOTALS[field], entry)
        if not m or m[2] in expected:
            raise ValueError('Invalid inventory totals')
        expected[m[2]] = int(m[1])
    current = Counter(getattr(item, field) for item in items)
    if remove:
        choices = set(current) - set(expected)
        if len(choices) != 1:
            raise ValueError('Ambiguous deletion')
        result = [item for item in items if getattr(item, field) not in choices]
    else:
        missing = current.pop(None, 0)
        if not missing and current == expected:
            return items
        diff = expected-current
        if current-expected or len(diff) != 1 or diff.total() != missing:
            raise ValueError('Substitution does not match totals')
        value = next(iter(diff))
        if value in exclude:
            raise ValueError('Excluded substitute')
        result = [item._replace(**{field: value}) if getattr(item, field) is None else item for item in items]
    if Counter(getattr(item, field) for item in result) != expected:
        raise ValueError('Totals fail replay')
    return result


def _smells(line):
    values = re.split(', (?:or )?| or ', line)
    if len(values) != 3 or len(set(values)) != 3 or not all(re.fullmatch(_ATTRIBUTE, s) for s in values):
        raise ValueError('Expected three smells')
    return set(values)


def _apply(original, items, event):
    line = event.replace('my new collection', 'my collection')
    parts = re.split(r'\. After this, my collection (?:only )?had: ', line)
    if len(parts) > 2 or not parts[-1]:
        raise ValueError('Expected one set of totals per edit')
    line, totals = parts[0], parts[1] if len(parts) == 2 else ''
    if totals:
        if re.fullmatch(r'my \w+ threw away all items? of a certain color from my collection', line):
            return _resolve(items, 'color', totals, remove=True)
        if m := re.fullmatch(r'my \w+ replaced any item of size ([\w-]+) in my collection with an exact copy '
                             r'but with one specific size \(different from \1\) and another exact copy but '
                             r'with color ([\w-]+)', line):
            changed = [v for i in items for v in ((i._replace(size=None), i._replace(color=m[2]))
                                                   if i.size==m[1] else (i,))]
            return _resolve(changed, 'size', totals, exclude=(m[1],))
        if m := re.fullmatch(r'for any item with a smell of (.{1,150}) in my collection, my \w+ gifted me '
                             r'another one of that item with the same properties but with (?:his|her|their) '
                             r'favorite smell \(different from the three smells above\)', line):
            smells = _smells(m[1])
            changed = items + [i._replace(smell=None) for i in items if i.smell in smells]
            return _resolve(changed, 'smell', totals, exclude=smells)
        if m := re.fullmatch(r'for any item made of ([\w-]+) in my collection, my \w+ changed their color to '
                             r'(?:his|her|their) favorite color and changed their smell to ('+_ATTRIBUTE+r')', line):
            changed = [i._replace(color=None, smell=m[2]) if i.material==m[1] else i for i in items]
            return _resolve(changed, 'color', totals)
        if m := re.fullmatch(r'for each item of size ([\w-]+) in my collection, my \w+ took it but then gave '
                             r'me another one of the same item made of (?:his|her|their) favorite material and '
                             r'with a smell of ('+_ATTRIBUTE+r') \(all other properties the same\)', line):
            changed = [i._replace(material=None, smell=m[2]) if i.size==m[1] else i for i in items]
            return _resolve(changed, 'material', totals)
        raise ValueError('Unknown constrained edit')
    if m := re.fullmatch(r'my \w+ took any item from my collection whose color started with "([\w-]+)" '
                         r'or whose name had (\d{1,3}) characters and threw it away', line):
        return [i for i in items if not i.color.startswith(m[1]) and len(i.name)!=int(m[2])]
    if m := re.fullmatch(r'my \w+ took any item with a smell of (.{1,150}) in my collection and threw it away', line):
        drop = _smells(m[1])
        return [i for i in items if i.smell not in drop]
    if m := re.fullmatch(r'my \w+ threw away any ([\w-]+) item in my collection, but gave me two of the same '
                         r'item, one ([\w-]+) and one ([\w-]+) \(all other properties the same\)', line):
        return [v for i in items for v in ((i._replace(origin=m[2]), i._replace(origin=m[3]))
                                            if i.origin==m[1] else (i,))]
    if m := re.fullmatch(r'for any item of color ([\w-]+) in my collection, my \w+ gave me another one of the '
                         r'same item, but with an? ([\w-]+) color, ([\w-]+) origin, ([\w-]+) size, ('+_ATTRIBUTE+
                         r') smell, and made of ([\w-]+)', line):
        return items + [Item(m[4],m[3],i.name,m[6],m[5],m[2]) for i in items if i.color==m[1]]
    if m := re.fullmatch(r'if I had an (even|odd) number of an item type in my collection(?: \([^()]{1,180}\))?, '
                         r'I threw all of them away', line):
        counts = Counter(i.name for i in items)
        return [i for i in items if counts[i.name] % 2 != (m[1]=='odd')]
    if m := re.fullmatch(r'my \w+ compared my collection with my initial collection and if there was an item in '
                         r'my collection with a \((\w+), (\w+)\) pair that was different from the \(\1, \2\) '
                         r'pair of all items in my initial collection, (?:she|he|they) added another copy of '
                         r'that to my collection', line):
        if not set(m.groups()) <= set(Item._fields) or m[1] == m[2]:
            raise ValueError('Unknown attribute pair')
        def pair(i):
            return getattr(i, m[1]), getattr(i, m[2])
        known = {pair(i) for i in original}
        return items + [i for i in items if pair(i) not in known]
    raise ValueError('Unknown inventory change')


def _predicate(query):
    either = query.startswith('either ')
    tokens = re.split(', or ' if either else ', (?:and )?', query.removeprefix('either '))
    tests = []
    for term in tokens:
        m = re.fullmatch(r'(\w+) is (not )?('+_ATTRIBUTE+r')', term)
        if not m or m[1] not in Item._fields:
            raise ValueError('Unknown attribute')
        tests.append((m[1], bool(m[2]), m[3]))
    if not 1 <= len(tests) <= 16:
        raise ValueError('Query size')
    return lambda item: (any if either else all)((getattr(item, key)==value) != invert for key, invert, value in tests)


def inventory(text):
    if 'Initially, I had ' not in text or 'following attributes:' not in text:
        return None
    body, sep, tail = text.partition('In my current collection, how many items have the following attributes: ')
    query, mark, followup = tail.partition('?')
    if not sep or not mark or '?' in followup:
        return None
    header, *events = re.split(r'\.\s+Then,? ', body.strip().removesuffix('.'))
    if len(events)>32:
        return None
    original = items = _initial(header)
    sizes = [len(items)]
    lost = None
    for event in events:
        if lost:
            return None
        if m := re.fullmatch(r'I lost one of the ([\w-]+) items in my collection', event):
            lost = m[1]
            continue
        items = _apply(original, items, event)
        if len(items) > 4096:
            raise ValueError('Inventory size limit')
        sizes.append(len(items))
    accept = _predicate(query)
    before = sum(map(accept, items))
    # Vary the lost item over every feasible identity. Never resolve it arbitrarily.
    possible = {before-int(accept(i)) for i in items if i.size==lost} if lost else {before}
    if not possible:
        return None
    value = str(next(iter(possible))) if len(possible)==1 else ('unknown' if '"unknown"' in followup else None)
    facts = {'sizes_after_edits': sizes, 'matches_before_loss': before, 'possible_counts': sorted(possible)}
    return Calculation('inventory with checked marginal totals', facts, value)
