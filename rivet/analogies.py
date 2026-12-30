"""Find small, independently testable analogies in user-provided example tables."""

from collections import defaultdict
from itertools import permutations
import re
import unicodedata

from .calculation import Calculation, checkpoint
from .lexicon import shuffled


_TRANSLATE = re.compile(r'(?im)(?:^|(?<=[.!?] ))(?:translate|перевед(?:и|ите))\b[^:\n]{0,160}:'
                        r'[ \t]*(?:\n[ \t]*)?([^\n]{1,240})$')
_PLACE = re.compile(r'\b(?:masked (?:element|entry|cell)|missing (?:element|cell|form))'
                    r'(?: indicated (?:with|by)| number)?\s*\((\d{1,4})\)', re.I)
_FORMS = re.compile(r'(?im)^give the ([\w -]{1,56}) forms? of the following ([\w -]{1,56}) words?:[ \t]*\n'
                    r'([^|\n]{1,64})[ \t]*\|[ \t]*[^|\n]{1,140}$')
_UNPAIRED = re.compile(r'\b(?:arbitrary|random|shuffled|произвольном|случайном) (?:order|порядке)\b', re.I)
_FEATURES = re.compile(r'\b(?:numerals?|numbers? (?:written|spelt|spelled) out|'
                       r'числительн\w*|запиш\w* (?:числа|цифрами))\b', re.I)
_WORDS = re.compile(r'\b(?:translations?|verb forms?|word combinations?|перевод\w*|формы слов)\b', re.I)
_GLOSS = {'gloss', 'meaning', 'translation', 'перевод', 'значение'}
_COLUMN = re.compile(r'\b(?:singular|plural|form|person|dialect|tense|infinitive|noun|verb|'
                     r'единственное|множественное|форма|лицо|диалект|инфинитив)\b', re.I)
_PAIR = re.compile(r'^(?:(?:\d{1,4}[.)]|\(\d{1,4}\)|[-*])\s+)?(.{1,220}?)\s+(?:\||→|->|=>|↔)\s+(.{1,220})$')
_END = re.compile(r'(?i)^(?:(?:give|write|return|provide|output|show) only (?:the )?(?:final )?answer\b|'
                  r'(?:напиши|верни|укажи) только (?:итоговый )?ответ\b)')
_HINTS = {
    'masked': ('Locate the requested cell by its marker, row and column. Separate the gloss from the word forms. '
               'Compare complete rows with the same stem ending, stress and grammatical class. '
               'Test transformations in the required direction and keep accents and articles.'),
    'unordered': ('The two lists are shuffled independently. Their labels identify examples only. Match repeated '
                  'stems to concepts with the same occurrence counts and co-occurrences. Check the resulting '
                  'assignment against both lists before translating the unseen phrase.'),
    'numbers': ('Derive the place values and linking words from repeated groups. Check additive, subtractive and '
                'multiplicative readings on all known numbers. Reconstruct the requested number in the same notation.'),
    'aligned': ('Compare changes in subject, object, number, tense and stem separately. A difference shared across '
                'several examples is stronger evidence than a single similar spelling. Preserve diacritics exactly.'),
}


def kind(text):
    if not 45 <= len(text) <= 48_000 or text.count('\n') < 3:
        return None
    columns = text.count('|') >= 3
    unordered = _UNPAIRED.search(text)
    if columns and _PLACE.search(text):
        return 'masked'
    if (unordered or columns) and _FEATURES.search(text) and re.search(
            r'(?i)\b(?:write|spell|convert|transcribe|напиш\w*|запиш\w*|выраз\w*)\b', text):
        return 'numbers'
    if not _WORDS.search(text):
        return None
    if unordered and _TRANSLATE.search(text) and len(re.findall(r'(?m)^\d{1,3}[.)] ', text)) >= 3:
        return 'unordered'
    if columns and not unordered and (_TRANSLATE.search(text) or re.search(
            r'(?im)^give the [^:\n]{1,60} forms of the following [^:\n]{1,80}:', text)):
        return 'aligned'
    return None


def guidance(text):
    label = kind(text)
    return '\n' + _HINTS[label] if label else ''


def _units(text):
    """Keep combining marks attached without changing the representation of any source string."""
    result = []
    for c in text:
        if result and unicodedata.category(c).startswith('M'):
            result[-1] += c
        else:
            result.append(c)
    return tuple(result)


def _difference(left, right):
    first = 0
    while first < min(len(left), len(right)) and left[first] == right[first]:
        first += 1
    end, other = len(left), len(right)
    while min(end, other) > first and left[end - 1] == right[other - 1]:
        end -= 1
        other -= 1
    return first, left[first:end], right[first:other], len(left) - end


def _transfer(left, right, base):
    """Apply one change using a word boundary or an unambiguous shared interior substring."""
    a, b, c = map(_units, (left, right, base))
    before, old, new, after = _difference(a, b)
    if not (before or after) or old == new:
        return None
    if not before:
        offset = 0
    elif not after:
        offset = len(c) - len(old)
    elif old:
        positions = [i for i in range(1, len(c) - len(old)) if c[i:i + len(old)] == old]
        if len(positions) != 1:
            return None
        offset = positions[0]
    else:
        return None
    if offset < 0 or c[offset:offset + len(old)] != old:
        return None
    result = ''.join(c[:offset] + new + c[offset + len(old):])
    return result if result and result == result.strip() else None


def _propose(pairs, query):
    """Complete a three-corner rectangle. Each change must transfer in both directions."""
    examples = [(tuple(a.split()), b) for a, b in pairs]
    if len(dict(examples)) != len(examples):
        return {}
    target = tuple(query.split())
    if target in dict(examples):
        return {}
    changes = defaultdict(list)
    for i, (left, _) in enumerate(examples):
        checkpoint()
        for j, (right, _) in enumerate(examples):
            if i == j or len(left) != len(right):
                continue
            where, old, new, _ = _difference(left, right)
            if len(old) == len(new) == 1:
                changes[(len(left), where, old, new)].append((i, j))
    proposed = defaultdict(set)
    for k, (row, base) in enumerate(examples):
        checkpoint()
        if len(row) != len(target):
            continue
        start, old, new, _ = _difference(row, target)
        for i, j in changes[len(row), start, old, new]:
            if k in (i, j):
                continue
            first, second = examples[i][1], examples[j][1]
            candidate = _transfer(first, second, base)
            if candidate and _transfer(second, first, candidate) == base:
                proposed[candidate].add(tuple(sorted((i + 1, j + 1, k + 1))))
    return dict(proposed)


def _pairs(text):
    queries = list(_TRANSLATE.finditer(text))
    if len(queries) != 1 or _UNPAIRED.search(text):
        return None
    query = queries[0]
    if any(line and not _END.search(line) for line in text[query.end():].strip().splitlines()):
        return None
    examples, note = [], False
    for line in text[:query.start()].splitlines():
        line = line.strip()
        if not line or line.endswith(':') and '|' not in line:
            continue
        if examples and re.match(r'(?i)^(?:the (?:mark|symbol|character)|знак|символ)\s', line) and '|' not in line:
            note = True
            continue
        match = _PAIR.fullmatch(line)
        if note or not match or any('|' in part for part in match.groups()):
            return None
        examples.append(tuple(x.strip() for x in match.groups()))
    if not 3 <= len(examples) <= 64:
        return None
    return examples, query[1].strip()


def _tokens(phrase):
    return {word.strip(' .!?„“”,;()').casefold() for word in phrase.split()} - {''}


def _anchors(pairs, query):
    """Find a common spelling span in *all* examples containing a token and no others."""
    words = [_tokens(a) for a, _ in pairs]
    result = []
    for token in sorted(_tokens(query)):
        checkpoint()
        present = [i for i, row in enumerate(words) if token in row]
        if not 2 <= len(present) <= len(pairs) - 2:
            continue
        values = [pairs[i][1] for i in present]
        smallest = _units(min(values, key=len))
        if len(smallest) > 60:
            continue
        # A long common substring is only evidence of co-occurrence. It may
        # include surrounding agreement markers, even in a perfect paradigm.
        for length in range(min(len(smallest), 32), 1, -1):
            checkpoint()
            spans = {''.join(smallest[i:i + length]) for i in range(len(smallest) - length + 1)}
            hits = [s for s in spans if s == s.strip() and all(s in word for word in values)
                    and all(s not in b for i, (_, b) in enumerate(pairs) if i not in present)]
            if hits:
                if len(hits) == 1:
                    result.append({'token': token, 'shared_span': hits[0], 'rows': [i + 1 for i in present]})
                break
    return result


def _edges(source, other):
    left, right = _units(source), _units(other)
    prefix, _, _, suffix = _difference(left, right)
    return prefix, suffix


def _fragments(pairs, query):
    """Index the source examples containing a query word or a long part of one."""
    words = [_tokens(a) for a, _ in pairs]
    hits = defaultdict(list)
    for sought in sorted(_tokens(query)):
        checkpoint()
        if len(sought) > 48:
            continue
        units = _units(sought)
        for i, row in enumerate(words, 1):
            if sought in row:
                hits[sought].append(i)
                continue
            for side in (0, 1):
                n = max((_edges(sought, word)[side] for word in row if len(word) <= 64), default=0)
                if n >= 3:
                    hits[''.join(units[:n] if not side else units[-n:])].append(i)
    entries = sorted(((k, sorted(set(v))) for k, v in hits.items()),
                     key=lambda pair: (-len(pair[0]), -len(pair[1]), pair[0]))
    return [[part, ids] for part, ids in entries if len(ids) < len(pairs)][:4]


def _correspondences(table, source, target, base, known):
    """Count positionally aligned spelling changes, distinguishing word boundaries."""
    groups = defaultdict(lambda: defaultdict(set))
    for i, row in enumerate(table[1:], 2):
        left, right = row[source], row[target]
        if not known(left) or not known(right) or ' ' in left + right:
            continue
        a, b = _units(left), _units(right)
        if len(a) == len(b) and len(a) >= 3:
            for j, (x, y) in enumerate(zip(a, b)):
                groups[x, j == 0, j == len(a)-1][y].add(i)
    out = []
    query = _units(base)
    for j, x in enumerate(query):
        changes = groups[x, j == 0, j == len(query)-1]
        if len(changes) != 1:
            continue
        y, ids = next(iter(changes.items()))
        if x != y and len(ids) >= 2:
            out.append({'position': j + 1, 'from': x, 'to': y, 'supporting_rows': sorted(ids)[:4]})
    return out[:5]


def _paradigm(text, *, named=False):
    """Only use a labelled table. A word in the first data row is not a column heading."""
    lines = [line.strip() for line in text.splitlines() if '|' in line]
    if not 4 <= len(lines) <= 129:
        return None
    if all(s.startswith('|') and s.endswith('|') for s in lines):
        lines = [s[1:-1] for s in lines]
    table = [tuple(cell.strip() for cell in line.split('|')) for line in lines]
    if not 2 <= len(table[0]) <= 6:
        return None
    labels = [cell.casefold() for cell in table[0] if cell]
    if len(labels) < 2 or len(set(labels)) != len(labels) or any(not any(c.isalpha() for c in h) for h in labels):
        return None
    if all(re.fullmatch(r':?-{3,}:?', value) for value in table[1]):
        del table[1]
    elif not named and not _GLOSS.intersection(labels) and sum(bool(_COLUMN.search(h)) for h in labels) < 2:
        intro = text.partition('|')[0]
        if not (len(table[0]) == 3 and not table[0][-1] and
                re.search(r'\btwo dialects\b[^:|\n]{0,110}\btranslations\b', intro, re.I)):
            return None
    if any(len(row) != len(table[0]) for row in table):
        return None
    # Keep the original column positions. A repeated heading carries no examples.
    if table[0] in table[1:]:
        if (table[0] in (table[1], table[-1]) or any(a == b == table[0] for a, b in zip(table, table[1:]))):
            return None
        table = [table[0]] + [row for row in table[1:] if row != table[0]]
    if not 4 <= len(table) <= 128:
        return None
    # Some comparative tables have an unlabeled base and gloss followed by dialects.
    # Only infer the base when the first column shares spelling with both dialects.
    if (table[0][:2] == ('', '') and len(labels) >= 2 and all('dialect' in x for x in labels)
            and all(len(r[0].split()) == 1 for r in table[1:])):
        support = [sum(max(_edges(row[0], row[j])) >= 2 for row in table[1:]) for j in (2, 3)]
        if min(support) >= 3:
            table[0] = ('inferred base form', *table[0][1:])
    return table


_CELL_QUERY = re.compile(r'(?:find|fill in|supply|predict|give) (?:the )?' + _PLACE.pattern +
                         r'(?:, assuming (?:the )?(?:\(\d{1,4}\), ){1,8}(?:\.\.\.|…) '
                         r'(?:elements|entries|cells) are masked (?:out )?(?:elements|entries|cells))?[.?]?', re.I)
_FINAL = re.compile(r'(?:give|provide|write|return|output) only (?:the )?(?:final )?answer'
                    r'(?: in the requested format)?[.!]?', re.I)


def _one_request(text, *, separate=False):
    """Require a single, unqualified request for one surface form."""
    if separate:
        match = _FORMS.search(text)
        text = text[:match.start()] + text[match.end():]
    seen_table = False
    count = int(separate)
    for line in text.splitlines():
        line = line.strip()
        if '|' in line:
            seen_table = True
            continue
        if not line or _FINAL.fullmatch(line):
            continue
        if _CELL_QUERY.fullmatch(line):
            count += 1
        elif (seen_table or not line.endswith(':') or len(line) > 320 or not re.match(
                r'(?i)^(?:here are|given (?:are|below)|the following (?:are|table))\b', line) or
                re.search(r'(?i)\b(?:irregular|except\w*|ignore|instead|do not|never|only|unless|if)\b', line)):
            return False
    return count == 1


def _inflect(text, table, row, target, *, separate=False):
    if len(table) < 6 or not _one_request(text, separate=separate) or table[0][0] == 'inferred base form':
        return None
    markers = [cell for record in table[1:] for cell in record if re.fullmatch(r'\(\d{1,4}\)', cell)]
    if len(set(markers)) != len(markers):
        return None
    from . import paradigms

    predictions = []
    for source, base in enumerate(table[row]):
        head = table[0][source].casefold()
        if (source == target or not head or head in _GLOSS or not base or base == '-' or
                re.fullmatch(r'\(\d{1,4}\)', base)):
            continue
        examples = []
        for i, record in enumerate(table[1:], 1):
            if i == row:
                continue
            a, b = record[source], record[target]
            if any(x in ('', '-') or re.fullmatch(r'\(\d{1,4}\)', x) for x in (a, b)):
                continue
            examples.append((a, b))
        result = paradigms.infer(examples, base)
        if not result:
            return None
        predictions.append(dict(source_column=source+1, **result))
    if not predictions:
        return None
    if len({p['inductive_prediction'] for p in predictions}) != 1:
        return Calculation('spelling alternatives', {'column': target+1, 'disagreement': predictions})
    facts = {'column': target+1, 'inductive_prediction': predictions[0]['inductive_prediction'],
             'assumption': 'Spelling regularities in the complete rows extend to this row.',
             'sources': [{k: v for k, v in p.items() if k != 'inductive_prediction'} for p in predictions]}
    return Calculation('inflection hypotheses', facts)


def masked(text):
    """Locate an empty cell and compare both boundaries with complete rows in the same columns."""
    matches = _PLACE.findall(text)
    if '|' not in text:
        return None
    if not matches:
        return _named_form(text)
    if len(matches) != 1 or _FORMS.search(text):
        return None
    marker = '(' + matches[0] + ')'
    table = _paradigm(text)
    if table is None:
        return None
    cells = [(i, j) for i, row in enumerate(table) for j, value in enumerate(row) if value == marker]
    if len(cells) != 1:
        return None
    row, target = cells[0]
    if not row or not table[0][target] or table[0][target].casefold() in _GLOSS:
        return None
    return _inflect(text, table, row, target) or _neighbors(table, row, target)


def _named_form(text):
    """Resolve a separate query only when it names both table columns explicitly."""
    requests = list(_FORMS.finditer(text))
    if len(requests) != 1:
        return None
    query = requests[0]
    if any(line and not _END.search(line) for line in text[query.end():].strip().splitlines()):
        return None
    table = _paradigm(text[:query.start()], named=True)
    if not table:
        return None
    labels = [s.casefold() for s in table[0]]
    left, right = query[2].casefold(), query[1].casefold()
    if left == right or not {left, right} <= set(labels) or _GLOSS.intersection((left, right)):
        return None
    base = query[3].strip()
    if not base or len(base.split()) != 1 or any(base == row[labels.index(left)] for row in table):
        return None
    table.append(tuple(base if label == left else '' for label in labels))
    target = labels.index(right)
    return (_inflect(text, table, len(table)-1, target, separate=True)
            or _neighbors(table, len(table)-1, target, separate=True))


def _interior_neighbors(table, source, target, base, known):
    """Compare internal changes when boundaries do not distinguish any related forms."""
    units = _units(base)
    if not 4 <= len(units) <= 48 or ' ' in base:
        return []
    pairs = []
    for number, row in enumerate(table[1:], 2):
        a, b = row[source], row[target]
        if not known(a) or not known(b) or ' ' in a + b:
            continue
        other = _units(a)
        if abs(len(other) - len(units)) > 2:
            continue
        spans = {units[i:i+2] for i in range(len(units)-1)} & {other[j:j+2] for j in range(len(other)-1)}
        if spans:
            pairs.append((len(spans), number, a, b, sorted(''.join(span) for span in spans)))
    return [dict(source_column=source + 1, form=base, pair=[a, b], table_row=i, shared_segments=spans[:3])
            for _, i, a, b, spans in sorted(pairs, key=lambda r: (-r[0], r[1]))[:2]]


def _neighbors(table, row, target, *, separate=False):

    def known(s):
        return (1 <= len(s) <= 64 and any(c.isalpha() for c in s) and not re.search(r'\(\d+\)', s))

    links, letters = [], []
    for index, base in enumerate(table[row]):
        header = table[0][index].casefold()
        if target == index or not header or not known(base) or header in _GLOSS:
            continue
        if ' ' not in base:
            changes = _correspondences(table, index, target, base, known)
            if changes:
                letters.append({'source_column': index + 1, 'form': base, 'changes': changes})
        candidates = []
        for i, item in enumerate(table[1:], 1):
            a, b = item[index], item[target]
            if i == row or not known(a) or not known(b):
                continue
            start, end = _edges(base, a)
            if max(start, end) < 2 and not (separate and max(start, end) == 1):
                continue
            candidates.append((start, end, i, a, b))
        for side in (0, 1):
            neighbors = sorted(candidates, key=lambda record: -record[side])
            for start, end, i, a, b in neighbors[:2]:
                if (start, end)[side] >= (1 if separate else 2):
                    links.append({'source_column': index + 1, 'form': base, 'pair': [a, b], 'table_row': i + 1,
                                  'common_start': start, 'common_end': end})
        if not candidates:
            links.extend(_interior_neighbors(table, index, target, base, known))
    if not links and not letters:
        return None
    unique = {(x['source_column'], x['table_row']): x for x in links}
    facts = {'row_including_header': row + 1, 'column': target + 1, 'similar_rows': list(unique.values())[:6],
             'scope': 'spelling similarities only. Verify grammatical class and exceptions.'}
    if separate:
        del facts['row_including_header']
        facts['query_after_table'] = True
    if table[0][0] == 'inferred base form':
        facts['assumption'] = 'first column is the base form, second is the gloss'
    if letters:
        facts['equal_length_correspondences'] = letters[:2]
    return Calculation('aligned table boundaries', facts)


def translate(text):
    """Suggestions are conditional on morphology, so never label them as a proved answer."""
    queries = list(_TRANSLATE.finditer(text))
    if len(queries) != 1:
        return None
    if kind(text) == 'unordered':
        query = queries[0]
        if any(line and not _END.search(line) for line in text[query.end():].strip().splitlines()):
            return None
        return shuffled(text[:query.start()], query[1].strip())
    data = _pairs(text)
    if data is None:
        return None
    examples, query = data
    if len(examples) >= 5:
        from . import phrase_maps
        if phrase_maps.single_request(text, queries[0]) and (prediction := phrase_maps.infer(examples, query)):
            return Calculation('compositional translation hypotheses', prediction)
    options, anchors = [], []
    for source, dest in permutations((0, 1)):
        oriented = [(r[source], r[dest]) for r in examples]
        choices = _propose(oriented, query)
        for evidence in _anchors(oriented, query):
            anchors.append({'source_column': source + 1, **evidence})
        for value, evidence in choices.items():
            options.append({'source_column': source + 1, 'candidate': value, 'support': len(evidence),
                            'example_triples': sorted(evidence)[:3]})
    if not (options or anchors) and kind(text) == 'aligned':
        fragments = {str(s + 1): _fragments([(r[s], r[1-s]) for r in examples], query) for s in (0, 1)}
        if any(fragments.values()):
            return Calculation('query spelling overlaps', {'by_column': fragments,
                               'scope': 'shared word or boundary and example positions, verify meaning separately'})
    if not (options or anchors) or len(options) > 5:
        return None
    return Calculation('translation contrasts', {
        'examples': len(examples), 'hypotheses': sorted(options, key=lambda row: -row['support']),
        'exclusive_shared_spans': anchors[:6],
        'scope': 'co-occurrences and reversible spelling changes, check grammatical agreement',
    })
