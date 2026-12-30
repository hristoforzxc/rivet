"""Tentative cross-table matches. Only row positions and counts leave this module."""

from collections import Counter
import csv
from dataclasses import dataclass, field
from datetime import date
from hashlib import sha256
from io import StringIO
from itertools import combinations
from pathlib import PurePosixPath
import re
from time import monotonic
from unicodedata import normalize

from . import constraints


_ACTION = re.compile(r'\b(?:link(?:ing)?|match(?:ing)?|reconcile|deduplicate|group(?:ing)?|cluster(?:ing)?|identify|resolve|'
                     r'сопостав\w*|сгруппир\w*|объедин\w*|найд\w*)\b', re.I)
_RECORDS = re.compile(r'\b(?:rows?|records?|entries|duplicates?|запис\w*|строк\w*|дубликат\w*)\b', re.I)
_IDENTITY = re.compile(r'\b(?:entity resolution|record linkage|deduplicat\w*|same (?:physical |real.world )?'
                       r'(?:person|customer|user|product|entity|individual|item|device|account)|'
                       r'одн\w* (?:и то\w* )?(?:человек\w*|клиент\w*|пользовател\w*|товар\w*|устройств\w*)|'
                       r'дубликат\w*)\b', re.I)
_ACROSS = re.compile(r'\b(?:across|between|all (?:the )?(?:tables|files)|cross.source|между|из разных)\b', re.I)
_COMPLETE = re.compile(
    r'\b(?:each|every|all) (?:of the )?(?:(?:input|source|original) )?(?:records?|rows?|entries|entry)'
    r'\b[^.!?;\n]{0,70}\b(?:exactly once|(?:exactly|only) one (?:cluster|group))\b|'
    r'\b(?:partition|include|cover) (?:all|every|each) (?:(?:input|source|original) )?(?:records?|rows?)\b|'
    r'\b(?:кажд\w*|все) (?:исходн\w* )?(?:запис\w*|строк\w*)\b[^.!?;\n]{0,70}\bровно (?:один раз|в одну группу)\b',
    re.I)
_SUBSET = re.compile(r"\b(?:except|excluding|omit|sample|subset|only (?:matched|duplicate)|"
                     r"(?:do not|don't|never|не) (?:include|cover|partition|включ\w*)|кроме|исключ\w*)\b", re.I)
_EXCLUDED = re.compile(r"\b(?:(?:do not|don't|never|without|avoid) (?:try(?:ing)? to )?"
                       r"(?:match|group|cluster|link|deduplicat|reconcil|infer|identif)\w*|"
                       r"не (?:сопостав|сгруппир|группир|объедин)\w*)\b", re.I)
_MISSING = {'', 'unknown', 'na', 'null', 'none', 'missing', 'undefined', 'redacted', 'notavailable'}
_SEPARATORS = re.compile(r'[\W_]+')
_MONTHS = {s: i for i, s in enumerate('jan feb mar apr may jun jul aug sep oct nov dec'.split(), 1)}
_STREET = {'road': 'rd', 'street': 'st', 'avenue': 'ave', 'apartment': 'apt', 'boulevard': 'blvd',
           'lane': 'ln', 'drive': 'dr', 'circle': 'cir', 'court': 'ct', 'place': 'pl', 'highway': 'hwy',
           'north': 'n', 'south': 's', 'east': 'e', 'west': 'w', 'suite': 'ste', 'parkway': 'pkwy'}
_FIELDS = {
    'id': 'id rowid recordid', 'first': 'firstname givenname forename', 'last': 'lastname surname familyname',
    'full': 'fullname firstlastname', 'reversed': 'lastfirstname surnamefirstname',
    'phone': 'phone telephone phonenumber mobilephone phonecontact',
    'email': 'email emailaddress mailaddress', 'birth': 'dob dateofbirth birthdate birthday',
    'address': 'address streetaddress billingaddress serviceaddress mailingaddress',
    'serial': 'serial serialnumber', 'barcode': 'barcode gtin', 'sku': 'sku', 'isbn': 'isbn',
    'taxid': 'taxid ssn', 'tax_suffix': 'taxidlast4 ssnlast4 last4ssn',
    'license': 'licenseid driverlicense driverslicense',
}
_AXIS = {name: key for key, names in _FIELDS.items() for name in names.split()}
_STRONG = ('serial', 'barcode', 'sku', 'isbn', 'taxid', 'license')
_MAX_ROWS = 128_000
_MAX_CHARS = 20 * 1024 * 1024
_MIN_SCORE = 9


@dataclass(frozen=True)
class Proposal:
    versions: dict[str, str]
    group_ids: dict[str, list[int]] = field(repr=False)
    row_keys: dict[str, set[str]] = field(repr=False)
    ambiguous: int
    conflicts: int
    ignored_blocks: int
    require_complete: bool = False

    def summary(self):
        sizes = Counter(g for column in self.group_ids.values() for g in column)
        return {'rows_by_path': {k: len(v) for k, v in self.group_ids.items()},
                'group_sizes': dict(sorted(Counter(sizes.values()).items())),
                'ambiguous_edges_skipped': self.ambiguous, 'conflicts_skipped': self.conflicts,
                'frequent_keys_skipped': self.ignored_blocks,
                'assumption': 'At most one record per source per entity. Uncertain links may remain separate.'}

    def audit(self, value):
        """Compare an explicit record partition to the inputs, independently of suggested group IDs."""
        groups = _select(value, 'groups', 'clusters') if isinstance(value, dict) else value
        if not isinstance(groups, list) or len(groups) > 2 * _MAX_ROWS:
            return None
        labels = {}
        for name in self.row_keys:
            path = PurePosixPath(name)
            for key in {name, path.name, path.stem, *re.split(r'[-_. ]', path.stem)} - {''}:
                labels[key] = name if labels.get(key, name) == name else None
        seen, group_labels = set(), set()
        repeated = duplicates = multiple = invalid = empty = count = unresolved = 0
        for group in groups:
            members = group
            if isinstance(group, dict):
                members = _select(group, 'members', 'records', 'rows')
                label = _select(group, 'group_id', 'cluster_id')
                if type(label) in (str, int):
                    duplicates += label in group_labels
                    group_labels.add(label)
            if not isinstance(members, list):
                return None
            empty += not members
            sources = set()
            repeated_source = False
            for row in members:
                count += 1
                if not isinstance(row, dict) or count > 2 * _MAX_ROWS:
                    return None
                origin = _select(row, 'source', 'path', 'file')
                key = _select(row, 'record_id', 'row_id', 'id')
                if not isinstance(origin, str) or type(key) not in (str, int):
                    return None
                name = labels.get(origin)
                if not name:
                    # A custom or shared alias is not proof of a missing record.
                    unresolved += 1
                    continue
                repeated_source |= name in sources
                sources.add(name)
                pair = name, str(key)
                if pair[1] not in self.row_keys[name]:
                    invalid += 1
                    continue
                repeated += pair in seen
                seen.add(pair)
            multiple += repeated_source
        omitted = sum(map(len, self.row_keys.values())) - len(seen)
        return dict(referenced=count, omitted=omitted if not unresolved else None, unresolved_sources=unresolved,
                    repeated=repeated, unknown=invalid, empty_groups=empty, repeated_group_ids=duplicates,
                    groups_without_distinct_sources=multiple)

    def validate(self, value):
        """Reject provable coverage errors only for a requested single-file partition."""
        report = self.audit(value)
        if report and self.require_complete:
            issues = [f'{key}={report[key]}' for key in ('omitted', 'repeated', 'unknown', 'empty_groups',
                                                         'repeated_group_ids') if report[key]]
            total = sum(map(len, self.row_keys.values()))
            if report['omitted'] is None and report['referenced'] != total:
                issues.append(f"referenced={report['referenced']}, expected={total}")
            if issues:
                raise ValueError('Incomplete or invalid record partition: ' + ', '.join(issues))
        return report


def _select(obj, *names):
    items = [obj[k] for k in names if k in obj]
    return items[0] if len(items) == 1 else None


def _key(text):
    return _SEPARATORS.sub('', normalize('NFKC', text).casefold())


def _birth(text):
    """Keep month/day order only when explicit. Ambiguous dates are weak evidence."""
    bits = _SEPARATORS.split(text.casefold().strip(' .,\t'))
    if len(bits) == 1 and bits[0].isdecimal() and len(bits[0]) == 8:
        s = bits[0]
        bits = [s[:4], s[4:6], s[6:]] if s[:2] in ('18', '19', '20') else [s[:2], s[2:4], s[4:]]
    if len(bits) != 3 or max(map(len, bits)) > 12:
        return ()
    a, b, c = bits
    if len(a) == 4 and a.isdecimal():
        year = a
        choices = [(b, c)]
    else:
        year = c
        choices = [(a, b), (b, a)]
    if len(year) not in (2, 4) or not year.isdecimal():
        return ()
    out = []
    for month, day in choices:
        m = int(month) if month.isdecimal() else _MONTHS.get(month[:3])
        if m and day.isdecimal():
            try:
                value = date(int(year) if len(year) == 4 else 2000 + int(year), m, int(day))
            except ValueError:
                continue
            out.append((value.year % 100, value.month, value.day, value.year if len(year) == 4 else None))
    return tuple(dict.fromkeys(out))


def _features(values):
    fields = {}
    for k, raw in values.items():
        if not raw or k == 'id' or len(raw) > 256:
            continue
        v = _key(raw)
        if v in _MISSING:
            continue
        if k in _STRONG or k.startswith('license.'):
            if len(v) >= 6 and len(set(v)) >= 3:
                fields[k] = v
        elif k == 'tax_suffix':
            if len(v) == 4 and v.isdecimal() and len(set(v)) > 1:
                fields[k] = v
        elif k == 'phone':
            digits = ''.join(filter(str.isdecimal, raw))
            if len(digits) == 11 and digits[0] == '1':
                digits = digits[1:]
            if 7 <= len(digits) <= 15 and len(set(digits)) >= 3:
                fields[k] = digits
        elif k == 'email':
            email = raw.strip().casefold()
            if re.fullmatch(r'[^@\s]+@[^@\s]+\.[^@\s]+', email):
                fields[k] = email
        elif k == 'address':
            if len(v) >= 6:
                fields[k] = ' '.join(_STREET.get(word, word) for word in _SEPARATORS.split(raw.casefold()) if word)
        elif k == 'birth':
            if candidates := _birth(raw):
                fields[k] = candidates
        elif k in ('full', 'reversed'):
            parts = raw.replace(',', ' ').split()
            if 2 <= len(parts) <= 6:
                first, last = (parts[1], parts[0]) if ',' in raw or k == 'reversed' else (parts[0], parts[-1])
                fields.update(first=_key(first), last=_key(last))
        elif k in ('first', 'last'):
            fields[k] = v
    if 'taxid' in fields:
        tail = fields['taxid'][-4:]
        if tail.isdecimal() and len(set(tail)) > 1:
            if fields.get('tax_suffix', tail) != tail:
                raise ValueError('Inconsistent ID suffix')
            fields['tax_suffix'] = tail
    if fields.get('first') and fields.get('last'):
        fields['name'] = (fields['first'], fields['last'])
    return fields


def _load(path, text, checkpoint, budget, strong, seen):
    sep = '\t' if path.casefold().endswith('.tsv') else ','
    reader = csv.reader(StringIO(text.removeprefix('\ufeff'), newline=''), delimiter=sep, strict=True)
    header = [_key(w) for w in next(reader, [])]
    if not 2 <= len(header) <= 64 or not all(header) or len(set(header)) != len(header):
        raise ValueError('Invalid header')
    columns = {}
    for i, word in enumerate(header):
        axis = _AXIS.get(word)
        if not axis and re.fullmatch(r'drivers?license[a-z]{2}', word):
            axis = 'license.' + word[-2:]  # Keep jurisdictions separate.
            strong.add(axis)
        if axis:
            if axis in columns:
                raise ValueError('Ambiguous field')
            columns[axis] = i
    if 'id' not in columns or len(columns) < 2:
        raise ValueError('Missing row key or supported attributes')
    for j, row in enumerate(reader):
        if j % 256 == 0:
            checkpoint()
        if j >= budget or len(row) != len(header):
            raise ValueError('Row limit or inconsistent table width')
        key = row[columns['id']]
        if not key.strip() or key in seen or len(key) > 256:
            raise ValueError('No unique source row key')
        seen.add(key)
        yield _features({name: row[i] for name, i in columns.items()})
    if not seen:
        raise ValueError('Empty table')


def _transposed(x, y):
    """An adjacent transposition in an otherwise identical value, never an edit chain."""
    if len(x) != len(y) or len(x) < 3:
        return False
    for i, (a, b) in enumerate(zip(x, y)):
        if a != b:
            return x[i:i+2] == y[i:i+2][::-1] and x[i+2:] == y[i+2:]
    return False


def _one_letter(x, y):
    """One insertion, deletion or substitution in a name of at least five letters."""
    if len(x) > len(y):
        x, y = y, x
    if len(x) < 5 or len(y) - len(x) > 1:
        return False
    for i, char in enumerate(x):
        if char != y[i]:
            start = i + 1 if len(x) == len(y) else i
            return x[start:] == y[i+1:]
    return len(x) < len(y)


def _prefix_swap(short, long):
    """A swap may cross the end of an abbreviated name in the longer source."""
    n = len(short)
    return (_transposed(short, long[:n]) or
            (n < len(long) and short[:-1] == long[:n-1] and short[-1] == long[n]))


def _compatible_prefix(short, long):
    """Can one adjacent swap in each source recover an identical prefix?

    At the first mismatch at least one of the two swaps must start there.
    Trying those two choices avoids a quadratic scan through spelling variants.
    """
    if long.startswith(short) or _prefix_swap(short, long):
        return True
    n = len(short)
    for i, char in enumerate(short):
        if char == long[i]:
            continue
        if i + 1 < n:
            fixed = short[:i] + short[i:i+2][::-1] + short[i+2:]
            if _prefix_swap(fixed, long):
                return True
        if i + 1 < len(long):
            fixed = long[:i] + long[i:i+2][::-1] + long[i+2:n]
            return _transposed(short, fixed[:n])
        break
    return False


def _given(x, y):
    if x == y:
        return 7 if len(x) > 1 else 0
    if _transposed(x, y):
        return 6
    if len(x) > len(y):
        x, y = y, x
    if len(x) >= 3:
        if y.startswith(x):
            return 3
        if _compatible_prefix(x, y):
            return 5 if len(x) == len(y) else 2
    return 1 if _one_letter(x, y) else -7


def _ordinal(candidate):
    yy, month, day, year = candidate
    return date(year or 2000 + yy, month, day).toordinal()


def _affinity(left, right, strong):
    """An exact institutional key or several independent attributes must agree."""
    score = 0
    for k in strong:
        if k in left and k in right:
            if left[k] != right[k]:
                return -1
            score += 26
    identified = score > 0
    if 'tax_suffix' in left and 'tax_suffix' in right and not ('taxid' in left and 'taxid' in right):
        if left['tax_suffix'] != right['tax_suffix']:
            return -1
        score += 7
    contact = 'email' in left and left['email'] == right.get('email')
    private = contact and not ('shared_email' in left or 'shared_email' in right)
    if contact:
        score += 11 if private else 4
    elif 'email' in left and 'email' in right:
        score -= 2
    birth = 'birth' in left and 'birth' in right
    if birth:
        a, b = left['birth'], right['birth']
        if any(x[:3] == y[:3] and (not x[3] or not y[3] or x[3] == y[3]) for x in a for y in b):
            score += 6 if len(a) == len(b) == 1 else 5
        elif any(abs(_ordinal(x) - _ordinal(y)) == 1 for x in a for y in b):
            score += 1
        elif identified:
            score -= 10
        else:
            return -1
    personal = identified or private or birth or ('tax_suffix' in left and 'tax_suffix' in right)
    if 'phone' in left and 'phone' in right:
        x, y = left['phone'], right['phone']
        score += 4 if x == y else 3 if _transposed(x, y) else 0
    if 'address' in left and left['address'] == right.get('address'):
        score += 4
    support = score
    if 'last' in left and 'last' in right:
        x, y = left['last'], right['last']
        score += 2 if x == y else 1 if _transposed(x, y) or _one_letter(x, y) else 0
    if 'first' in left and 'first' in right:
        given = _given(left['first'], right['first'])
        if given < 0 and not identified:
            return -1
        score += given
        personal |= given > 0
    # A name alone, or a household with no personal evidence, cannot create an edge.
    return score if support > 0 and personal else min(score, _MIN_SCORE - 1)


def _shared_contacts(rows, source, checkpoint):
    """A mailbox used by two people in a single export is household-level evidence."""
    seen, shared = {}, set()
    for n, row in enumerate(rows):
        if not n % 1024:
            checkpoint()
        if value := row.get('email'):
            mask = 1 << source[n]
            if seen.get(value, 0) & mask:
                shared.add(value)
            seen[value] = seen.get(value, 0) | mask
    for row in rows:
        if row.get('email') in shared:
            row['shared_email'] = True


def _candidates(rows, source, strong, checkpoint):
    # Index one attribute at a time. A common value cannot generate O(n²) work.
    edges = {}
    ignored = considered = 0
    for key in (*strong, 'email', 'phone', 'address', 'name', 'birth', 'tax_suffix', 'phone_digits'):
        index = {}
        for i, row in enumerate(rows):
            if not i % 1024:
                checkpoint()
            if key == 'phone_digits':
                if 'phone' not in row:
                    continue
                values = (''.join(sorted(row['phone'])),)
            elif key not in row:
                continue
            else:
                values = [x[:3] for x in row[key]] if key == 'birth' else (row[key],)
            for value in values:
                bucket = index.setdefault(value, [])
                if len(bucket) <= 12:
                    bucket.append(i)
        for n, bucket in enumerate(index.values()):
            if not n % 256:
                checkpoint()
            if len(bucket) > 12:
                ignored += 1
                continue
            for a, b in combinations(bucket, 2):
                if source[a] == source[b] or (a, b) in edges:
                    continue
                if key == 'phone_digits' and not _transposed(rows[a]['phone'], rows[b]['phone']):
                    continue
                considered += 1
                if considered > 2_000_000 or len(edges) >= 400_000:
                    raise ValueError('Too many candidate edges')
                score = _affinity(rows[a], rows[b], strong)
                if score >= _MIN_SCORE:
                    edges[a, b] = score
    return edges, ignored


def _consensus(options, full):
    """Find relations common to every partition within one point of the optimum.

    Each option covers a subset of vertices and supplies a score and a bitset
    of its implied pairs. Anchor on the lowest uncovered vertex so that a
    partition has only one representation. Singletons are always legal.
    """
    memo = {0: (0, 0, 0)}

    def solve(mask):
        if mask in memo:
            return memo[mask]
        choices = []
        for group, weight, pairs in options[(mask & -mask).bit_length()-1]:
            if group & mask == group:
                score, exact, close = solve(mask ^ group)
                choices.append((weight + score, pairs | exact, pairs | close))
        best = max(x[0] for x in choices)
        exact = close = -1
        for score, same, near in choices:
            if score == best:
                exact &= same
                close &= near
            elif score == best - 1:
                close &= same
        memo[mask] = best, exact, close
        return memo[mask]

    return solve(full)[2]


def _joint(vertices, rows, source, strong, edges):
    """Jointly resolve small, connected sets where separate pair decisions compete."""
    n = len(vertices)
    options = [[(1 << i, 0, 0)] for i in range(n)]
    adjacency = [0] * n
    weights = {}
    for i, j in combinations(range(n), 2):
        a, b = vertices[i], vertices[j]
        if source[a] == source[b]:
            continue
        if (a, b) in edges:
            adjacency[i] |= 1 << j
            adjacency[j] |= 1 << i
            weights[i, j] = edges[a, b] - _MIN_SCORE + 2
        else:
            # Disagreement cannot be concealed by an intermediate link. Missing
            # evidence by itself is neutral, e.g. two kinds of product numbers.
            value = _affinity(rows[a], rows[b], strong)
            if value >= 0:
                weights[i, j] = 0
    for size in range(2, len({source[k] for k in vertices}) + 1):
        for group in combinations(range(n), size):
            score = pairs = 0
            for i, j in combinations(group, 2):
                if (i, j) not in weights:
                    break
                score += weights[i, j]
                pairs |= 1 << (i*n + j)
            else:
                if not score:
                    continue
                mask = sum(1 << i for i in group)
                reached = todo = 1 << group[0]
                while todo:
                    bit = todo & -todo
                    todo ^= bit
                    todo |= adjacency[bit.bit_length()-1] & mask & ~reached
                    reached |= todo
                if reached == mask:
                    options[group[0]].append((mask, score, pairs))
    shared = _consensus(options, (1 << n) - 1)
    assignment = {}
    for j, b in enumerate(vertices):
        assignment[b] = next((vertices[i] for i in range(j) if shared & (1 << (i*n+j))), b)
    return assignment


def _join(rows, source, strong, edges, checkpoint):
    # Keep reciprocal best matches only. A tie or a one-point lead is ambiguous.
    best = {}
    for n, ((a, b), value) in enumerate(edges.items()):
        if not n % 1024:
            checkpoint()
        for key in ((a, source[b]), (b, source[a])):
            hi, lo = best.get(key, (0, 0))
            best[key] = (value, hi) if value > hi else (hi, max(lo, value))

    def clear(a, b, value):
        hi, lo = best[a, source[b]]
        return hi == value and hi >= lo + 2

    root = list(range(len(rows)))
    groups = {}
    masks = [1 << channel for channel in source]
    rejected = []
    for n, ((a, b), value) in enumerate(sorted(edges.items(), key=lambda x: -x[1])):
        if n % 512 == 0:
            checkpoint()
        i, j = root[a], root[b]
        if i == j:
            continue
        if not clear(a, b, value) or not clear(b, a, value):
            rejected.append((a, b, False))
            continue
        left, right = groups.get(i, [i]), groups.get(j, [j])
        if (masks[i] & masks[j] or any(_affinity(rows[x], rows[y], strong) < 0
                                       for x in left for y in right)):
            rejected.append((a, b, True))
            continue
        masks[i] |= masks[j]
        for item in right:
            root[item] = i
        groups[i] = left + right
        groups.pop(j, None)
    # The reciprocal join is already exact on uncontested components. Only
    # reconsider components connected by a rejected edge. Leave large, dense
    # blocks to the conservative method above rather than unbounded enumeration.
    neighbours = {}
    for a, b, _ in rejected:
        i, j = root[a], root[b]
        if i != j:
            neighbours.setdefault(i, set()).add(j)
            neighbours.setdefault(j, set()).add(i)
    visited = set()
    for first in neighbours:
        if first in visited:
            continue
        checkpoint()
        stack, component = [first], []
        while stack:
            i = stack.pop()
            if i in visited:
                continue
            if len(visited) % 1024 == 0:
                checkpoint()
            visited.add(i)
            component.extend(groups.get(i, [i]))
            stack.extend(neighbours[i] - visited)
        if len(component) <= 8:
            for item, target in _joint(sorted(component), rows, source, strong, edges).items():
                root[item] = target
    conflicts = sum(flag and root[a] != root[b] for a, b, flag in rejected)
    ambiguous = sum(root[a] != root[b] for a, b in edges) - conflicts
    return root, ambiguous, conflicts


def fit(tables, checkpoint, *, require_complete=False):
    """Fit a bounded match on complete CSV/TSV sources. Keep every singleton."""
    if (not 2 <= len(tables) <= 8 or len(dict(tables)) != len(tables)
            or sum(len(text) for _, text in tables) > _MAX_CHARS):
        raise ValueError('Expected two to eight distinct bounded tables')
    rows, source, spans, versions, keys = [], [], {}, {}, {}
    strong = set(_STRONG)
    for channel, (path, text) in enumerate(sorted(tables)):
        checkpoint()
        start = len(rows)
        keys[path] = set()
        try:
            rows.extend(_load(path, text, checkpoint, _MAX_ROWS - start, strong, keys[path]))
        except csv.Error:
            raise ValueError('Malformed table') from None
        source.extend([channel] * (len(rows) - start))
        spans[path] = slice(start, len(rows))
        versions[path] = sha256(text.encode()).hexdigest()
    strong = tuple(sorted(strong))
    _shared_contacts(rows, source, checkpoint)
    edges, ignored = _candidates(rows, source, strong, checkpoint)
    root, ambiguous, conflicts = _join(rows, source, strong, edges, checkpoint)
    names = {}
    ids = [names.setdefault(x, len(names) + 1) for x in root]
    checkpoint()
    return Proposal(versions, {key: ids[span] for key, span in spans.items()}, keys, ambiguous, conflicts,
                    ignored, require_complete)


def detect(workspace, request, outputs, remaining):
    request = constraints.directives(request)
    if (not outputs or not _ACTION.search(request) or _EXCLUDED.search(request) or not _RECORDS.search(request)
            or not _IDENTITY.search(request) or not _ACROSS.search(request) or remaining() < 30):
        return None
    end = monotonic() + min(12, remaining() * .15)

    def tick():
        if monotonic() >= end or remaining() < 8:
            raise TimeoutError('Optional table matching interrupted')

    try:
        inputs = [path for path in workspace.files() if path.lower().endswith(('.csv', '.tsv')) and path not in outputs]
        if not 2 <= len(inputs) <= 8:
            return None
        tables, length = [], 0
        for path in inputs:
            tick()
            text = workspace.read(path)
            length += len(text)
            if length > _MAX_CHARS:
                return None
            tables.append((path, text))
        complete = len(outputs) == 1 and bool(_COMPLETE.search(request)) and not _SUBSET.search(request)
        proposal = fit(tables, tick, require_complete=complete)
        if any(n > 1 for n in proposal.summary()['group_sizes']):
            return proposal
    except (OSError, ValueError):
        return None
    return None
