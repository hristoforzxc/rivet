"""Infer fixed-order translations from a small aligned table, with leave-one-out replay.

The words in one column name features. A feature has one nonempty realization
at its position. The other column can be a sequence of words or an unsegmented
form. Learn the order and the boundaries rather than assuming either one.
"""

from collections import Counter
from itertools import permutations
import re

from .analogies import _FINAL, _PAIR, _units
from .calculation import checkpoint
from .paradigms import _word


_INTRO = re.compile(r'(?:here are|given are|the following are|examples of) [^:!?\n.]{1,180}:', re.I)
_REQUEST = re.compile(r'translate(?: (?:into|to) (?:the )?[\w-]+(?: [\w-]+){0,3})?:', re.I)
_EXCEPTION = re.compile(r'\b(?:irregular\w*|except\w*|ignore|instead|do not|never|unless|if|only|also|'
                        r'without|omit|first|last|format|explain|twice|uppercase|lowercase|reverse|'
                        r'alphabetical|capitals|alternatives|plural|singular)\b', re.I)


def single_request(text, match):
    """Do not treat a header, note or additional task as incidental punctuation."""
    request = match[0].partition(':')[0].strip()+':'
    if not _REQUEST.fullmatch(request) or _EXCEPTION.search(request):
        return False
    head = [s.strip() for s in text[:match.start()].splitlines() if s.strip()]
    if head and _INTRO.fullmatch(head[0]) and not _EXCEPTION.search(head[0]):
        head = head[1:]
    return (all(_PAIR.fullmatch(line) for line in head) and
            all(_FINAL.fullmatch(s.strip()) for s in text[match.end():].splitlines() if s.strip()))


class _Limit(Exception):
    pass


class _Search:
    def __init__(self, limit):
        self.remaining = limit

    def step(self):
        self.remaining -= 1
        if self.remaining < 0:
            raise _Limit
        if self.remaining % 64 == 0:
            checkpoint()

    def maps(self, rows, size):
        """Enumerate every dictionary and permutation consistent with all complete rows."""
        assignment = {}
        used = [set() for _ in range(size)]

        def visit(i, j, start):
            self.step()
            if i == len(rows):
                yield order, assignment
                return
            left, right = rows[i]
            if j == size:
                if start == len(right):
                    yield from visit(i+1, 0, 0)
                return
            pos = order[j]
            key = pos, left[pos]
            if key in assignment:
                part = assignment[key]
                if right[start:start+len(part)] == part:
                    yield from visit(i, j+1, start+len(part))
                return
            # Every unassigned slot still needs at least one symbol. Preserve
            # the known sizes of the assigned slots later in this row.
            stop = len(right) - sum(len(assignment.get((k, left[k]), (None,))) for k in order[j+1:])
            first = stop if j+1 == size else start+1
            for end in range(max(first, start+1), stop+1):
                part = right[start:end]
                if part in used[pos]:
                    continue
                assignment[key] = part
                used[pos].add(part)
                yield from visit(i, j+1, end)
                used[pos].remove(part)
                del assignment[key]

        for order in permutations(range(size)):
            checkpoint()
            yield from visit(0, 0, 0)

    def decode(self, order, assignment, target):
        """Invert a map only when all segmentations give the same source phrase."""
        result = [None]*len(order)

        def visit(j, start):
            self.step()
            if j == len(order):
                if start == len(target):
                    yield tuple(result)
                return
            for (pos, value), part in assignment.items():
                if pos == order[j] and target[start:start+len(part)] == part:
                    result[pos] = value
                    yield from visit(j+1, start+len(part))

        return visit(0, 0)

    def predict(self, rows, query, size, reverse):
        agreed = None
        count = 0
        for order, assignment in self.maps(rows, size):
            count += 1
            if reverse:
                options = self.decode(order, assignment, query)
                guess = next(options, None)
                if not guess or next(options, None) is not None:
                    return None
            else:
                guess = tuple(x for i in order for x in assignment.get((i, query[i]), ()))
                if not all((i, query[i]) in assignment for i in order):
                    return None
            if agreed is not None and agreed != guess:
                return None
            agreed = guess
        return (agreed, count) if agreed is not None else None


def _fit(pairs, query, search):
    source = [tuple(a.split(' ')) for a, _ in pairs]
    size = len(source[0])
    if not 2 <= size <= 4 or any(len(row) != size for row in source):
        return None
    counts = Counter((i, word) for row in source for i, word in enumerate(row))
    if any(len(set(column)) < 2 for column in zip(*source)):
        return None
    packed = all(' ' not in b for _, b in pairs)
    output = [_units(b) if packed else tuple(b.split(' ')) for _, b in pairs]
    if any(not size <= len(row) <= (28 if packed else size) for row in output):
        return None
    forward = tuple(query.split(' '))
    reverse = packed and len(forward) == 1
    if not reverse and (len(forward) != size or any(counts[k] < 2 for k in enumerate(forward))):
        return None
    rows = sorted(zip(source, output), key=lambda pair: (len(pair[1]), pair[0]))
    result = search.predict(rows, _units(query) if reverse else forward, size, reverse)
    if not result:
        return None
    answer, n = result
    if reverse and any(counts[k] < 2 for k in enumerate(answer)):
        return None
    # A held-out query with a missing feature cannot be reconstructed.
    # Skip it. A disagreement on a recognizable row invalidates the model.
    checked = 0
    for i, (left, right) in enumerate(rows):
        if any(counts[k] < 2 for k in enumerate(left)):
            continue
        evidence = search.predict(rows[:i]+rows[i+1:], right if reverse else left, size, reverse)
        if evidence is None:
            continue
        if evidence[0] != (left if reverse else right):
            return None
        checked += 1
    if checked < 3:
        return None
    value = (' ' if reverse or not packed else '').join(answer)
    return dict(inductive_prediction=value, reconstructed_rows=checked, training_rows=len(rows),
                compatible_maps=n, slots=size, unsegmented=packed, inverse=reverse,
                assumption='Each position has a fixed vocabulary and the same output order in every row.')


def infer(examples, query, *, limit=180_000):
    """Keep only unanimous predictions with two witnesses per queried feature."""
    if not 5 <= len(examples) <= 32 or not _valid(query):
        return None
    columns = list(zip(*examples))
    if len(columns) != 2 or any(len(set(col)) != len(examples) or query in col or
                                not all(_valid(x) for x in col) for col in columns):
        return None
    checkpoint()
    search = _Search(limit)
    try:
        guesses = []
        for source in (0, 1):
            rows = [(row[source], row[1-source]) for row in examples]
            if result := _fit(rows, query, search):
                guesses.append(dict(result, feature_column=source+1))
    except _Limit:
        return None
    if len(guesses) == 1:
        return guesses[0]
    return None


def _valid(value):
    return len(value) <= 100 and all(_word(word) for word in value.split(' '))
