"""Conditional arithmetic evidence for numeral systems described by the user."""

from collections import Counter, defaultdict
from itertools import combinations
import re

from .calculation import Calculation, checkpoint


_POWERS = re.compile(r'\b(squares|cubes) of (?:the )?(?:numbers? )?([1-9]\d?) (?:through|to) ([1-9]\d?)\b', re.I)
_LIST = re.compile(r'\b(?:numbers?|numerals?)\s+((?:[1-9]\d{0,3},\s*){2,11}(?:and\s+)?[1-9]\d{0,3})\b', re.I)
_ARBITRARY = re.compile(r'\b(?:shuffled|arbitrary|random) order\b', re.I)
_QUERY = re.compile(r'(?im)^(?:write|spell|convert|transcribe|напиш\w*|запиш\w*|выраз\w*)\b[^:\n]{0,120}:'
                    r'\s*([^\n:]{1,120})$')


def supports(rows, totals, *, shuffled, limit=18000):
    """Solve descending sums. Each row consumes exactly one of the supplied totals.

    Prefer rows with one missing term. Otherwise branch on a term with the
    smallest finite bound. A truncated enumeration gives no evidence.
    """
    if (not 2 <= len(rows) == len(totals) <= 16 or len(set(totals)) != len(totals)
            or any(type(v) is not int or not 1 <= v <= 10000 for v in totals)
            or any(not 1 <= len(row) == len(set(row)) <= 8 for row in rows)):
        return None
    edges = sorted({pair for row in rows for pair in zip(row, row[1:])})
    evidence, values = defaultdict(set), {}
    count = nodes = 0

    def visit(remaining, available):
        nonlocal count, nodes
        checkpoint()
        nodes += 1
        if nodes > limit:
            return False
        if any(values[a] <= values[b] for a, b in edges if a in values and b in values):
            return True
        if not remaining:
            count += 1
            for name, number in values.items():
                evidence[name].add(number)
            return True
        forced, bounds = [], []
        for i in remaining:
            row = rows[i]
            missing = [word for word in row if word not in values]
            known = sum(values.get(word, 0) for word in row)
            possible = available if shuffled else (totals[i],)
            if not missing:
                if known not in possible:
                    return True
                return visit(remaining - {i}, available - {known})
            bound = max(possible) - known - len(missing) + 1
            if bound < 1:
                return True
            if len(missing) == 1:
                options = [v for v in possible if v > known]
                forced.append((len(options), i, missing[0], known, options))
            else:
                bounds.extend((bound, name) for name in missing)
        if forced:
            _, i, name, known, options = min(forced)
            for value in sorted(options):
                values[name] = value - known
                if not visit(remaining - {i}, available - {value}):
                    return False
            del values[name]
        else:
            upper, name = min(bounds)
            for value in range(1, upper + 1):
                values[name] = value
                if not visit(remaining, available):
                    return False
            del values[name]
        return True

    if visit(set(range(len(rows))), set(totals)) and count:
        return count, {word: sorted(items) for word, items in sorted(evidence.items())}
    return None


def _positions(rows):
    """Within a numeral, zero places disappear but the order of visible places survives."""
    seen = defaultdict(list)
    for row in rows:
        for distance, token in enumerate(reversed(row)):
            seen[token].append(distance)
    return {token: tuple(sorted(offsets)) for token, offsets in seen.items()}


def _shuffled_places(rows, totals, limit):
    """Infer the weights before pairing rows. Never enumerate the n! row orders.

    Every nonzero digit occupies the position just above its visible lower digits.
    The multiset of those positions must match one unused word exactly, even while
    higher digits are unknown. Finally check the entire multiset of ordered rows.
    """
    positions = _positions(rows)
    longest = max(map(len, rows))
    systems = []

    class Truncated(Exception):
        pass

    def step():
        nonlocal limit
        checkpoint()
        limit -= 1
        if limit < 0:
            raise Truncated

    def align(weights):
        targets = [_expansion(weights, t) for t in totals]
        digits = _positions(targets)
        choices = {s: sorted(d for d in digits if digits[d] == pos) for s, pos in positions.items()}
        order = sorted(positions, key=lambda s: (len(choices[s]), -len(positions[s]), s))
        assigned, used = {}, set()

        def visit():
            if len(assigned) == len(order):
                if len(systems) >= 32:
                    raise Truncated
                systems.append((weights, assigned.copy()))
                return
            token = order[len(assigned)]
            for pair in choices[token]:
                if pair in used:
                    continue
                step()
                assigned[token] = pair
                used.add(pair)
                left = Counter(tuple(assigned.get(s) for s in row) for row in rows)
                right = Counter(tuple(p if p in used else None for p in row) for row in targets)
                if left == right:
                    visit()
                used.remove(pair)
                del assigned[token]

        visit()

    def explore(weights, quotients, offsets, remaining):
        for radix in range(2, min(60, max(quotients)+1) + 1):
            step()
            high, lengths, by_digit = [], [], defaultdict(list)
            for n, k in zip(quotients, offsets, strict=True):
                q, d = divmod(n, radix)
                if d:
                    by_digit[d].append(k)
                    k += 1
                if k + bool(q) > longest:
                    break
                high.append(q)
                lengths.append(k)
            else:
                if not by_digit:
                    continue
                needed = Counter(tuple(sorted(v)) for v in by_digit.values())
                if not needed <= remaining:
                    continue
                if not any(high):
                    if needed == remaining:
                        align(weights)
                elif len(weights) <= longest and needed != remaining:
                    explore([*weights, weights[-1] * radix], high, lengths, remaining - needed)

    try:
        explore([1], totals, [0] * len(rows), Counter(positions.values()))
    except Truncated:
        return None
    return systems or None


def mixed_radix(rows, totals, *, limit=12000, shuffled=False):
    """Infer place weights without naming a language or assuming decimal notation.

    Peel off one low digit in every row at a time. A zero consumes no word.
    Repeated chunks must have identical (weight, digit) pairs, and different
    chunks must have different pairs. Only report complete enumerations.
    """
    if (not 3 <= len(rows) == len(totals) <= 16 or len(set(totals)) != len(totals)
            or any(type(t) is not int or not 1 <= t <= 10000 for t in totals)
            or any(not 1 <= len(row) == len(set(row)) <= 6 for row in rows)):
        return None
    if shuffled:
        return _shuffled_places(rows, totals, limit)
    places = max(map(len, rows)) + 1
    count = 0
    systems = []

    def visit(weights, pending, mapping):
        nonlocal count
        checkpoint()
        count += 1
        if count > limit or len(systems) > 32:
            return False
        # Once the multiplier exceeds every remaining value it describes
        # the same highest digit for all larger multipliers.
        top = min(60, max(t for t, _ in pending) + 1)
        for multiplier in range(2, top + 1):
            next_rows, current = [], mapping.copy()
            used = False
            for t, row in pending:
                high, digit = divmod(t, multiplier)
                if digit:
                    pair = weights[-1], digit
                    if current.setdefault(row[-1], pair) != pair:
                        break
                    row = row[:-1]
                    used = True
                if bool(row) != bool(high) or len(row) + len(weights) > places:
                    break
                if high:
                    next_rows.append((high, row))
            else:
                if not used or len(set(current.values())) != len(current):
                    continue
                if next_rows:
                    if not visit([*weights, weights[-1] * multiplier], next_rows, current):
                        return False
                else:
                    systems.append((weights, current))
                    break
        return True

    if visit([1], list(zip(totals, rows, strict=True)), {}) and 0 < len(systems) <= 32:
        return systems
    return None


def _expansion(weights, number):
    result = []
    for weight in reversed(weights):
        digit, number = divmod(number, weight)
        if digit:
            result.append((weight, digit))
    return result


def compose(systems, number):
    """Require the same complete surface form under every surviving place system."""
    if not systems or type(number) is not int or number <= 0:
        return None
    form = None
    for weights, mapping in systems:
        vocab = {value: token for token, value in mapping.items()}
        tokens = tuple(vocab.get(pair) for pair in _expansion(weights, number))
        if not tokens or None in tokens or (form is not None and tokens != form):
            return None
        form = tokens
    return form


def _reconstruct(rows, totals, *, shuffled=False):
    """Withhold multi-part examples and infer their spelling without the omitted row."""
    count = 0
    for i, row in enumerate(rows):
        if len(row) < 2:
            continue
        rest = rows[:i] + rows[i+1:]
        if not set(row).issubset(part for r in rest for part in r):
            continue
        systems = mixed_radix(rest, totals[:i] + totals[i+1:], shuffled=shuffled)
        result = compose(systems, totals[i])
        if result:
            if result != tuple(row):
                return 0
            count += 1
    return count


def _spelling(systems, query, instruction, word, high):
    if re.fullmatch('[1-9][0-9]{0,4}', query) and int(query) <= high:
        if re.fullmatch(r'(?i)(?:spell(?: out)?|write out)(?: (?:in|using) (?:the )?[\w -]{1,52})?'
                        r'|write in words', instruction) and not re.search(r'(?i)\b(?:digits|numerals)\b', instruction):
            if parts := compose(systems, int(query)):
                return (' ' + word + ' ').join(parts)
    elif re.fullmatch(r'(?i)(?:write|convert|transcribe)(?: (?:this|it))? (?:in|to) (?:arabic )?(?:digits|numerals)',
                      instruction):
        parts = tuple(query.split(' ' + word + ' '))
        first = systems[0][1]
        if all(p in first for p in parts):
            total = sum(first[p][0] * first[p][1] for p in parts)
            if total <= high and compose(systems, total) == parts:
                return str(total)
    return None


def _digit_forms(mapping):
    """Report recurring affixes for two or more digits across a pair of places.

    A stem in the multiplier position need not be its independent unit form.
    These observations are for model review only.
    """
    from .analogies import _units

    table = defaultdict(dict)
    for spelling, (place, digit) in mapping.items():
        table[place][digit] = _units(spelling)
    for i, j in combinations(sorted(table), 2):
        shared = sorted(table[i].keys() & table[j].keys())
        if len(shared) < 2:
            continue
        for side in ('suffix', 'prefix'):
            evidence = {}
            for digit in shared:
                x, y = table[i][digit], table[j][digit]
                if side == 'suffix':
                    x, y = x[::-1], y[::-1]
                size = next((k for k, (a, b) in enumerate(zip(x, y)) if a != b), min(len(x), len(y)))
                part = ''.join(reversed(x[:size]) if side == 'suffix' else x[:size]).strip(' -')
                if len(_units(part)) >= 2 and any(c.isalpha() for c in part):
                    evidence[digit] = part
            if len(set(evidence.values())) >= 2:
                yield dict(places=[i, j], edge=side, forms=evidence)


def _unknown_totals(systems, parts, high):
    """Complete a single unknown *digit*. Never reuse an already assigned spelling."""
    first = systems[0][1]
    if len(set(parts)) != len(parts) or sum(p not in first for p in parts) != 1:
        return None
    totals = set()
    for weights, mapping in systems:
        known = sum(mapping[p][0] * mapping[p][1] for p in parts if p in mapping)
        used = set(mapping.values())
        for i, weight in enumerate(weights):
            checkpoint()
            radix = weights[i+1] // weight if i+1 < len(weights) else 60
            for digit in range(1, min(radix, (high-known)//weight + 1)):
                pair = (weight, digit)
                if pair in used:
                    continue
                total = known + weight * digit
                if _expansion(weights, total) == [mapping.get(p, pair) for p in parts]:
                    totals.add(total)
                    if len(totals) > 12:
                        return None
    return sorted(totals) or None


def _places(rows, totals, word, query, instruction, *, shuffled=False):
    if max(map(len, rows)) < 2 or not (systems := mixed_radix(rows, totals, shuffled=shuffled)):
        return None
    common = {k: v for k, v in systems[0][1].items() if all(other[k] == v for _, other in systems)}
    if not common:
        return None
    facts = {'separator': word, 'systems': len(systems),
             'assumption': 'descending nonzero digits, distinct spellings, radices 2 to 60, '
                           'all places used somewhere, at most one place beyond the longest row',
             'shared_weight_and_digit': dict(sorted(common.items())[:16])}
    if len(systems) <= 6:
        facts['weights'] = [weights for weights, _ in systems]
    if forms := list(_digit_forms(common)):
        facts['repeated_digit_forms'] = forms[:2]
    if len(systems) == 1 and re.fullmatch('[1-9][0-9]{0,4}', query) and int(query) <= max(totals):
        facts['query_weight_and_digit'] = _expansion(systems[0][0], int(query))
    if not query.isdecimal() and (possible := _unknown_totals(systems, query.split(' ' + word + ' '), max(totals))):
        facts['possible_query_totals'] = possible
        facts['query_assumption'] = 'exactly one unseen digit, total at most the largest example'
    if shuffled:
        facts['order'] = 'unknown, each given total used once'
        assignments = {tuple(sum(m[p][0] * m[p][1] for p in row) for row in rows) for _, m in systems}
        if len(assignments) != 1:
            return facts
        totals = facts['row_totals'] = list(assignments.pop())
    if candidate := _spelling(systems, query, instruction, word, max(totals)):
        checked = _reconstruct(rows, totals, shuffled=shuffled)
        if checked >= 2:
            facts.update(spelling_check=candidate, reconstructed_rows=checked)
    return facts


def _examples(before):
    lines = [s.strip() for s in before.splitlines() if s.strip()]
    if not 4 <= len(lines) <= 17 or not lines[0].endswith(':'):
        return None
    header, *examples = lines
    if _ARBITRARY.search(header):
        if match := _POWERS.search(header):
            power = 2 if match[1].lower() == 'squares' else 3
            numbers = [x**power for x in range(int(match[2]), int(match[3]) + 1)]
        elif match := _LIST.search(header):
            numbers = list(map(int, re.findall(r'\d+', match[1])))
        else:
            return None
        if len(numbers) == len(examples) and all('|' not in x for x in examples):
            return examples, numbers, True
        return None
    pairs = [tuple(s.strip() for s in line.split('|')) for line in examples]
    if any(len(row) != 2 or not all(row) for row in pairs):
        return None
    for index in (0, 1):
        if all(re.fullmatch('[1-9][0-9]{0,4}', row[index]) for row in pairs):
            return [row[1-index] for row in pairs], [int(row[index]) for row in pairs], False
    return None


def _overlap(phrases, totals):
    """Pair repeated spelling fragments with differences between the given values."""
    from .analogies import _units

    spans = []
    for i, j in combinations(range(len(phrases)), 2):
        checkpoint()
        for edge in ('start', 'end'):
            a, b = _units(phrases[i]), _units(phrases[j])
            if edge == 'end':
                a, b = a[::-1], b[::-1]
            n = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            part = ''.join(a[:n] if edge == 'start' else reversed(a[:n])).strip()
            if len(_units(part)) < 3 or not part[0].isalpha():
                continue
            spans.append({'values': [totals[i], totals[j]], edge: part, 'difference': abs(totals[i] - totals[j])})
    return sorted(spans, key=lambda row: -len(row.get('start') or row['end']))[:6]


def infer(text):
    from .analogies import _END, kind

    if kind(text) != 'numbers':
        return None
    questions = list(_QUERY.finditer(text))
    if len(questions) != 1:
        return None
    q = questions[0]
    if any(s and not _END.search(s) for s in text[q.end():].strip().splitlines()):
        return None
    examples = _examples(text[:q.start()])
    if not examples:
        return None
    phrases, totals, shuffled = examples
    if (len(set(phrases)) != len(phrases) or len(set(totals)) != len(totals)
            or any(len(s) > 120 or not any(c.isalpha() for c in s) or any(c.isdigit() for c in s) for s in phrases)):
        return None
    query = q[1].strip().removesuffix('.')
    counts = Counter(word for s in phrases for word in set(s.split()[1:-1]))
    options, facts = [], {}
    for word in sorted(counts, key=lambda x: (-counts[x], x))[:3]:
        if counts[word] < 2 or any(word == s.split()[0] or word == s.split()[-1] for s in phrases):
            continue
        delimiter = ' ' + word + ' '
        rows = [s.split(delimiter) for s in phrases]
        if any(not part.strip() or word in part.split() for row in rows for part in row):
            continue
        if places := _places(rows, totals, word, query, q[0].partition(':')[0].strip(), shuffled=shuffled):
            facts.setdefault('place_hypotheses', []).append(places)
            if not shuffled:
                continue
        solutions = supports(rows, totals, shuffled=shuffled)
        if not solutions:
            continue
        count, values = solutions
        narrow = {k: v for k, v in values.items() if len(v) <= 5}
        if len(narrow) < 2:
            continue
        item = {'separator': word, 'assignments': count, 'possible_values': narrow}
        parts = query.split(delimiter)
        if (all(len(values.get(s, ())) == 1 for s in parts)
                and all(values[a][0] > values[b][0] for a, b in zip(parts, parts[1:]))):
            item['conditional_sum'] = sum(values[s][0] for s in parts)
        elif not query.isdecimal():
            item['unseen_parts'] = [s for s in parts if s not in values]
        options.append(item)
    if options:
        facts.update(hypotheses=options, assumption='positive integer chunks added in strictly descending order. '
                     'Each given value used once. Check the separator and morphology independently.')
    if not shuffled and (spans := _overlap(phrases, totals)):
        facts['spelling_overlaps'] = spans
    if len(facts.get('place_hypotheses', [])) == 1:
        system, = facts['place_hypotheses']
        # With shuffled examples also require a unique solution of the weaker
        # descending-sums problem. A truncated or conflicting search abstains.
        agreement = (not shuffled and not options or shuffled and len(options) == 1 and
                     options[0]['separator'] == system['separator'] and options[0]['assignments'] == 1)
        if 'spelling_check' in system and agreement:
            facts.update(assumption='The witnessed place and digit spellings combine without inflection.',
                         inductive_prediction=system.pop('spelling_check'),
                         reconstructed_rows=system.pop('reconstructed_rows'))
    if facts:
        return Calculation('numeral patterns', facts)
    return None
