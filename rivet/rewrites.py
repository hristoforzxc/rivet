"""Infer ordered, context-sensitive character replacements from paired strings.

A rule rewrites all matching positions simultaneously. Its two neighbours are read
from the value *before* that rule. A target may be empty (deletion). No insertions,
regular expressions, word-specific conditions or arbitrary code are involved.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product
from math import isfinite, log
from time import monotonic
from typing import NamedTuple


class Rule(NamedTuple):
    source: str
    target: str
    left: str = ''
    right: str = ''


@dataclass(frozen=True)
class Fit:
    rules: tuple[Rule, ...]
    exact: int
    total: int
    limited: bool
    mismatches: tuple[tuple[str, str, str], ...]


def apply(word, rules, groups=None):
    """Apply an inferred program directly, without a training corpus or search index."""
    groups = groups or {}
    for source, target, left, right in rules:
        if source not in word:
            continue
        if not left and not right:
            word = word.replace(source, target)
            continue
        lhs, rhs = groups.get(left, left), groups.get(right, right)
        word = ''.join(target if (c == source and (not left or i and word[i-1] in lhs)
                                  and (not right or i+1 < len(word) and word[i+1] in rhs))
                       else c for i, c in enumerate(word))
    return word


def _validate(pairs, groups):
    unique, alphabet, size = {}, set(), 0
    for index, item in enumerate(pairs):
        if index >= 2048 or not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError('Expected up to 2048 string pairs')
        a, b = item
        if (not isinstance(a, str) or not isinstance(b, str) or not 0 < len(a) <= 48
                or len(b) > len(a) or not (a + b).isprintable()):
            raise ValueError('Expected short strings without insertions or control characters')
        if unique.setdefault(a, b) != b:
            raise ValueError('Different results for the same input')
        alphabet.update(a + b)
        size += len(a)
    if len(unique) < 3 or len(alphabet) > 48 or size > 24000:
        raise ValueError('Need at least 3 distinct inputs, up to 48 symbols and 24000 input characters')
    if not isinstance(groups, dict) or len(groups) > 4:
        raise ValueError('Expected up to four character classes')
    for name, chars in groups.items():
        if (not isinstance(name, str) or not 1 <= len(name) <= 24 or name in alphabet
                or not isinstance(chars, str) or not 1 <= len(chars) <= 128 or not (name+chars).isprintable()):
            raise ValueError('Use distinct class names outside the alphabet and nonempty character lists')
    return tuple(unique.items())


def _align_word(target, costs):
    """Viterbi alignment with d deletions after position i. Return one emission per input."""
    skipped = len(costs) - len(target)
    if not skipped:
        return tuple(target)
    paths = [(0., ())]
    for i, row in enumerate(costs):
        new = []
        for d in range(min(skipped, i + 1) + 1):
            j = i - d
            best = (-float('inf'), ())
            if d < len(paths) and j < len(target):
                score, previous = paths[d]
                best = score + row[target[j]], previous + (target[j],)
            if d:
                score, previous = paths[d-1]
                best = max(best, (score + row[''], previous + ('',)))
            new.append(best)
        paths = new
    return paths[-1][1]


def _align(pairs, groups, checkpoint):
    """Bootstrap position weights on equal-length pairs. Refine with neighbouring symbols."""
    symbols = {''} | {c for _, b in pairs for c in b}
    counts = defaultdict(Counter)
    for a, b in pairs:
        if len(a) == len(b):
            for x, t in zip(a, b):
                counts[x, '', ''][t] += 1
    if all(len(a) == len(b) for a, b in pairs):
        return {a: tuple(b) for a, b in pairs}

    def contexts(c):
        return ('', *(g for g, chars in sorted(groups.items()) if c in chars), c) if c else ('',)

    previous = {}
    for iteration in range(3):
        aligned, cache, observed = {}, {}, defaultdict(Counter)
        for a, b in pairs:
            checkpoint()
            positions = []
            for i, x in enumerate(a):
                key = x, a[i-1] if i else '', a[i+1:i+2]
                if key not in cache:
                    keys = [(x, l, r) for l, r in product(contexts(key[1]), contexts(key[2]))]
                    base = counts[keys[0]]
                    total = sum(base.values()) + 3
                    # Identity and deletion remain plausible without an aligned example.
                    prob = {t: (base[t] + (.5 if t == x or not t else .035)) / total for t in symbols}
                    if iteration:
                        for ctx in keys[1:]:
                            counter = counts[ctx]
                            n = sum(counter.values())
                            if n >= 2:
                                prior = 12 if ctx[1] and ctx[2] else 30
                                prob = {t: (counter[t] + prior*p) / (prior+n) for t, p in prob.items()}
                    cache[key] = (keys, {t: log(p) for t, p in prob.items()})
                positions.append(cache[key])
            aligned[a] = _align_word(b, [cost for _, cost in positions])
            for (keys, _), t in zip(positions, aligned[a], strict=True):
                for key in keys:
                    observed[key][t] += 1
        if aligned == previous:
            break
        counts, previous = observed, aligned
    return aligned


class _Corpus:
    """A bit per input position. A permanently empty bit separates neighbouring words.

    A deleted character occupies the '' mask, so contexts skip it. Matching, updating
    and counting a candidate rule across thousands of characters uses integer ops.
    """

    def __init__(self, pairs, aligned, groups):
        self.words = []
        source, goal = defaultdict(int), defaultdict(int)
        position = 1
        for a, _ in pairs:
            self.words.append((position, len(a)))
            for x, t in zip(a, aligned[a], strict=True):
                source[x] |= 1 << position
                goal[t] |= 1 << position
                position += 1
            position += 1
        self.symbols = sorted(set(source) | set(goal) | {''})
        self.targets = sorted(goal)
        self.full = sum(source.values())
        self.goal = {x: goal[x] for x in self.symbols}
        self.initial = {x: source[x] for x in self.symbols}
        self.groups = sorted(groups)
        self.classes = {x: tuple(k for k in self.groups if x and x in groups[k]) for x in self.symbols}
        for key, chars in groups.items():
            self.initial[key] = sum(source[c] for c in set(chars))

    def errors(self, state):
        return self.full ^ sum(self.goal[t] & state[t] for t in self.targets)

    def split(self, state):
        table = [''] * self.full.bit_length()
        for x in self.symbols[1:]:
            bits = state[x]
            while bits:
                i = bits.bit_length() - 1
                table[i] = x
                bits ^= 1 << i
        return [table[s:s+n] for s, n in self.words]

    @staticmethod
    def shift(state, key, left):
        bits = state[key] << 1 if left else state[key] >> 1
        while deleted := bits & state['']:
            bits ^= deleted
            bits |= deleted << 1 if left else deleted >> 1
        return bits

    def match(self, state, rule):
        mask = state[rule.source]
        if mask and rule.left:
            mask &= self.shift(state, rule.left, True)
        if mask and rule.right:
            mask &= self.shift(state, rule.right, False)
        return mask

    def change(self, state, rule, mask):
        updated = state.copy()
        updated[rule.source] ^= mask
        updated[rule.target] |= mask
        for group in self.classes[rule.source]:
            updated[group] ^= mask
        for group in self.classes[rule.target]:
            updated[group] |= mask
        return updated

    def replay(self, rules, state=None):
        if state is None:
            state = self.initial
        for rule in rules:
            if mask := self.match(state, rule):
                state = self.change(state, rule, mask)
        return state

    def prefixes(self, rules):
        states = [self.initial]
        for rule in rules:
            states.append(self.replay([rule], states[-1]))
        return states

    def conditions(self, state, errors, literal=False, *, bilateral=False):
        labels = self.groups + (self.symbols[1:] if literal else [])
        labels = [key for key in labels if state[key]]
        left = [('', self.full)] + [(key, self.shift(state, key, True)) for key in labels]
        right = [('', self.full)] + [(key, self.shift(state, key, False)) for key in labels]
        for x in self.symbols[1:]:
            if not state[x] & errors:
                continue
            seen = set()
            for l, lhs in left:
                positions = state[x] & lhs
                if not positions & errors:
                    continue
                for r, rhs in right:
                    if not bilateral and l and r and (l not in self.groups or r not in self.groups):
                        continue
                    mask = positions & rhs
                    if mask & errors and mask not in seen:
                        seen.add(mask)
                        yield x, l, r, mask

    def complexity(self, rule):
        return 1 + sum(.45 if c in self.groups else 1.3 for c in (rule.left, rule.right) if c)



class _Expired(Exception):
    """Stop searching and retain the best complete program already evaluated."""


class _Search:
    def __init__(self, pairs, groups, seconds, cancelled):
        self.pairs = pairs
        self.groups = groups
        self.until = monotonic() + seconds
        self.cancelled = cancelled
        self.steps = 0
        self.best = ()
        self.score = (sum(a != b for a, b in pairs), float('inf'), 0)

    def checkpoint(self, force=False):
        self.steps += 1
        if (force or not self.steps % 16) and (monotonic() >= self.until or
                                               self.cancelled is not None and self.cancelled()):
            raise _Expired

    def remember(self, rules):
        corpus = self.corpus
        state = corpus.replay(rules)
        errors = corpus.errors(state)
        # Count whole strings, even if the initial alignment chose the wrong deletion.
        mismatches = sum(bool(errors & (((1 << n) - 1) << s)) for s, n in corpus.words)
        if errors and state[''] != corpus.goal['']:
            mismatches = sum(''.join(row) != b for row, (_, b) in zip(corpus.split(state), self.pairs))
        value = mismatches, errors.bit_count(), len(rules)
        if value < self.score and len(rules) <= 64:
            self.best, self.score = tuple(rules), value
        self.checkpoint(True)
        return state, errors

    def greedy(self):
        corpus = self.corpus
        state, rules = corpus.initial, []
        for _ in range(64):
            self.checkpoint(True)
            errors = corpus.errors(state)
            if not errors:
                break
            dirty = {x: (state[x] & errors).bit_count() for x in corpus.symbols}
            options = []
            for x, l, r, mask in corpus.conditions(state, errors, literal=not self.groups):
                self.checkpoint()
                n = mask.bit_count()
                if n < 3:
                    continue
                hits, t = max(((mask & corpus.goal[t]).bit_count(), t) for t in corpus.targets)
                if t == x or hits < .59*n:
                    continue
                rule = Rule(x, t, l, r)
                # Do not merge two symbols too soon. Later rules may still need
                # to tell them apart. Keep boundaries intact while possible.
                before = max((state[x] & corpus.goal[y]).bit_count() for y in corpus.targets)
                after = max(((state[x] ^ mask) & corpus.goal[y]).bit_count() for y in corpus.targets)
                split = hits + after - before
                debt = min(dirty[t], hits)*2.8 if t else 0
                gain = hits + 1.2*split - 1.9*(n-hits) - debt - 1.2*corpus.complexity(rule)
                if not t:
                    gain *= .22
                if corpus.classes[x] != corpus.classes[t]:
                    gain *= .4
                if n != hits:
                    gain *= .25
                if gain > 0:
                    options.append((gain, rule, mask))
            if not options:
                break
            _, rule, mask = max(options)
            state = corpus.change(state, rule, mask)
            rules.append(rule)
            if len(rules) % 8 == 0:
                self.remember(rules)
        self.remember(rules)
        return rules

    def insert(self, rules, errors, *, literal=False, minimum=3, penalty=1., bilateral=False):
        """A replacement can become useful only after a particular earlier change."""
        c = self.corpus
        states = c.prefixes(rules)
        before = errors.bit_count()
        best, score = None, 0
        seen, blocked = set(), set()
        for i in range(len(rules), -1, -1):
            self.checkpoint()
            state = states[i]
            active = {t: c.goal[t] & errors for t in c.targets if t not in blocked and c.goal[t] & errors}
            for x, l, r, mask in c.conditions(state, errors, literal, bilateral=bilateral):
                self.checkpoint()
                todo = mask & errors
                if todo.bit_count() < minimum:
                    continue
                if mask.bit_count() > 25 and todo.bit_count() - (mask & ~errors).bit_count() < minimum:
                    continue
                hits, t = max((((todo & m).bit_count(), t) for t, m in active.items() if x != t),
                              default=(0, None))
                if hits < minimum:
                    continue
                rule = Rule(x, t, l, r)
                if i and not bilateral and (rule, mask) in seen:
                    continue
                if not bilateral:
                    seen.add((rule, mask))
                result = c.replay(rules[i:], c.change(state, rule, mask))
                gain = before - c.errors(result).bit_count() - penalty*c.complexity(rule)
                if gain > score:
                    best, score = rules[:i] + [rule] + rules[i:], gain
            if i and not rules[i-1].left and not rules[i-1].right:
                blocked.add(rules[i-1].source)
        return best

    def prune(self, rules):
        c = self.corpus
        previous = c.errors(c.replay(rules)).bit_count()
        changed = True
        while changed:
            changed = False
            for i in range(len(rules)-1, -1, -1):
                self.checkpoint()
                shorter = rules[:i] + rules[i+1:]
                score = c.errors(c.replay(shorter)).bit_count()
                if score <= previous:
                    rules, previous, changed = shorter, score, True
        return rules

    def move(self, rules):
        """Move a rule across its neighbours only for a net improvement after replay."""
        c = self.corpus
        before = c.errors(c.replay(rules)).bit_count()
        for i in range(len(rules)-1, -1, -1):
            if not before:
                break
            q = rules[i]
            without = rules[:i] + rules[i+1:]
            best = before, i
            for j, state in enumerate(c.prefixes(without)):
                self.checkpoint()
                if j != i and (mask := c.match(state, q)):
                    result = c.replay(without[j:], c.change(state, q, mask))
                    value = c.errors(result).bit_count()
                    if value < best[0]:
                        best = value, j
            if best[0] < before:
                before, j = best
                rules = without[:j] + [q] + without[j:]
        return rules

    def exceptions(self, rules, errors):
        """Protect a contextual exception through a later unconditional replacement.

        Only use a temporary symbol already in the alphabet and unused in the
        current state or subsequent program. Restore it before producing output.
        """
        c = self.corpus
        states = c.prefixes(rules)
        active = {t: c.goal[t] & errors for t in c.targets if c.goal[t] & errors}
        best, score = None, 0
        seen, reserved = set(), set()
        for i in range(len(rules), -1, -1):
            self.checkpoint()
            state = states[i]
            free = [k for k in c.symbols[1:] if not state[k] and k not in reserved]
            for x, l, r, mask in c.conditions(state, errors):
                self.checkpoint()
                if (mask & errors).bit_count() < max(score, 2):
                    continue
                for t, wanted in active.items():
                    hits = (mask & wanted).bit_count()
                    if hits < 2:
                        continue
                    rule = Rule(x, t, l, r)
                    penalty = c.complexity(rule)*.55
                    potential = hits - (mask & ~errors & ~c.goal[t]).bit_count()
                    if potential - penalty < score or (rule, mask) in seen:
                        continue
                    seen.add((rule, mask))
                    if x != t:
                        result = c.replay(rules[i:], c.change(state, rule, mask))
                        gain = errors.bit_count() - c.errors(result).bit_count() - penalty
                        if gain > score:
                            best, score = rules[:i] + [rule] + rules[i:], gain
                    for membership in dict.fromkeys((c.classes[x], c.classes[t])):
                        symbol = next((k for k in free if c.classes[k] == membership and k != t), None)
                        if not symbol:
                            continue
                        first, last = Rule(x, symbol, l, r), Rule(symbol, t)
                        result = c.replay(rules[i:] + [last], c.change(state, first, mask))
                        gain = errors.bit_count() - c.errors(result).bit_count() - penalty - .55
                        if gain > score:
                            best, score = rules[:i] + [first] + rules[i:] + [last], gain
            if i:
                reserved.update(rules[i-1])
        return best


    def rebuild(self, rules, errors):
        """Reconsider both branches of a decision when moving just one cannot help."""
        c = self.corpus
        best, score = None, 0
        states = c.prefixes(rules)
        for i, first in enumerate(rules):
            self.checkpoint()
            state = states[i]
            todo = state[first.source] & errors
            if todo.bit_count() < 2:
                continue
            masks = {}
            for left, right in product([''] + c.groups, repeat=2):
                mask = c.match(state, Rule(first.source, '', left, right))
                if mask:
                    masks.setdefault(mask, (left, right))
            for j in range(i+1, len(rules)):
                second = rules[j]
                if second.source != first.source or second.target == first.target:
                    continue
                middle, tail = rules[i+1:j], rules[j+1:]
                later = c.replay(middle, state)
                places = [(state, rules[:i], middle + tail), (later, rules[:i] + middle, tail)]
                for prefix, past, remaining in places:
                    for x, y in ((first.target, second.target), (second.target, first.target)):
                        for a, b in product(masks, repeat=2):
                            self.checkpoint()
                            if not b & ~a or not todo & (a | b):
                                continue
                            pair = [Rule(first.source, x, *masks[a]), Rule(first.source, y, *masks[b])]
                            result = c.replay(remaining, c.replay(pair, prefix))
                            gain = errors.bit_count() - c.errors(result).bit_count()
                            if gain > score:
                                best, score = past + pair + remaining, gain
        return best

    def improve(self, rules):
        for iteration in range(30):
            if iteration % 5 == 0:
                rules = self.prune(self.move(rules))
            _, errors = self.remember(rules)
            if not errors or len(rules) >= 64:
                break
            revised = self.insert(rules, errors)
            if revised is None:
                updated = self.prune(self.move(rules))
                if updated != rules:
                    rules = updated
                    continue
                revised = (self.exceptions(rules, errors) or self.rebuild(rules, errors)
                           or self.insert(rules, errors, literal=True, minimum=2))
            if not revised or len(revised) > 64:
                break
            rules = revised
        return self.prune(rules)

    def merge(self, rules):
        """Prefer one shared intermediate symbol over duplicate branches."""
        c = self.corpus
        while True:
            score = c.errors(c.replay(rules)).bit_count(), len(rules)
            best = None
            common = defaultdict(set)
            for rule in rules:
                common[rule.source].add(rule[1:])
            for x, t in product(sorted(common), repeat=2):
                self.checkpoint()
                if x == t or not common[x] & common[t] or c.classes[x] != c.classes[t]:
                    continue
                if not c.initial[x] or not c.initial[t]:
                    continue
                candidate = [Rule(x, t)] + rules
                if c.errors(c.replay(candidate)).bit_count() > score[0]:
                    continue
                candidate = self.prune(candidate)
                value = c.errors(c.replay(candidate)).bit_count(), len(candidate)
                if value < score and len(candidate) <= 64:
                    best, score = candidate, value
            if best is None:
                return rules
            self.remember(best)
            rules = best

    def adjust(self, rules):
        c = self.corpus
        for _ in range(6):
            _, errors = self.remember(rules)
            if not errors:
                break
            score, best = errors.bit_count(), None
            for i, rule in enumerate(rules):
                if not errors & c.initial[rule.source] or not (rule.left or rule.right):
                    continue
                partial = rules[:i] + rules[i+1:]
                for j, state in enumerate(c.prefixes(partial)):
                    self.checkpoint()
                    if not state[rule.source] & errors:
                        continue
                    for l, r in product([''] + c.groups, repeat=2):
                        self.checkpoint()
                        candidate = Rule(rule.source, rule.target, l, r)
                        mask = c.match(state, candidate)
                        if mask.bit_count() < 2:
                            continue
                        result = c.replay(partial[j:], c.change(state, candidate, mask))
                        value = c.errors(result).bit_count()
                        if value < score:
                            best, score = partial[:j] + [candidate] + partial[j:], value
            if best is None and len(rules) < 64:
                best = self.insert(rules, errors, literal=True, minimum=2, penalty=.75)
            if not best:
                break
            rules = best
        return rules

    def refine_gaps(self, rules):
        """Revisit deletions using observed word lengths, independent of assumed gaps."""
        c = self.corpus
        def loss(state):
            missing = state['']
            return sum(abs((missing >> start & ((1 << n) - 1)).bit_count() - (n - len(target)))
                       for (start, n), (_, target) in zip(c.words, self.pairs))

        previous = loss(c.replay(rules))
        if not previous:
            return rules
        for i in range(len(rules)-1, -1, -1):
            self.checkpoint()
            if rules[i].target:
                continue
            candidate = rules[:i] + rules[i+1:]
            value = loss(c.replay(candidate))
            if value < previous:
                previous, rules = value, candidate
        return rules

    def refine_context(self, rules):
        """Test specific neighbours after trying simpler, broadly supported rules.

        A literal on both sides can be quite rare. A candidate must apply to at
        least two positions and reduce alignment errors after the entire suffix.
        First reconsider over-broad substitutions, then add missing interactions.
        """
        c = self.corpus
        for _ in range(8):
            _, errors = self.remember(rules)
            if not errors:
                break
            best, loss = None, errors.bit_count()
            for i, state in enumerate(c.prefixes(rules)[:-1]):
                old = rules[i]
                if not state[old.source] & errors:
                    continue
                mask = c.match(state, old)
                for x, l, r, changed in c.conditions(state, state[old.source], True, bilateral=True):
                    self.checkpoint()
                    if x != old.source or not (changed ^ mask) & errors or changed.bit_count() < 2:
                        continue
                    replacement = Rule(x, old.target, l, r)
                    result = c.replay(rules[i+1:], c.change(state, replacement, changed))
                    value = c.errors(result).bit_count()
                    if value < loss:
                        best, loss = rules[:i] + [replacement] + rules[i+1:], value
            if best is None and len(rules) < 64:
                best = self.insert(rules, errors, literal=True, minimum=2, penalty=.5, bilateral=True)
            if not best:
                break
            rules = self.prune(self.move(best))
        return rules

    def run(self):
        self.checkpoint(True)
        aligned = _align(self.pairs, self.groups, self.checkpoint)
        self.corpus = c = _Corpus(self.pairs, aligned, self.groups)
        rules = self.improve(self.greedy())
        rules = self.refine_gaps(rules)
        state, errors = self.remember(rules)
        if errors and state[''] != c.goal['']:
            # Ambiguous gaps are common. A program that already predicts the
            # right length supplies a second alignment without changing labels.
            for (a, b), line in zip(self.pairs, c.split(state)):
                if len(b) == len(''.join(line)):
                    values = iter(b)
                    aligned[a] = tuple(next(values) if t else '' for t in line)
            self.corpus = _Corpus(self.pairs, aligned, self.groups)
            rules = self.improve(rules)
        rules = self.merge(rules)
        rules = self.adjust(rules)
        rules = self.refine_context(rules)
        self.remember(self.prune(rules))


def learn(pairs, groups=None, *, seconds=12., cancelled=None):
    """Learn from unique labelled pairs only. A partial program never implies full fit.

    The environment may stop the search early. The final count is always recomputed
    on ordinary strings, independently of the alignment and the bit-parallel search.
    """
    if type(seconds) not in (int, float) or not isfinite(seconds) or not 0 < seconds <= 120:
        raise ValueError('Expected a positive search budget of at most 120 seconds')
    if groups is None:
        groups = {}
    pairs = _validate(pairs, groups)
    search = _Search(pairs, groups.copy(), seconds, cancelled)
    limited = False
    try:
        search.run()
    except _Expired:
        limited = True
    mismatches = []
    for source, target in pairs:
        actual = apply(source, search.best, groups)
        if actual != target:
            mismatches.append((source, target, actual))
    return Fit(search.best, len(pairs) - len(mismatches), len(pairs), limited, tuple(mismatches[:6]))
