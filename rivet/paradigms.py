"""Infer a limited spelling rule and test it on withheld examples from the same table."""

from __future__ import annotations

from collections import defaultdict
import unicodedata

from .analogies import _units
from .calculation import checkpoint


def _word(value):
    return (1 <= len(value) <= 64 and value[0].isalpha() and
            all(c.isalpha() or unicodedata.category(c).startswith('M') or c in "’ʼ'-" for c in value))


def _frames(left, right):
    """Enumerate bounded replacements at both ends around a verbatim stem."""
    result = set()
    for i in range(min(7, len(left) - 1)):
        for j in range(max(i + 2, len(left) - 6), len(left) + 1):
            size = j - i
            for k in range(max(0, len(right) - size - 8), min(8, len(right) - size) + 1):
                if left[i:j] == right[k:k+size]:
                    result.add((left[:i], left[j:], right[:k], right[k+size:]))
    return result


def _wrap(word, rule):
    before, after, first, last = rule
    end = len(word) - len(after)
    if end < len(before)+2 or word[:len(before)] != before or word[end:] != after:
        return None
    return first + word[len(before):end] + last


def _boundaries(pairs, query):
    """Every surviving frame must cover the new word. Do not choose the most permissive one."""
    rules = _frames(*min(pairs, key=lambda row: len(row[0])))
    for left, right in pairs:
        checkpoint()
        rules = {rule for rule in rules if _wrap(left, rule) == right}
        if not rules:
            return None
    results = {_wrap(query, rule) for rule in rules}
    if len(results) == 1:
        return results.pop()
    return None


def _changes(left, right):
    """Letters whose single occurrence could account for the entire edit, including insertions."""
    if not -1 <= len(right) - len(left) <= 2:
        return {}
    result = {}
    for i, letter in enumerate(left):
        j = i + 1 + len(right) - len(left)
        if left[:i] == right[:i] and left[i+1:] == right[j:] and left.count(letter) == 1:
            result[letter] = right[i:j]
    return result


def _site(pairs, query):
    """One source letter varies with either adjacent letter. Evidence is counted by distinct words."""
    sites = set(query)
    observations = []
    for left, right in pairs:
        checkpoint()
        if left != right:
            changes = _changes(left, right)
            sites.intersection_update(changes)
            if not sites:
                return None
        else:
            changes = None
        observations.append((left, changes))
    if len(sites) != 1:
        return None
    site, = sites
    if query.count(site) != 1:
        return None
    models = [defaultdict(list), defaultdict(list)]
    for left, changes in observations:
        if site not in left:
            continue
        if left.count(site) != 1:
            return None
        index = left.index(site)
        replacement = (site,) if changes is None else changes[site]
        models[0][left[index-1] if index else None].append(replacement)
        models[1][left[index+1:index+2]].append(replacement)
    i = query.index(site)
    guesses = defaultdict(set)
    for model, key in zip(models, (query[i-1] if i else None, query[i+1:i+2]), strict=True):
        if any(len(set(group)) != 1 for group in model.values()):
            continue
        # Prefer a direction with more independent witnesses for the same
        # contexts. One-off contexts can always fit a table by memorization.
        repeated = sum(len(group) for group in model.values() if len(group) > 1)
        if repeated < 3:
            continue
        result = None if len(model.get(key, ())) < 2 else query[:i] + model[key][0] + query[i+1:]
        guesses[repeated].add(result)
    best = guesses[max(guesses)] if guesses else set()
    return best.pop() if len(best) == 1 else None


def _contexts(word):
    """Predicates are evaluated on the source. Concurrent edits cannot feed one another."""
    vowels = tuple(unicodedata.normalize('NFD', c)[0].casefold() in 'aeiouıəɛɔʊɪɨ' for c in word)
    for i in range(len(word)):
        yield frozenset({('previous', word[i-1] if i else ''),
                         ('next', word[i+1] if i+1 < len(word) else ''),
                         ('vowel before', any(vowels[:i])), ('vowel after', any(vowels[i+1:])),
                         *(('before', c) for c in word[:i]), *(('after', c) for c in word[i+1:])})


def _classify(letter, observations, context):
    """Find single tests separating each output, with the original letter as the default."""
    if not observations:
        return None
    if len(observations) == 1:
        result, = observations
    else:
        candidates = set()
        for replacement, positive in observations.items():
            if replacement == letter:
                continue
            # Do not pick an arbitrary rule on a tie. A context observed in
            # every positive and no negative has to agree with all its peers.
            negative = [c for other, group in observations.items() if other != replacement for _, c in group]
            yes = [c for _, c in positive]
            include = frozenset.intersection(*yes) - frozenset.union(*negative)
            exclude = frozenset.intersection(*negative) - frozenset.union(*yes)
            votes = {key in context for key in include} | {key not in context for key in exclude}
            if len(votes) != 1:
                return None
            if True in votes:
                candidates.add(replacement)
        if len(candidates) > 1:
            return None
        result = next(iter(candidates), letter)
    if result in observations and len({row for row, _ in observations[result]}) >= 2:
        return result
    return None


def _parallel(pairs, query):
    """Learn several length-preserving changes, conditioning each on either side of its site."""
    if len(pairs) < 6 or any(len(a) != len(b) for a, b in pairs):
        return None
    changed = {a for left, right in pairs for a, b in zip(left, right) if a != b}
    if len(changed) < 2 or not changed.intersection(query):
        return None
    sites = defaultdict(lambda: defaultdict(list))
    for i, (left, right) in enumerate(pairs):
        checkpoint()
        for a, b, conditions in zip(left, right, _contexts(left), strict=True):
            if a in query:
                sites[a][b].append((i, conditions))
    output = []
    for letter, context in zip(query, _contexts(query), strict=True):
        checkpoint()
        if not (replacement := _classify(letter, sites[letter], context)):
            return None
        output.append(replacement)
    return tuple(output)


def infer(examples, word):
    """A conditional prediction requires consensus and at least three correct held-out reconstructions."""
    if (not 4 <= len(examples) <= 48 or not _word(word) or any(not _word(a) or not _word(b) for a, b in examples)
            or len(dict(examples)) != len(examples) or word in dict(examples) or all(a == b for a, b in examples)):
        return None
    pairs = tuple(sorted((_units(a), _units(b)) for a, b in examples))
    query = _units(word)
    accepted, checked = {}, []
    for name, transform in (('affixes', _boundaries), ('adjacent letter', _site),
                            ('parallel substitutions', _parallel)):
        if not (answer := transform(pairs, query)):
            continue
        hits = 0
        for i, (left, right) in enumerate(pairs):
            checkpoint()
            held = transform(pairs[:i]+pairs[i+1:], left)
            if held is None:
                continue
            if held != right:
                return None
            hits += 1
        if hits < 3:
            continue
        accepted[name] = ''.join(answer)
        checked.append(hits)
    if len(set(accepted.values())) != 1:
        return None
    result = next(iter(accepted.values()))
    if not _word(result):
        return None
    return {'inductive_prediction': result, 'reconstructed_rows': min(checked), 'training_rows': len(examples),
            'assumption': 'The same spelling rule applies to the new form. Models: ' + ', '.join(accepted)}
