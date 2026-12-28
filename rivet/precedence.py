"""Infer a partial order from examples and test sequences against its transitive closure."""

from collections import Counter
from functools import cache
from itertools import combinations
import re

from .calculation import Calculation, checkpoint


class Order:
    def __init__(self, rows):
        graph = {}
        for row in rows:
            if len(row)>64 or len(set(row))!=len(row):
                raise ValueError('Invalid strict order')
            for element in row:
                graph.setdefault(element, set())
            if len(graph)>64:
                raise ValueError('Too many elements')
            for a,b in zip(row,row[1:]):
                graph[a].add(b)
        for bridge in graph:
            for source in graph:
                if bridge in graph[source]:
                    graph[source].update(graph[bridge])
        if any(key in row for key,row in graph.items()):
            raise ValueError('Cyclic ordering')
        self.later = graph

    def evidence(self, row):
        if len(row)>64 or len(set(row))!=len(row):
            raise ValueError('Not a strict ordering')
        unresolved = []
        for a, b in combinations(row, 2):
            if a in self.later.get(b, ()):
                return (b, a), []
            if b not in self.later.get(a, ()):
                unresolved.append((a,b))
        return None, unresolved

    def extensions(self, *, elements=(), require=()):
        """Count consistent total orders, optionally imposing another subsequence.

        Prefixes with the same set of elements have the same available suffixes.
        This visits at most 2**n states, including on an entirely unconstrained set.
        """
        require = tuple(require)
        universe = dict.fromkeys((*self.later, *elements, *require))
        if len(universe) > 12 or len(set(require)) != len(require):
            raise ValueError('Cannot count this order')
        bits = {x: 1 << i for i, x in enumerate(universe)}
        before = dict.fromkeys(universe, 0)
        for earlier, row in self.later.items():
            for later in row:
                before[later] |= bits[earlier]
        for earlier, later in zip(require, require[1:]):
            before[later] |= bits[earlier]
        conditions = [(bits[x], before[x]) for x in universe]

        @cache
        def count(left):
            if not left:
                return 1
            checkpoint()
            return sum(count(left ^ bit) for bit, need in conditions if bit & left and not need & left)

        return count((1 << len(bits)) - 1)

    def answer_counts(self, orders, *, limit=256):
        """Count joint answer sets, retaining correlations among the proposed orders."""
        elements = set(self.later).union(*orders.values())
        if any(len(set(row)) != len(row) for row in orders.values()):
            raise ValueError('Repeated element in a candidate order')
        total = self.extensions(elements=elements)
        if total > limit:
            return None
        before = {x: {y for y in elements if x in self.later.get(y, ())} for x in elements}
        counts = Counter()
        position = {}

        def visit():
            checkpoint()
            if len(position) == len(elements):
                hits = tuple(label for label, row in orders.items()
                             if all(position[a] < position[b] for a, b in zip(row, row[1:])))
                counts[hits] += 1
                return
            for x in before:
                if x not in position and before[x].issubset(position):
                    position[x] = len(position)
                    visit()
                    del position[x]

        visit()
        if counts.total() != total:
            raise ValueError('Inconsistent order counts')
        return counts


_CLASSES = {
    'opinion': 'awful bad beautiful boring clever dreadful elegant excellent fantastic funny good great horrible ugly '
               'lovely mysterious nice obnoxious repulsive ridiculous silly strange terrible wonderful',
    'size': 'big enormous gigantic huge large little massive medium medium-size midsize normal-size small tiny tall short',
    'age': 'ancient archaic brand-new modern new old old-fashioned young recent elderly antique',
    'shape': 'circular cubic curved flat oval pointed prismlike pyramidal rectangular round spherical square triangular',
    'color': 'aqua beige black blue brown crimson cyan gold gray grey green indigo magenta maroon navy orange pink '
             'purple red silver teal turquoise violet white yellow',
    'origin': 'american australian bangladeshi brazilian british canadian chinese congolese dutch egyptian english '
              'ethiopian filipino french german greek indian indonesian iranian italian japanese korean mexican '
              'nigerian pakistani polish portuguese russian spanish swedish thai turkish vietnamese',
    'material': 'aluminum brass cardboard ceramic cloth concrete cotton fiberglass glass gold-plated iron leather '
                'metal paper plastic rubber silk steel stone wood wooden wool woolen',
    'purpose': 'cooking drinking driving eating exercise hiking riding running sleeping smoking snorkeling '
               'swimming typing walking whittling writing',
}
_CATEGORY = {word: kind for kind, words in _CLASSES.items() for word in words.split()}


def _phrase(text):
    words = text.lower().strip().removesuffix('.').split()
    n = 2 if ' '.join(words[-2:]) in {'car key', 'fire extinguisher', 'flower pot', 'trash can'} else 1
    if len(words) <= n or len(words)>12:
        raise ValueError('Expected adjectives and a noun')
    if not all(w in _CATEGORY for w in words[:-n]):
        raise ValueError('Unknown adjective category')
    return tuple(_CATEGORY[word] for word in words[:-n])


def adjectives(text):
    if 'adjective order' not in text or 'correct adjective order:' not in text:
        return None
    if text.count('correct adjective order:') != 1:
        return None
    tail = text.partition('correct adjective order:')[2]
    examples, sep, query = tail.strip().partition('\n')
    if not sep or 'correct adjective order' not in query or 'incorrect' in query:
        return None
    entries = re.split(r'\((\d{1,4})\)\s+', examples)
    if entries[0] or not 2 <= len(entries)//2 <= 512 or [int(i) for i in entries[1::2]] != list(range(1,len(entries)//2+1)):
        return None
    evidence = Order([_phrase(t) for t in entries[2::2]])
    choices = re.findall(r'(?m)^\(([A-Z])\) (.+)$', query)
    if not 2 <= len(choices) == len(dict(choices)) <= 26:
        return None
    yes, uncertain, ruled_out, fallback = [], {}, {}, None
    orders = {}
    for key, phrase in choices:
        if phrase.lower().removesuffix('.') == 'none of the above':
            if fallback:
                return None
            fallback = key
            continue
        orders[key] = _phrase(phrase)
        contradiction, free = evidence.evidence(orders[key])
        if contradiction:
            ruled_out[key] = contradiction
        elif free:
            uncertain[key] = len(free)
        else:
            yes.append(key)
    facts = {'examples': len(entries)//2, 'entailed': yes, 'unresolved_pairs_per_choice': uncertain,
             'violated_precedence': ruled_out}
    if uncertain:
        categories = set().union(*orders.values())
        facts['compatible_total_orders'] = evidence.extensions(elements=categories)
        facts['orders_allowing_each_uncertain_choice'] = {
            label: evidence.extensions(elements=categories, require=orders[label]) for label in uncertain}
    value = None
    if 'concatenation' in query:
        # Only the transitive closure can prove an order. A possible but
        # unproved choice is never grounds to select "none of the above".
        if yes and (not uncertain or re.search(r'\b(?:guaranteed|entailed|necessarily|provably)\b', query)):
            value = ''.join(yes)
        elif not yes and not uncertain:
            value = fallback
        elif yes:
            facts['supported_concatenation'] = ''.join(yes)
            facts['scope'] = 'only choices guaranteed by the examples, other choices remain possible'
        if uncertain and value is None and (counts := evidence.answer_counts(orders)):
            # A uniform weighting is an assumption, never a proof. Include the
            # counts without turning a likely completion into a local answer.
            if len(counts) <= 12:
                facts['total_orders_by_answer_set'] = {
                    ''.join(labels) or fallback or '(empty)': counts[labels] for labels in sorted(counts)}
                facts['interpretation'] = ('Each compatible total order counted once. Prefer entailed choices '
                                           'when asked what follows. A possible order alone is not proof.')
    return Calculation('inferred adjective category precedence', facts, value)
