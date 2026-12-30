"""Finite-domain search with extensional constraints and permutation groups."""

from collections import deque
from itertools import product
from time import monotonic

from .calculation import checkpoint


def truth_masks(variables):
    """Return one mask per proposition, with one bit per truth assignment."""
    if len(variables) > 14 or len(set(variables)) != len(variables):
        raise ValueError('Invalid set of independent variables')
    full = (1 << (1 << len(variables))) - 1
    masks = {}
    for i, variable in enumerate(variables):
        # Block i alternates between 2**i zeros and 2**i ones, starting at bit zero.
        width = 1 << i
        masks[variable] = (full // ((1 << width) + 1)) << width
    return full, masks


def _bits(mask):
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit


def _permutation(masks):
    """Retain precisely the edges present in at least one perfect matching."""
    layers = [{0}]
    for mask in masks:
        following = {used | bit for used in layers[-1] for bit in _bits(mask & ~used)}
        if not following:
            return [0]*len(masks)
        layers.append(following)
    good = layers[-1]
    support = [0]*len(masks)
    for pos in reversed(range(len(masks))):
        previous = set()
        for used in layers[pos]:
            for bit in _bits(masks[pos] & ~used):
                if used | bit in good:
                    support[pos] |= bit
                    previous.add(used)
        good = previous
    return support


class Domains:
    """One bit per possible value. Missing proof within the budget is an inconclusive search."""

    def __init__(self, size, *, seconds=0.65, nodes=2000):
        if not 2 <= size <= 9:
            raise ValueError('Expected 2–9 possible values')
        self.size = size
        self.end = monotonic() + seconds
        self.remaining = nodes
        self.variables = {}
        self.initial = []
        self.uses = []
        self.rules = []
        self.memo = {}

    def var(self, name):
        if name not in self.variables:
            if len(self.initial) >= 320:
                raise ValueError('Variable limit')
            self.variables[name] = len(self.initial)
            self.initial.append((1 << self.size)-1)
            self.uses.append([])
        return self.variables[name]

    def restrict(self, name, choices):
        mask = 0
        for value in choices:
            if not 0 <= value < self.size:
                raise ValueError('Value is outside its domain')
            mask |= 1 << value
        self.initial[self.var(name)] &= mask

    def _add(self, ids, tuples):
        if len(self.rules) >= 750:
            raise ValueError('Constraint limit')
        for i in ids:
            self.uses[i].append(len(self.rules))
        self.rules.append((ids, tuples))

    def permutation(self, names):
        ids = tuple(self.var(n) for n in names)
        if len(ids) != self.size or len(set(ids)) != self.size:
            raise ValueError('Invalid permutation')
        self._add(ids, None)

    def relation(self, names, predicate):
        checkpoint()
        ids = tuple(self.var(n) for n in names)
        distinct = tuple(dict.fromkeys(ids))
        if not 1 <= len(ids) <= 9 or self.size**len(distinct) > 729:
            raise ValueError('Relation limit')
        order = [distinct.index(i) for i in ids]
        allowed = []
        for row in product(range(self.size), repeat=len(distinct)):
            if predicate(*(row[i] for i in order)):
                allowed.append(tuple(1 << x for x in row))
        self._add(distinct, allowed)

    def _propagate(self, masks, changed=None):
        if not all(masks):
            return False
        todo = deque(range(len(self.rules)) if changed is None else self.uses[changed])
        queued = set(todo)
        while todo:
            checkpoint()
            if monotonic() >= self.end:
                raise ValueError('Time limit')
            j = todo.popleft()
            queued.remove(j)
            ids, allowed = self.rules[j]
            local = tuple(masks[i] for i in ids)
            if allowed is None:
                support = self.memo.get(local)
                if support is None:
                    support = _permutation(local)
                    if len(self.memo) < 4096:
                        self.memo[local] = support
            else:
                support = [0] * len(ids)
                for row in allowed:
                    if all(x & y for x, y in zip(row, local)):
                        for k, bit in enumerate(row):
                            support[k] |= bit
            for i, mask in zip(ids, support):
                if not mask:
                    return False
                if masks[i] != mask:
                    masks[i] = mask
                    for k in self.uses[i]:
                        if k != j and k not in queued:
                            queued.add(k)
                            todo.append(k)
        return True

    def _solutions(self, masks, changed=None):
        checkpoint()
        self.remaining -= 1
        if self.remaining < 0 or monotonic() >= self.end:
            raise ValueError('Search incomplete')
        if not self._propagate(masks, changed):
            return
        choice = min(((mask.bit_count(), -len(self.uses[i]), i)
                      for i, mask in enumerate(masks) if mask & (mask-1)), default=None)
        if choice is None:
            yield masks
            return
        pos = choice[2]
        for bit in _bits(masks[pos]):
            trial = masks.copy()
            trial[pos] = bit
            yield from self._solutions(trial, pos)

    def _find(self, masks, changed=None):
        return next(self._solutions(masks, changed), None)

    def unique(self):
        """Return a complete assignment only after ruling out every second solution.

        A time or node limit must propagate even when the first witness was found.
        Distinct search branches have disjoint values at their first fork.
        """
        if not self.variables:
            raise ValueError('Empty problem')
        it = self._solutions(self.initial.copy())
        first = next(it, None)
        if first is None:
            raise ValueError('Inconsistent constraints')
        if next(it, None) is not None:
            return None
        return {var: first[i].bit_length() - 1 for var, i in self.variables.items()}

    def possibilities(self, queries):
        """Prove all alternatives for each query, without enumerating unrelated solutions."""
        indices = [self.variables[name] for name in queries if name in self.variables]
        if not indices or len(indices) != len(queries):
            raise ValueError('Unknown query')
        base = self.initial.copy()
        if not self._propagate(base):
            raise ValueError('Inconsistent constraints')
        witness = self._find(base.copy())
        if witness is None:
            raise ValueError('No solution')
        output = []
        for index in indices:
            possible = witness[index]
            for bit in _bits(base[index] & ~possible):
                trial = base.copy()
                trial[index] = bit
                if self._find(trial, index) is not None:
                    possible |= bit
            output.append([b.bit_length()-1 for b in _bits(possible)])
        return output
