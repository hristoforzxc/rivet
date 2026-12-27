"""Counterexamples to plausible grid rules. No prediction or verification rights."""
import json
from collections import Counter, defaultdict
from time import perf_counter_ns

from .grid_ranking import _translation
from .grid_search import (
    _backgrounds,
    _geometry,
    _in_place,
    _Limit,
    _objects,
    _Scene,
    _scene_rules,
)
from .grids import _delta, _valid


def _palette(trials, answers, mode):
    """One majority substitution per symbol. A tied mapping supplies no evidence."""
    palette = {}
    if not mode:
        return palette
    counts = defaultdict(Counter)
    for trial, answer in zip(trials, answers):
        for row, wanted in zip(trial, answer):
            for x, y in zip(row, wanted):
                if mode != 'marks' or x >= 10:
                    counts[x][y] += 1
    for x, options in counts.items():
        y, support = options.most_common(1)[0]
        if support * 2 <= options.total():
            return None
        if x != y:
            palette[x] = y
    return palette


class _Diagnostics:
    """A separate sink for built-in templates. Seen rows are training data only."""
    def __init__(self, unique, deadline):
        self.deadline = deadline
        self.indices, self.inputs, self.answers = map(list, zip(*unique))
        self.context = ''
        self.extra = 0
        self.groups = {}  # Keep generators exploring even after a near miss.
        self.scenes = []
        self.best = {}

    def tick(self):
        if perf_counter_ns() >= self.deadline:
            raise _Limit

    def offer(self, name, cost, transform, *, recolor=False, mask='paint'):
        trials = []
        for s in self.scenes:
            self.tick()
            trial = transform(s)
            if not trial or len(trial) != s.h or any(len(row) != s.w for row in trial):
                return
            trials.append(trial)
        if recolor is True and all(all(0 <= x <= 9 for row in t for x in row) for t in trials):
            self._assess(name, cost, trials, {})
        palette = _palette(trials, self.answers, recolor)
        if palette is None or len(palette) > 4:
            return
        if recolor is True and not palette:
            return
        self._assess(name, cost, trials, palette)

    def _assess(self, name, cost, trials, palette):
        errors, right, supported = 0, 0, 0
        differences, exact = [], []
        for index, src, trial, answer in zip(self.indices, self.inputs, trials, self.answers):
            previous, matched = errors, right
            for r, (row, actual, goal) in enumerate(zip(src, trial, answer)):
                for c, (before, value, wanted) in enumerate(zip(row, actual, goal)):
                    value = palette.get(value, value)
                    if value == wanted:
                        right += before != wanted
                    else:
                        errors += 1
                        if errors * 2 > self.changes:
                            return
                        if len(differences) < 5:
                            differences.append([index, r, c, value, wanted])
            supported += right > matched
            if previous == errors:
                exact.append(index)
        # A high fraction of unchanged background is not evidence. Count mistakes
        # on unchanged cells as well as missed and incorrectly recolored edits.
        if supported < 2 or not errors or right < 2 * errors or right < 4:
            return
        if palette:
            mapping = ','.join(f'{x if x < 10 else "mask"+str(x-10)}->{y}' for x,y in sorted(palette.items()))
            name += ', map '+mapping
        rule = name + self.context
        if len(rule) > 180:
            return
        key = tuple(tuple(bytes(palette.get(x, x) for x in row) for row in trial) for trial in trials)
        rank = errors, -right, -len(exact), cost + self.extra + len(palette), len(rule), rule
        self.record(key, rank, {
            'rule': rule, 'matching_pairs': exact, 'requested_edits': self.changes,
            'right_edits': right, 'errors': errors, 'differences': differences,
        })

    def record(self, key, rank, report):
        self.tick()
        if key not in self.best or rank < self.best[key][0]:
            self.best[key] = rank, report
            if len(self.best) > 2:
                del self.best[max(self.best, key=lambda k: self.best[k][0])]

    def run(self, train):
        from .grid_relations import induce
        from .grid_rules import rules
        self.changes = sum(x != y for a, b in zip(self.inputs, self.answers)
                           for row, wanted in zip(a, b) for x, y in zip(row, wanted))
        if self.changes < 4:
            return
        for name, colors in _backgrounds(self.inputs):
            self.tick()
            self.scenes = [_Scene(g, color) for g, color in zip(self.inputs, colors)]
            if name == '0':
                _geometry(self)
                for label, func in rules(train):
                    self.offer(label, 4, lambda s, func=func: func(s.canvas()))
            self.context = ', bg=' + name
            self.extra = int(name != '0')
            _in_place(self)
            _objects(self, True)
            induce(self, True)


def _residual(src, trial, goal):
    """Explain one failure by an exact spatial relation, never a loose alignment."""
    if position := _delta(src, goal).get('crop_at_rc'):
        return {'target_crop_in_input_rc': position}
    if offset := _translation(trial, goal):
        return {'shift_to_target_dr_dc': list(offset[1:])}
    if (min(len(goal), len(goal[0])) >= 4 and trial[0] == goal[0] and trial[-1] == goal[-1]
            and all((a[0], a[-1]) == (b[0], b[-1]) for a, b in zip(trial, goal))):
        offset = _translation([row[1:-1] for row in trial[1:-1]],
                              [row[1:-1] for row in goal[1:-1]])
        if offset:
            return {'interior_shift_to_target_dr_dc': list(offset[1:])}
    return {}


class _Resized(_Diagnostics):
    """Compare in output coordinates, with no alignment or learned recoloring."""

    def run(self, train):
        if len(train) < 3:
            return
        # A separate best uniform fill for each label is a conservative null.
        self.flat = []
        for answer in self.answers:
            self.tick()
            counts = Counter(x for row in answer for x in row)
            self.flat.append(counts.total() - max(counts.values()))
        if sum(n >= 2 for n in self.flat) < 2:
            return
        self.uniform_errors = sum(self.flat)
        self.checked = 0
        for index, (name, colors) in enumerate(_backgrounds(self.inputs, self.answers)):
            self.tick()
            self.scenes = [_Scene(g, color) for g, color in zip(self.inputs, colors)]
            if not index:
                _geometry(self)
            self.context = ', bg=' + name
            self.extra = int(index != 0)
            _scene_rules(self, False)

    def offer(self, name, cost, transform, *, recolor=False, mask='paint'):
        if self.checked >= 512:
            raise _Limit
        self.checked += 1
        rule = name + self.context
        if len(rule) > 180:
            return
        exact, trials, first, rest = [], [], [], []
        witnesses = set()
        errors = 0
        failure = None
        for i, scene, goal, flat in zip(self.indices, self.scenes, self.answers, self.flat, strict=True):
            self.tick()
            trial = transform(scene)
            self.tick()
            if not _valid(trial) or len(trial) != len(goal) or len(trial[0]) != len(goal[0]):
                return
            frozen = tuple(map(bytes, trial))
            trials.append(frozen)
            if trial == goal:
                exact.append(i)
                if flat >= 2:
                    witnesses.add(frozen)
                continue
            # Keep one counterexample per failed pair before adding more cells.
            if failure is None:
                failure = i, scene.g, trial, goal
            previous = errors
            for r, (row, wanted) in enumerate(zip(trial, goal)):
                for c, (value, target) in enumerate(zip(row, wanted)):
                    if value != target:
                        samples = first if previous == errors else rest
                        if len(samples) < 5:
                            samples.append([i, r, c, value, target])
                        errors += 1
                        if 2 * errors > self.uniform_errors:
                            return
        if not errors:
            # The caller may have rejected an exact training fit on an unseen input.
            # Observing it here never gives the diagnostic pass prediction rights.
            self.best.clear()
            raise _Limit
        # Sparse backgrounds and identical copied labels cannot corroborate a rule.
        if len(witnesses) < 2 or 3 * len(exact) < 2 * len(self.answers):
            return
        rank = errors, -len(exact), cost + self.extra, len(rule), rule
        report = {
            'rule': rule, 'matching_pairs': exact, 'checked_pairs': self.indices,
            'best_uniform_fill_errors': self.uniform_errors,
            'errors': errors, 'differences': (first + rest)[:5],
        }
        self.tick()
        index, src, trial, goal = failure
        if relation := _residual(src, trial, goal):
            report['counterexample'] = {'train_index': index, **relation}
        self.record(tuple(trials), rank, report)


def describe(train, deadline):
    """Report up to two distinct training-only hypotheses inside an absolute deadline."""
    if perf_counter_ns() >= deadline:
        return []
    seen, resized = {}, set()
    for index, pair in enumerate(train):
        src, dst = pair['input'], pair['output']
        resized.add((len(src), len(src[0])) != (len(dst), len(dst[0])))
        key = tuple(map(bytes, src))
        if seen.setdefault(key, (index, src, dst))[2] != dst:
            return []
    if len(seen) < 2 or len(resized) != 1:
        return []
    checker = (_Resized if True in resized else _Diagnostics)(seen.values(), deadline)
    try:
        checker.run([train[i] for i in checker.indices])
    except _Limit:
        pass  # A recorded clue was already checked on all distinct examples.
    result = [report for _, report in sorted(checker.best.values(), key=lambda item: item[0])]
    while len(json.dumps(result, separators=(',', ':'))) > 900:
        result.pop()
    return result
