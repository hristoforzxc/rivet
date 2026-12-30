"""Advisory differential checks for deterministic functions with public examples."""

import ast
from dataclasses import replace
from inspect import Parameter
import json
from pathlib import Path
import re
import tempfile
from time import monotonic
import warnings

from . import evidence, scaling
from .workspace import Workspace


# Only switch away from literal predictions when the task describes an algorithm
# and public examples can serve as controls for the proposed calculation.
_LIMITS = re.compile(r'(?im)^[ \t]*(?:[#*>]{1,4}[ \t]*)?(?:constraints|input limits|ограничения(?: на входные данные)?)'
                     r'[ \t*:]*$|\b(?:time complexity|worst[- ]case time|асимптотик\w*|сложност\w* по времени)\b')
_MAX_NEW = 24
_MAX_EXPANDED = 96


def eligible(subject, task):
    if (not isinstance(subject, evidence.Examples) or len(subject.cases) < 2 or subject.session
            or any(subject.continuations) or any(r is not None for r in subject.roundings)
            or not subject.signature or evidence.probe_excluded(task)):
        return False
    params = subject.signature.parameters.values()
    return bool(params and all(p.kind in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)
                               for p in params) and _LIMITS.search(evidence.request_text(task)))


def _parsed(value):
    if type(value) is not str or not 0 < len(value) <= 1024:
        raise ValueError('Expected a short literal')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', SyntaxWarning)
        return evidence._literal(ast.parse(value, mode='eval').body)


def _decode(subject, output, *, maximum=_MAX_EXPANDED):
    # Values returned by a child are untrusted. Parse a restricted literal tree,
    # then reconstruct calls from builtin values. Never execute the child's text.
    control, additional = json.loads(output)
    if (not isinstance(control, list) or len(control) != len(subject.cases) or not isinstance(additional, list)
            or not 1 <= len(additional) <= maximum):
        raise ValueError('Unexpected number of cases')
    known = set()
    for (args, kwargs, expected), answer in zip(subject.cases, control, strict=True):
        if evidence._expectation(_parsed(answer), strict=True) != evidence._expectation(expected, strict=True):
            raise ValueError('Independent calculation disagrees with a public example')
        known.add(evidence.literal_key(subject.signature, args, kwargs))
    rows = []
    for entry in additional:
        if not isinstance(entry, list) or len(entry) != 2:
            raise ValueError('Invalid case')
        args, answer = map(_parsed, entry)
        if type(args) is not tuple:
            raise ValueError('Yield positional argument tuples')
        key = evidence.literal_key(subject.signature, args, {})
        if key not in known:
            rows.append((args, {}, answer))
            known.add(key)
    if not rows:
        raise ValueError('No new cases')
    return replace(subject, cases=tuple(rows), continuations=(), roundings=(), compact_failures=True)


def predict(subject, code, timeout):
    """Check a model's small reference in a different copy before exposing the draft."""
    if type(code) is not str or not 0 < len(code) <= 6000:
        raise ValueError('Expected a short Python reference and case generator')
    if (not isinstance(subject, evidence.Examples) or not subject.cases or subject.session
            or any(subject.continuations) or any(r is not None for r in subject.roundings)):
        raise ValueError('Need independent, unrounded public examples')
    public = [(args, kwargs) for args, kwargs, _ in subject.cases]
    end = monotonic() + timeout
    preamble = code + '\n\n_controls = ' + repr(public) + f'\n_max_new = {_MAX_NEW}\n'
    baseline = _run(subject, preamble, 0, timeout)
    if 'valid_case' in code and (left := end - monotonic()) > 0.15:
        # A validator can fail, run out of time, or affect a stateful reference.
        # Keep the independently replayed baseline until the entire extension agrees.
        try:
            extended = _run(subject, preamble, _MAX_EXPANDED, left)
        except (OSError, ValueError):
            return baseline
        prefix = extended.cases[:len(baseline.cases)]
        if evidence._expectation(prefix, strict=True) == evidence._expectation(baseline.cases, strict=True):
            return extended
    return baseline


def _run(subject, preamble, capacity, timeout):
    source = preamble + f'_max_expanded = {capacity}\n_periods = {scaling.PERIODS!r}\n' + _RUNNER
    with tempfile.TemporaryDirectory(prefix='rivet-reference-') as tmp:
        response = Workspace(Path(tmp)).check(source, timeout=timeout, verify=True)
    if not response['ok']:
        raise ValueError('Independent calculation did not finish consistently. Treat it as inconclusive.')
    try:
        return _decode(subject, response['output'], maximum=capacity or _MAX_NEW)
    except (SyntaxError, TypeError, ValueError, OverflowError, RecursionError):
        raise ValueError('Reference must match every public example and supply new, valid literal cases.') from None


_RUNNER = '''
import copy as _copy
import itertools as _it
import json as _json
_tried = []

def _answer(args, kwargs):
    result = reference(*_copy.deepcopy(args), **_copy.deepcopy(kwargs))
    text = ascii(result)
    if len(text) > 1024:
        raise ValueError('Choose smaller examples')
    return text

def _trial(args, kwargs):
    value = _answer(args, kwargs)
    _tried.append((_copy.deepcopy(args), _copy.deepcopy(kwargs), value))
    return value

def _edits(value):
    if type(value) is int and abs(value) <= 10 ** 9:
        yield from (0, 1, -1, value + 1, value - 1, -value)
    elif type(value) in (str, list, tuple) and len(value) <= 16:
        yield value[::-1]
        yield value[1:] + value[:1]
        yield value[:0]
        for i in range(len(value)):
            prefix, item, suffix = value[:i], value[i:i+1], value[i+1:]
            yield prefix + suffix
            yield prefix + item + item + suffix
            if suffix:
                yield prefix + suffix[:1] + item + suffix[1:]
            if i:
                yield prefix + value[:1] + suffix
            if type(value) is not str and type(value[i]) is int:
                for x in _edits(value[i]):
                    yield prefix + type(value)([x]) + suffix

def _take(seq, ids):
    if type(seq) is str:
        return ''.join(seq[i] for i in ids)
    return type(seq)(_copy.deepcopy(seq[i]) for i in ids)

def _shapes(args):
    # Equal lengths suggest a relationship. Only the supplied domain validator
    # decides whether the counts, parallel sequences and rows really belong together.
    sizes = {}
    for i, seq in enumerate(args):
        if type(seq) not in (str, list, tuple) or not 1 <= len(seq) <= 16:
            continue
        sizes.setdefault(len(seq), []).append((i, False))
        if (type(seq) is not str and type(seq[0]) in (str, list, tuple) and 1 <= len(seq[0]) <= 16
                and all(type(row) is type(seq[0]) and len(row) == len(seq[0]) for row in seq)):
            sizes.setdefault(len(seq[0]), []).append((i, True))
    for n, axes in sizes.items():
        counts = [i for i, x in enumerate(args) if type(x) is int and x == n]
        if not counts and len(axes) == 1 and not axes[0][1]:
            continue
        indices = tuple(range(n))
        groups = [axes] + ([[axis] for axis in axes] if len(axes) > 1 else [])
        updates = [counts] + ([[i] for i in counts] if len(counts) > 1 else [])
        for ids in dict.fromkeys(((0,), (n-1,), indices[1:], indices + (n-1,), (), indices[::-1], indices[:-1])):
            if ids == indices:
                continue
            for group in groups:
                new = list(args)
                for i, columns in group:
                    seq = new[i]
                    new[i] = type(seq)(_take(row, ids) for row in seq) if columns else _take(seq, ids)
                if counts and len(ids) != n:
                    for changed in updates:
                        sized = new.copy()
                        for i in changed:
                            sized[i] = len(ids)
                        yield tuple(sized)
                yield tuple(new)

def _cells(seq):
    if type(seq) not in (list, tuple) or not 1 <= len(seq) <= 16:
        return
    # Visit both ends before spending the budget on interior cells.
    cells = []
    for i in dict.fromkeys([0, len(seq)-1, *range(len(seq))]):
        row = seq[i]
        if type(row) in (list, tuple) and 1 <= len(row) <= 16:
            for j in dict.fromkeys([0, len(row)-1, *range(len(row))]):
                if type(row[j]) is int and abs(row[j]) <= 10 ** 9:
                    cells.append((i, j))
    for values in zip(*(_edits(seq[i][j]) for i, j in cells), strict=True):
        for (i, j), item in zip(cells, values, strict=True):
            row = seq[i]
            edited = row[:j] + type(row)([item]) + row[j+1:]
            yield seq[:i] + type(seq)([edited]) + seq[i+1:]

def _single(args, i, edits):
    for item in edits:
        yield args[:i] + (item,) + args[i+1:]

def _orders(seq):
    # Preserve the length, including when another parameter fixes it. Only
    # repeat atomic values, so a new case cannot alias two mutable positions.
    if type(seq) not in (str, tuple, list) or not 2 <= len(seq) <= 16:
        return
    if type(seq[0]) not in (int, str) or any(type(x) is not type(seq[0]) for x in seq):
        return
    ids = sorted(range(len(seq)), key=seq.__getitem__)
    lo, hi = ids[0], ids[-1]
    yield _take(seq, [lo] * len(seq))
    yield _take(seq, ids)
    yield _take(seq, reversed(ids))
    if seq[lo] != seq[hi]:
        for a, b in ((lo, hi), (hi, lo)):
            yield _take(seq, [(a, b)[i % 2] for i in range(len(seq))])
            yield _take(seq, [a] * (len(seq)-1) + [b])
            yield _take(seq, [a, b] + [a] * (len(seq)-2))

def _thresholds(args, i):
    # Step across potential decision boundaries in the other arguments. Do
    # not turn a tiny loop bound into a huge one just because a value is large.
    current = args[i]
    if type(current) is not int or abs(current) > 1024:
        return
    limit = min(1024, max(16, 2 * abs(current) + 2))
    values = set()
    for j, arg in enumerate(args):
        if j == i:
            continue
        if type(arg) is int:
            values.add(arg)
        elif type(arg) in (list, tuple, str) and 1 <= len(arg) <= 16:
            values.add(len(arg))
            if all(type(x) is int and abs(x) <= 10**9 for x in arg):
                values.update(arg)
                values.add(sum(arg))
                values.update(a+b for a, b in _it.combinations(arg, 2))
    seen = {current}
    for pivot in sorted(values, key=lambda x: (abs(x-current), x)):
        for k in (pivot, pivot-1, pivot+1):
            if abs(k) <= limit and k not in seen:
                seen.add(k)
                yield k

def _strings(args):
    slots = [i for i, x in enumerate(args) if type(x) is str and 1 <= len(x) <= 16]
    if len(slots) != 2:
        return
    i, j = slots
    letters = tuple(dict.fromkeys(args[i] + args[j]))
    for a, b in _periods:
        if len(letters) == 1 and '1' in a + b:
            continue
        row = list(args)
        row[i], row[j] = (''.join(letters[int(k)] for k in pattern) for pattern in (a, b))
        yield tuple(row)

def _neighbors(args):
    # Rotate among parameters and dimensions so one list cannot monopolize the search.
    generators = [_single(args, i, change(a)) for change in (_edits, _cells, _orders) for i, a in enumerate(args)]
    generators.extend((_shapes(args), _strings(args)))
    generators.extend(_single(args, i, _thresholds(args, i)) for i in range(len(args)))
    for edits in _it.zip_longest(*generators, fillvalue=_missing):
        yield from (item for item in edits if item is not _missing)

def _legal(valid, args, kwargs):
    try:
        return valid(*_copy.deepcopy(args), **_copy.deepcopy(kwargs)) is True
    except Exception:
        return False

def _expand(valid):
    # The reviewer supplies the domain. Only its own small positional examples
    # are mutated. Keep all handwritten controls and their answers unchanged.
    seeds = [args for args, kwargs, _ in _tried[len(_controls):] if 0 < len(args) <= 8]
    if not seeds or any(not _legal(valid, a, k) for a, k, _ in _tried):
        return
    seen = {ascii(a) for a, k, _ in _tried if not k}
    size = len(_json.dumps([_public_results, _extra_results], separators=(',', ':')))
    if size > 10500:
        return
    streams = [_neighbors(seed) for seed in seeds]
    candidates = (x for batch in _it.zip_longest(*streams, fillvalue=_missing) for x in batch if x is not _missing)
    for args in _it.islice(candidates, 512):
        text = ascii(args)
        if text in seen or len(text) > 1024:
            continue
        seen.add(text)
        if not _legal(valid, args, {}):
            continue
        entry = [text, _trial(args, {})]
        size += len(_json.dumps(entry, separators=(',', ':'))) + 1
        if size > 10500:
            return
        _extra_results.append(entry)
        if len(_extra_results) >= _max_expanded:
            return

_missing = object()
_public_results = [_trial(a, k) for a, k in _controls]
_extra_results = []
for _inputs in cases():
    if type(_inputs) is not tuple or len(ascii(_inputs)) > 1024 or len(_extra_results) >= _max_new:
        raise ValueError('Expected a bounded sequence of argument tuples')
    _extra_results.append([ascii(_inputs), _trial(_inputs, {})])
if _max_expanded and callable(globals().get('valid_case')):
    _expand(valid_case)
for _a, _k, _value in reversed(_tried):
    if _answer(_a, _k) != _value:
        raise ValueError('Inconsistent reference')
print(_json.dumps([_public_results, _extra_results], separators=(',', ':')))
'''
