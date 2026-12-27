"""Advisory differential checks for deterministic functions with public examples."""

import ast
from dataclasses import replace
from inspect import Parameter
import json
from pathlib import Path
import re
import tempfile
import warnings

from . import evidence
from .workspace import Workspace


# Only switch away from literal predictions when the task describes an algorithm
# and public examples can serve as controls for the proposed calculation.
_LIMITS = re.compile(r'(?im)^[ \t]*(?:[#*>]{1,4}[ \t]*)?(?:constraints|input limits|ограничения(?: на входные данные)?)'
                     r'[ \t*:]*$|\b(?:time complexity|worst[- ]case time|асимптотик\w*|сложност\w* по времени)\b')
_MAX_NEW = 24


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


def _decode(subject, output):
    # Values returned by a child are untrusted. Parse a restricted literal tree,
    # then reconstruct calls from builtin values. Never execute the child's text.
    control, additional = json.loads(output)
    if (not isinstance(control, list) or len(control) != len(subject.cases) or not isinstance(additional, list)
            or not 1 <= len(additional) <= _MAX_NEW):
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
    return replace(subject, cases=tuple(rows), continuations=(), roundings=())


def predict(subject, code, timeout):
    """Check a model's small reference in a different copy before exposing the draft."""
    if type(code) is not str or not 0 < len(code) <= 6000:
        raise ValueError('Expected a short Python reference and case generator')
    if (not isinstance(subject, evidence.Examples) or not subject.cases or subject.session
            or any(subject.continuations) or any(r is not None for r in subject.roundings)):
        raise ValueError('Need independent, unrounded public examples')
    public = [(args, kwargs) for args, kwargs, _ in subject.cases]
    source = code + '\n\n_controls = ' + repr(public) + f'\n_max_new = {_MAX_NEW}\n' + _RUNNER
    with tempfile.TemporaryDirectory(prefix='rivet-reference-') as tmp:
        response = Workspace(Path(tmp)).check(source, timeout=timeout, verify=True)
    if not response['ok']:
        raise ValueError('Independent calculation did not finish consistently. Treat it as inconclusive.')
    try:
        return _decode(subject, response['output'])
    except (SyntaxError, TypeError, ValueError, OverflowError, RecursionError):
        raise ValueError('Reference must match every public example and supply new, valid literal cases.') from None


_RUNNER = '''
import copy as _copy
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

_public_results = [_trial(a, k) for a, k in _controls]
_extra_results = []
for _inputs in cases():
    if type(_inputs) is not tuple or len(ascii(_inputs)) > 1024 or len(_extra_results) >= _max_new:
        raise ValueError('Expected a bounded sequence of argument tuples')
    _extra_results.append([ascii(_inputs), _trial(_inputs, {})])
for _a, _k, _value in reversed(_tried):
    if _answer(_a, _k) != _value:
        raise ValueError('Inconsistent reference')
print(_json.dumps([_public_results, _extra_results], separators=(',', ':')))
'''
