"""Run explicit, paired stdin/stdout examples from the user's request."""

from dataclasses import dataclass
import json
from pathlib import Path
import re
import tempfile
from time import monotonic

from . import evidence
from .workspace import Workspace


_HEADER = re.compile(r'(?:#{1,6}\s*)?(?:sample|example)\s+(input|output)(?:\s*#?\s*(\d{1,3}))?\s*:?'
                     r'|(?:#{1,6}\s*)?пример\s+(ввода|вывода)(?:\s*№?\s*(\d{1,3}))?\s*:?', re.I)
_AMBIGUOUS = re.compile(r'\b(?:any (?:one (?:of )?|valid |possible |correct )?(?:answer|output|solution)|'
                        r'(?:multiple|several) (?:valid |possible |correct )?(?:answers|outputs|solutions)|'
                        r'(?:absolute|relative) (?:or relative )?error|any order|interactive problem|'
                        r'любой (?:допустимый |правильный )?ответ|в любом порядке)\b', re.I)
_MAX_CASES = 8
_MAX_BLOCK = 4096


def _block(lines, pos):
    while pos < len(lines) and not lines[pos].strip():
        pos += 1
    if pos >= len(lines):
        return None, pos
    marker = re.fullmatch(r'([~]{3}|[\x60]{3})(?:text|plain|plaintext|txt|input|output)?', lines[pos].strip(), re.I)
    if marker:
        pos += 1
    start = pos
    while pos < len(lines):
        line = lines[pos].strip()
        if marker and line == marker[1]:
            return '\n'.join(lines[start:pos]), pos + 1
        if not marker and (not line or _HEADER.fullmatch(line)):
            break
        pos += 1
    if marker:
        return None, pos
    return '\n'.join(lines[start:pos]), pos


def _label(line):
    if match := _HEADER.fullmatch(line.strip()):
        kind = (match[1] or match[3]).lower()
        return kind in ('input', 'ввода'), match[2] or match[4]
    return None, None


def collect(task, path):
    task = evidence.request_text(task)
    if (not path or not path.endswith('.py') or evidence.probe_excluded(task) or len(task) > 65_536
            or not re.search(r'\b(?:stdin|standard input|стандартн\w* ввод\w*)\b', task[:2048], re.I)
            or not re.search(r'\b(?:stdout|standard output|стандартн\w* вывод\w*)\b', task[:2048], re.I)
            or _AMBIGUOUS.search(task)):
        return None
    lines = task.splitlines()
    pairs = {}
    pos = 0
    while pos < len(lines):
        is_input, number = _label(lines[pos])
        pos += 1
        if not is_input:
            continue
        data, pos = _block(lines, pos)
        while pos < len(lines) and not lines[pos].strip():
            pos += 1
        if not data or pos >= len(lines) or _label(lines[pos]) != (False, number):
            continue
        expected, pos = _block(lines, pos + 1)
        if not expected or max(len(data), len(expected)) > _MAX_BLOCK:
            continue
        if pairs.setdefault(data, expected) != expected:
            pairs[data] = None
    cases = tuple((a + '\n', b) for a, b in pairs.items() if b is not None)[:_MAX_CASES]
    return Samples(path, cases) if cases else None


def _lines(text):
    return [s.rstrip() for s in text.splitlines()]


def predict(samples, code, inputs, timeout):
    """Validate an independent calculation on the public examples before trying new cases."""
    if not isinstance(code, str) or not 0 < len(code) <= 6000:
        raise ValueError('Expected a short Python reference function')
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 6:
        raise ValueError('Supply one to six small stdin cases')
    known = {data for data, _ in samples.cases}
    additional = []
    for data in inputs:
        if not isinstance(data, str) or not data.strip() or len(data) > 512 or '\0' in data:
            raise ValueError('Expected nonempty stdin strings of up to 512 characters')
        data.encode('utf-8')
        data = data.replace('\r\n', '\n')
        if not data.endswith('\n'):
            data += '\n'
        if data not in known:
            additional.append(data)
            known.add(data)
    if not additional:
        raise ValueError('No new case beyond public examples')
    # Do not pass expected answers, the draft, or access to the working copy to the
    # reference. Its output is data and is never interpolated into executable code.
    items = [s for s, _ in samples.cases] + additional
    source = code + '\n\n_trial_inputs = ' + repr(items) + '\n' + _REFERENCE
    with tempfile.TemporaryDirectory(prefix='rivet-reference-') as tmp:
        reply = Workspace(Path(tmp)).check(source, timeout=timeout, verify=True)
    if not reply['ok']:
        raise ValueError('Independent calculation did not finish. Treat it as inconclusive.')
    try:
        values = json.loads(reply['output'])
    except (ValueError, RecursionError):
        raise ValueError('Expected only the return values from reference') from None
    if (not isinstance(values, list) or len(values) != len(items)
            or any(not isinstance(v, str) or len(v) > _MAX_BLOCK or '\0' in v for v in values)):
        raise ValueError('Invalid reference output')
    for value in values:
        value.encode('utf-8')
    values = [s.replace('\r\n', '\n').rstrip('\n') for s in values]
    for i, (_, expected) in enumerate(samples.cases, 1):
        if _lines(values[i - 1]) != _lines(expected):
            raise ValueError(f'Independent calculation disagrees with public example {i}. Discard it.')
    return Samples(samples.path, tuple(zip(additional, values[len(samples.cases):], strict=True)))


_REFERENCE = '''
import json as _json
_trial_results = []
for _case in _trial_inputs:
    _value = reference(_case)
    if type(_value) is not str or len(_value) > 4096:
        raise ValueError('Expected a short stdout string')
    _trial_results.append(_value)
for _case, _value in reversed(list(zip(_trial_inputs, _trial_results))):
    if reference(_case) != _value:
        raise ValueError('Inconsistent answers from reference')
print(_json.dumps(_trial_results, ensure_ascii=False))
'''


@dataclass(frozen=True)
class Samples:
    path: str
    cases: tuple

    def run(self, workspace, timeout, *, versions=None):
        end = monotonic() + timeout
        passed = 0
        mismatches = []
        snapshot = None
        for data, expected in self.cases:
            # Use a fresh interpreter and workspace for every case. Preserve the
            # real __main__, binary input, stdin.fileno() and exit(0) semantics.
            code = f'_path, _data = {self.path!r}, {data.encode()!r}\n' + _RUN
            current = {}
            try:
                result = workspace.check(code, timeout=end - monotonic(), verify=True,
                                         expected_versions=snapshot, versions=current)
                if snapshot is not None and current != snapshot:
                    raise ValueError('Project changed between examples')
                snapshot = current
            except (OSError, ValueError):
                return dict(passed=passed, total=len(self.cases), error='Could not finish on one project revision')
            actual = result['output'].rstrip('\n')
            if result['ok'] and _lines(actual) == _lines(expected):
                passed += 1
            elif len(mismatches) < 3:
                mismatches.append(dict(stdin=data[:180], expected=expected[:160],
                                       actual=actual[:160] if result['ok'] else actual[-160:]))
        if versions is not None:
            versions.update(snapshot or {})
        return dict(passed=passed, total=len(self.cases), mismatches=mismatches)


_RUN = '''
import io, os, runpy, sys, tempfile
with tempfile.TemporaryFile() as _input:
    _input.write(_data)
    _input.seek(0)
    os.dup2(_input.fileno(), 0)
    sys.stdin = sys.__stdin__ = io.TextIOWrapper(open(0, 'rb', closefd=False), encoding='utf-8')
    sys.argv = [_path]
    sys.path.insert(0, os.path.dirname(os.path.abspath(_path)))
    try:
        runpy.run_path(_path, run_name='__main__')
    except SystemExit as _exit:
        if _exit.code not in (None, 0):
            raise
'''
