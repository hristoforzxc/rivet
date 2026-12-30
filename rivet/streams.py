"""Run explicit, paired stdin/stdout examples from the user's request."""

from dataclasses import dataclass
from itertools import combinations, zip_longest
import json
from pathlib import Path
import re
import tempfile
from time import monotonic

from . import evidence, scaling
from .workspace import Workspace


_HEADER = re.compile(r'(?:#{1,6}\s*)?(?:sample|example)\s+(input|output)(?:\s*#?\s*(\d{1,3}))?\s*:?'
                     r'|(?:#{1,6}\s*)?пример\s+(ввода|вывода)(?:\s*№?\s*(\d{1,3}))?\s*:?', re.I)
_AMBIGUOUS = re.compile(r'\b(?:any (?:one (?:of )?|valid |possible |correct )?(?:answer|output|solution)|'
                        r'(?:multiple|several) (?:valid |possible |correct )?(?:answers|outputs|solutions)|'
                        r'(?:absolute|relative) (?:or relative )?error|any order|interactive problem|'
                        r'любой (?:допустимый |правильный )?ответ|в любом порядке)\b', re.I)
_ACTION_ORDER = re.compile(
    r'\b(?:(?:perform(?:ing)?|apply(?:ing)?|execut(?:e|ing)) (?:the )?(?:following |these |each )?'
    r'(?:operations?|moves?|steps?)(?: (?:one or more times|any number of times|once|repeatedly))?'
    r'|(?:operations?|moves?|steps?) (?:can|may) be (?:performed|applied|executed)) in any order\b'
    r'|\b(?:выполнять|применять) (?:эти |следующие )?(?:операции|действия|шаги) в любом порядке\b', re.I)
_MAX_CASES = 8
_MAX_BLOCK = 4096
_WITNESS = re.compile(
    r'\b(?:any (?:valid |correct |possible )?(?:answer|solution|output) (?:is|will be) (?:accepted|valid|allowed)|'
    r"(?<!not )(?<!n't )(?<!never )(?:print|output|return|provide) any (?:one |valid |possible |correct ){0,3}"
    r'(?:pair|sequence|permutation|choice|set|answer|solution|output|such [a-z]+|of them|one)|'
    r'(?<!не )(?:выведите|верните|напечатайте) (?:любой (?:допустимый |правильный )?ответ|'
    r'любую (?:подходящую |допустимую )?(?:пару|последовательность)|любое из них))\b', re.I)
_SPECIAL = re.compile(r'\b(?:interactive|(?:absolute|relative) (?:or relative )?error|'
                      r'интерактивн\w*|погрешност\w*)\b', re.I)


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
    return _samples(task, path, nonunique=False)


def witnesses(task, path):
    """Examples usable to check a relation, never an exact-output contract."""
    return _samples(task, path, nonunique=True)


def _samples(task, path, *, nonunique):
    task = evidence.request_text(task)
    if (not path or not path.endswith('.py') or evidence.probe_excluded(task) or len(task) > 65_536
            or not re.search(r'\b(?:stdin|standard input|стандартн\w* ввод\w*)\b', task[:2048], re.I)
            or not re.search(r'\b(?:stdout|standard output|стандартн\w* вывод\w*)\b', task[:2048], re.I)
            or _SPECIAL.search(task)):
        return None
    scope = ' '.join(_ACTION_ORDER.sub('', task).split())
    if bool(_WITNESS.search(scope)) != nonunique or (not nonunique and _AMBIGUOUS.search(scope)):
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
    if nonunique and (any(b is None for b in pairs.values()) or len(pairs) > _MAX_CASES):
        return None
    cases = tuple((a + '\n', b) for a, b in pairs.items() if b is not None)[:_MAX_CASES]
    return Samples(path, cases) if cases else None


def _lines(text):
    return [s.rstrip() for s in text.splitlines()]


def _resized(data):
    """Propose numeric inputs that preserve a leading count or matrix dimensions."""
    rows = [line.split() for line in data.splitlines()]
    if (not 1 <= len(rows) <= 34 or any(not 1 <= len(row) <= 33 for row in rows)
            or any(not re.fullmatch(r'-?[0-9]{1,9}', word) for row in rows for word in row)):
        return
    # Also consider a single test case following a line with the test count.
    for offset in ([1, 0] if len(rows) >= 2 and rows[0] == ['1'] else [0]):
        head, *body = rows[offset:]
        n = int(head[0])
        if not 1 <= n <= 32:
            continue

        def encoded(lines):
            return ''.join(' '.join(row) + '\n' for row in rows[:offset] + lines)

        def sizes(items):
            yield items[:1]
            yield items + items[-1:]
            yield items[1:]
            yield items[-1:]
            yield items[:-1]

        if not body and len(head) == n + 1:
            for values in sizes(head[1:]):
                yield encoded([[str(len(values)), *values]])
            continue
        if not body or len(head) > 3:
            continue
        # Counts can refer to rows, columns, or a pair of rectangular dimensions.
        counted_rows = len(body) == n
        width = len(body[0])
        rectangular = all(len(row) == width for row in body)
        columns = []
        if rectangular and counted_rows and len(head) >= 2 and int(head[1]) == width:
            columns.append(1)
        if rectangular and width == n:
            columns.append(0)
        for lines, indices in zip(sizes(body), sizes(list(range(width))), strict=True):
            if counted_rows:
                yield encoded([[str(len(lines)), *head[1:]], *lines])
            for col in columns:
                updated = head.copy()
                updated[col] = str(len(indices))
                yield encoded([updated] + [[row[i] for i in indices] for row in body])


def _numeric_edits(data):
    lines = data.split('\n')
    for i in reversed(range(len(lines))):
        tokens = lines[i].split()
        if not 1 <= len(tokens) <= 32 or not all(re.fullmatch(r'-?[0-9]{1,9}', t) for t in tokens):
            continue

        def changed(values):
            return '\n'.join(lines[:i] + [' '.join(values)] + lines[i+1:])

        if len(tokens) >= 2:
            yield changed(tokens[::-1])
            yield changed([tokens[0]] * len(tokens))
            yield changed(tokens[1:])
        for j, token in enumerate(tokens):
            value = int(token)
            for replacement in (0, 1, -1, value - 1, value + 1, -value):
                yield changed(tokens[:j] + [str(replacement)] + tokens[j+1:])


def _edge_lists(data):
    """Try N M followed by M pairs or weighted triples. Only a validator can admit them."""
    lines = data.splitlines()
    if not 1 <= len(lines) <= 34:
        return
    prefix = '1\n' if len(lines) > 1 and lines[0].strip() == '1' else ''
    head, *body = [s.split() for s in (lines[1:] if prefix else lines)]
    if (len(head) != 2 or not all(re.fullmatch(r'[0-9]{1,2}', s) for s in head)
            or not 1 <= (n := int(head[0])) <= 32 or int(head[1]) != len(body)):
        return
    width = len(body[0]) if body else 2
    if width not in (2, 3) or any(len(row) != width or not all(re.fullmatch(r'-?\d{1,9}', x) for x in row)
                                  for row in body):
        return
    edges = [tuple(map(int, row)) for row in body]
    vertices = {v for edge in edges for v in edge[:2]}
    starts = [base for base in (1, 0) if all(base <= v < n + base for v in vertices)]
    if not starts:
        return

    def encode(size, rows):
        return prefix + f'{size} {len(rows)}\n' + ''.join(' '.join(map(str, row)) + '\n' for row in rows)

    # Try a chord or bridge between existing vertices before attaching an isolate.
    pairs = {tuple(sorted(e[:2])) for e in edges}
    weight = edges[0][2:] if edges else ()
    for pair in combinations(sorted(vertices), 2):
        if pair not in pairs:
            yield encode(n, edges + [pair + weight])
            break
    if edges:
        yield encode(n, edges[:-1])
    yield encode(n + 1, edges)
    for start in starts:
        nodes = range(start, n + start)
        for pair in combinations(nodes, 2):
            if pair not in pairs and not set(pair) <= vertices:
                yield encode(n, edges + [pair + weight])
                break
    if edges:
        yield encode(n, edges[1:])
        yield encode(n, list(reversed(edges)))
        yield encode(n, [(v, u, *w) for u, v, *w in edges])
        yield encode(n, [])


def _strings(data):
    """Try a pair of words, optionally preceded by their lengths and a single-case count."""
    rows = data.splitlines()
    if not 1 <= len(rows) <= 4:
        return
    single = len(rows[-1].split()) == 2
    words = rows[-1].split() if single else [x.strip() for x in rows[-2:]]
    if len(words) != 2 or not all(1 <= len(x) <= 32 and x.isalpha() for x in words):
        return
    head = rows[:-1 if single else -2]
    count = bool(head and head[0].split() == ['1'])
    if count:
        head = head[1:]
    if head and (len(head) != 1 or head[0].split() != [str(len(word)) for word in words]):
        return
    letters = tuple(dict.fromkeys(''.join(words)))
    for a, b in scaling.PERIODS:
        if len(letters) == 1 and '1' in a + b:
            continue
        left, right = (''.join(letters[int(k)] for k in pattern) for pattern in (a, b))
        prefix = ('1\n' if count else '') + (f'{len(left)} {len(right)}\n' if head else '')
        yield prefix + left + (' ' if single else '\n') + right + '\n'


def _alternatives(data):
    """Mix structural and scalar proposals. The independent checker decides legality."""
    for variants in zip_longest(_strings(data), _resized(data), _edge_lists(data), _numeric_edits(data)):
        yield from (v for v in variants if v is not None)


def _proposals(seeds, known):
    if len(seeds) >= 6:
        return []
    known = set(known)
    result = []
    for row in zip_longest(*map(_alternatives, seeds)):
        for candidate in row:
            if candidate and len(candidate) <= 512 and candidate not in known:
                known.add(candidate)
                result.append(candidate)
                if len(result) >= 64:
                    return result
    return result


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
    # Exhaustive search can be practical only on smaller controls. Pick them by
    # a single input-size bound before any execution. The draft is still checked
    # against every public sample independently of the optional reference.
    limit = re.match(r'\A# max_input_tokens: ([1-9][0-9]{0,3})[ \t]*\r?\n', code)
    if limit:
        maximum = int(limit[1])
        skipped = tuple(i for i, (data, _) in enumerate(samples.cases, 1) if len(data.split()) > maximum)
        if skipped:
            controls = tuple(case for i, case in enumerate(samples.cases, 1) if i not in skipped)
            if len(controls) < 2:
                raise ValueError('Size-limited reference needs at least two public controls')
            samples = Samples(samples.path, controls, skipped)
        if any(len(data.split()) > maximum for data in additional):
            raise ValueError('New case exceeds the declared input size')
    # Do not pass expected answers, the draft, or access to the working copy to the
    # reference. Its output is data and is never interpolated into executable code.
    end = monotonic() + timeout
    baseline = _predict(samples, code, additional, [], timeout)
    proposals = _proposals(additional, known) if 'valid_input' in code else []
    if limit:
        proposals = [data for data in proposals if len(data.split()) <= maximum]
    if proposals and (left := end - monotonic()) > 0.15:
        try:
            extended = _predict(samples, code, additional, proposals, left)
        except (OSError, ValueError):
            return baseline
        if extended.cases[:len(baseline.cases)] == baseline.cases:
            return extended
    return baseline


def _predict(samples, code, seeds, proposals, timeout):
    additional = list(seeds)
    items = [s for s, _ in samples.cases] + additional
    source = (code + '\n\n_trial_inputs = ' + repr(items) + '\n_candidates = ' + repr(proposals)
              + f'\n_capacity = {6 - len(additional)}\n' + _REFERENCE)
    with tempfile.TemporaryDirectory(prefix='rivet-reference-') as tmp:
        reply = Workspace(Path(tmp)).check(source, timeout=timeout, verify=True)
    if not reply['ok']:
        raise ValueError('Independent calculation did not finish. Treat it as inconclusive.')
    try:
        values, selected = json.loads(reply['output'])
    except (TypeError, ValueError, RecursionError):
        raise ValueError('Expected only the return values from reference') from None
    if (not isinstance(selected, list) or len(selected) + len(additional) > 6
            or not all(type(i) is int and 0 <= i < len(proposals) for i in selected)
            or selected != sorted(set(selected))):
        raise ValueError('Invalid sample selection')
    additional.extend(proposals[i] for i in selected)
    if (not isinstance(values, list) or len(values) != len(items) + len(selected)
            or any(not isinstance(v, str) or len(v) > _MAX_BLOCK or '\0' in v for v in values)):
        raise ValueError('Invalid reference output')
    for value in values:
        value.encode('utf-8')
    values = [s.replace('\r\n', '\n').rstrip('\n') for s in values]
    public_count = len(samples.cases) + len(samples.skipped_controls)
    indices = (n for n in range(1, public_count + 1) if n not in samples.skipped_controls)
    for i, (_, expected), observed in zip(indices, samples.cases, values[:len(samples.cases)], strict=True):
        if _lines(observed) != _lines(expected):
            raise ValueError(f'Independent calculation disagrees with public example {i}. Discard it.')
    return Samples(samples.path, tuple(zip(additional, values[len(samples.cases):], strict=True)),
                   samples.skipped_controls)


_REFERENCE = '''
import json as _json
_selected = []

def _valid(case):
    try:
        return valid_input(case) is True
    except Exception:
        return False

if _candidates and callable(globals().get('valid_input')) and all(_valid(case) for case in _trial_inputs):
    for _i, _case in enumerate(_candidates):
        if _valid(_case):
            _selected.append(_i)
            _trial_inputs.append(_case)
            if len(_selected) >= _capacity:
                break
_trial_results = []
for _case in _trial_inputs:
    _value = reference(_case)
    if type(_value) is not str or len(_value) > 4096:
        raise ValueError('Expected a short stdout string')
    _trial_results.append(_value)
for _case, _value in reversed(list(zip(_trial_inputs, _trial_results))):
    if reference(_case) != _value:
        raise ValueError('Inconsistent answers from reference')
print(_json.dumps([_trial_results, _selected], ensure_ascii=False))
'''


@dataclass(frozen=True)
class Samples:
    path: str
    cases: tuple
    skipped_controls: tuple = ()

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


_RELATION = '''
import json as _json
_seen = []
for _data, _value in _queries:
    _result = accepts(_data, _value)
    if type(_result) is not bool:
        raise ValueError('Expected a boolean')
    _seen.append(_result)
for (_data, _value), _result in reversed(list(zip(_queries, _seen))):
    if accepts(_data, _value) is not _result:
        raise ValueError('Inconsistent output validator')
print(_json.dumps(_seen))
'''


def _evaluate(code, controls, observed, timeout):
    """Keep all project files out of the checker. Revalidate controls on each replay."""
    queries = [(data, text) for data, text, _ in controls] + observed
    if timeout <= 0:
        raise ValueError('No time left to evaluate outputs')
    with tempfile.TemporaryDirectory(prefix='rivet-relation-') as tmp:
        source = code + '\n\n_queries = ' + repr(queries) + '\n' + _RELATION
        report = Workspace(Path(tmp)).check(source, timeout=timeout, verify=True)
    if not report['ok']:
        raise ValueError('Output validator did not finish consistently. Treat as inconclusive.')
    try:
        results = json.loads(report['output'])
    except (TypeError, ValueError, RecursionError):
        raise ValueError('The validator must return booleans without printing') from None
    if (not isinstance(results, list) or len(results) != len(queries)
            or any(type(value) is not bool for value in results)
            or any(results[i] != expected for i, (_, _, expected) in enumerate(controls))):
        raise ValueError('Output validator disagrees with a positive or negative control. Discard it.')
    return results[len(controls):]


def validate_witnesses(samples, code, cases, timeout):
    """Calibrate an independent admissibility predicate before launching any draft."""
    if (not isinstance(code, str) or not code.strip() or len(code) > 6000
            or not isinstance(cases, list) or not 1 <= len(cases) <= 4):
        raise ValueError('Supply a short accepts function and 1-4 new cases')
    valid = list(samples.cases)
    known = {s.rstrip('\n') for s, _ in valid}
    controls = []
    for case in cases:
        if (not isinstance(case, dict) or set(case) != {'stdin', 'valid', 'invalid'}
                or not all(isinstance(s, str) and s.strip() and len(s) <= 512 and '\0' not in s
                           for s in case.values())):
            raise ValueError('Expected three nonempty short strings in each case')
        data, yes, no = (case[k].replace('\r\n', '\n').rstrip('\n') for k in ('stdin', 'valid', 'invalid'))
        if data in known or _lines(yes) == _lines(no):
            raise ValueError('Use distinct new inputs with different valid and invalid outputs')
        known.add(data)
        valid.append((data + '\n', yes))
        controls.append((data + '\n', no, False))
    for data, answer in valid:
        controls.extend([(data, answer, True), (data, '', False), (data, answer + ' 0', False)])
    _evaluate(code, controls, [], timeout)
    return Witnesses(samples.path, tuple(s for s, _ in valid), len(samples.cases), code, tuple(controls))


@dataclass(frozen=True)
class Witnesses:
    path: str
    inputs: tuple[str, ...]
    public: int
    code: str
    controls: tuple

    def run(self, workspace, timeout, *, versions=None, remaining=None):
        end = monotonic() + timeout
        def budget():
            left = end - monotonic()
            return min(left, remaining()) if remaining else left

        report = dict(total=len(self.inputs), public=self.public, advisory=True,
                      source='independent output validator', passed=0, mismatches=[])
        observed, status = [], []
        snapshot = None
        try:
            for data in self.inputs:
                # Reuse the normal stdin adapter. Neither side receives the other's source.
                if budget() < .2:
                    raise ValueError('Deadline')
                active = {}
                script = f'_path, _data = {self.path!r}, {data.encode()!r}\n' + _RUN
                row = workspace.check(script, timeout=budget(), verify=True,
                                      expected_versions=snapshot, versions=active)
                if snapshot is not None and active != snapshot:
                    raise ValueError('Changed revision')
                snapshot = active
                actual = row['output'].rstrip('\n')
                if row['ok'] and len(actual) > _MAX_BLOCK:
                    raise ValueError('Large output')
                observed.append((data, actual if row['ok'] else ''))
                status.append(row['ok'])
            flags = _evaluate(self.code, self.controls, observed, budget())
            if not workspace.matches_snapshot(snapshot, remaining) or budget() <= 0:
                raise ValueError('Stale or late output')
        except (OSError, ValueError):
            return dict(report, error='Could not complete the output check on one project revision')
        for ok, accepted, (data, value) in zip(status, flags, observed, strict=True):
            if ok and accepted:
                report['passed'] += 1
            elif len(report['mismatches']) < 3:
                report['mismatches'].append(dict(stdin=data[:180], actual=value[:160],
                                                 reason='rejected output' if ok else 'execution failed'))
        if versions is not None:
            versions.update(snapshot or {})
        return report
