"""Measure detection of generated faults on finite, exhaustively checked toy domains."""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import inspect
from itertools import product
import json
from pathlib import Path

from rivet import evidence, reference


@dataclass(frozen=True)
class Task:
    name: str
    algorithm: str
    domain: tuple
    constraint: str


def tasks():
    arrays = tuple((a,) for n in range(5) for a in product(range(-2, 3), repeat=n))
    texts = tuple((''.join(s),) for n in range(6) for s in product('abc', repeat=n))
    array = 'len(a) <= 4 and all(-2 <= x <= 2 for x in a)'
    text = 'len(a) <= 5 and set(a) <= set("abc")'
    yield Task('ascending runs', '''def reference(a):
    n = 0
    run = 0
    for i, x in enumerate(a):
        if i > 0 and x > a[i-1]:
            run += 1
        else:
            run = 1
        n = max(n, run)
    return n
''', arrays, array)
    yield Task('count inversions', '''def reference(a):
    return sum(x > y for i, x in enumerate(a) for y in a[i+1:])
''', arrays, array)
    yield Task('max subarray allowing empty', '''def reference(a):
    best = current = 0
    for x in a:
        current = max(0, current + x)
        best = max(best, current)
    return best
''', arrays, array)
    yield Task('count bounded pairs', '''def reference(a, k):
    return sum(x + y <= k for i, x in enumerate(a) for y in a[:i])
''', tuple((a, k) for a, in arrays for k in range(-3, 4)), array + ' and -3 <= k <= 3')
    yield Task('palindromic substrings', '''def reference(a):
    count = 0
    for i in range(len(a)):
        for j in range(i + 1, len(a) + 1):
            word = a[i:j]
            count += word == word[::-1]
    return count
''', texts, text)
    yield Task('adjacent transitions', '''def reference(a):
    return sum(a[i] != a[i-1] for i in range(1, len(a)))
''', texts, text)
    yield Task('interval overlap length', '''def reference(left, right, start, end):
    return max(0, min(right, end) - max(left, start))
''', tuple((a, b, c, d) for a, b, c, d in product(range(-3, 4), repeat=4) if a <= b and c <= d),
               '-3 <= left <= right <= 3 and -3 <= start <= end <= 3')


_SWAPS = ((ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq), (ast.Add, ast.Sub), (ast.And, ast.Or))


def variants(source):
    """Apply one operator, integer or min/max change at each eligible source position."""
    tree = ast.parse(source)
    seen = {ast.unparse(tree)}
    for node in list(ast.walk(tree)):
        changes = []
        if isinstance(node, ast.Constant) and type(node.value) is int:
            changes.extend(('value', delta + node.value) for delta in (-1, 1))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ('min', 'max'):
            changes.append(('func', ast.Name('max' if node.func.id == 'min' else 'min', ast.Load())))
        elif isinstance(node, (ast.BinOp, ast.AugAssign, ast.BoolOp, ast.Compare)):
            is_compare = isinstance(node, ast.Compare)
            if is_compare and len(node.ops) != 1:
                raise ValueError('Use a single comparison per expression')
            op = type(node.ops[0] if is_compare else node.op)
            for family in _SWAPS:
                if op in family:
                    changes.extend(('ops', [cls()]) if is_compare else ('op', cls()) for cls in family if cls != op)
        for field, new in changes:
            old = getattr(node, field)
            setattr(node, field, new)
            edited = ast.unparse(tree)
            setattr(node, field, old)
            if edited not in seen:
                seen.add(edited)
                yield edited


def _function(source):
    # The source comes exclusively from the seven bundled functions above.
    ns = {}
    exec(compile(source, '<reference-check>', 'exec'), ns)
    return ns['reference']


def _fails(fn, args, expected):
    try:
        return evidence._expectation(fn(*args)) != evidence._expectation(expected)
    except (IndexError, ValueError, TypeError, ArithmeticError):
        return True


def detection(task, repeats, *, require_growth=False):
    correct = _function(task.algorithm)
    answers = {a: correct(*a) for a in task.domain}
    bad_sets = []
    for source in variants(task.algorithm):
        mutant = _function(source)
        bad_sets.append({args for args, y in answers.items() if _fails(mutant, args, y)})
    faults = [fault for fault in bad_sets if fault]
    counts = Counter()
    for i in range(repeats):
        prefix = f'rivet-reference-1/{i}/{task.name}/'
        sample = sorted(answers, key=lambda args: sha256((prefix + repr(args)).encode()).digest())
        controls, seeds = sample[:2], sample[2:6]
        subject = evidence.Examples('solver.py', 'solver', 'reference',
                                    tuple((a, {}, answers[a]) for a in controls), inspect.signature(correct))
        code = task.algorithm.rstrip() + '\ndef cases(): return ' + repr(seeds) + '\n'
        guard = f'def valid_case{inspect.signature(correct)}: return ' + task.constraint
        # Measure expansion independently of machine load. The runtime can
        # legitimately fall back to its original seeds after a worker timeout.
        expanded = reference.predict(subject, code + guard, 30)
        extra = set()
        for args, kwargs, y in expanded.cases:
            if kwargs or args not in answers or answers[args] != y or args in controls:
                raise ValueError('Expansion changed an answer or left the domain')
            extra.add(args)
        if not set(seeds) <= extra or len(extra) != len(expanded.cases):
            raise ValueError('Lost a seed or duplicated a case')
        if require_growth and extra == set(seeds):
            raise ValueError(f'No expansion in {task.name}, repeat {i + 1}. Check the local worker.')
        base = set(controls + seeds)
        augmented = set(controls) | extra
        counts.update(trials=len(faults), original_cases=len(base), expanded_cases=len(augmented),
                      controls_detected=sum(not fault.isdisjoint(controls) for fault in faults),
                      original_detected=sum(not fault.isdisjoint(base) for fault in faults),
                      expanded_detected=sum(not fault.isdisjoint(augmented) for fault in faults))
    return dict(domain=len(answers), mutations=len(bad_sets), distinguishable=len(faults), **counts)


def measure(repeats=16):
    by_task = {t.name: detection(t, repeats, require_growth=True) for t in tasks()}
    totals = Counter()
    for row in by_task.values():
        totals.update(row)
    files = (Path(__file__), Path(reference.__file__), Path(evidence.__file__))
    return dict(kind='synthetic reference expansion diagnostic', repetitions=repeats, tasks=by_task,
                totals=dict(totals), sources={f.name: sha256(f.read_bytes()).hexdigest() for f in files})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    output = parser.add_mutually_exclusive_group()
    output.add_argument('--check', type=Path)
    output.add_argument('--out', type=Path)
    args = parser.parse_args()
    result = measure()
    if args.out:
        with args.out.open('x', encoding='utf-8', newline='\n') as out:
            out.write(json.dumps(result, sort_keys=True, indent=2) + '\n')
    if args.check:
        expected = json.loads(args.check.read_bytes())
        if expected != result:
            changed = [key for key in result if key not in expected or expected[key] != result[key]]
            raise SystemExit('Replayed results differ in ' + ', '.join(changed or ['unexpected fields']))
    print(json.dumps(result['totals'], sort_keys=True))


if __name__ == '__main__':
    main()
