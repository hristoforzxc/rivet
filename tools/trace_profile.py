"""Alternate two Rivet revisions on fixed in-memory Python tasks. No network or provider."""

from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter_ns
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
BEFORE = '2beda77f1648fef3148b77663472deaf2a99e206'
AFTER = 'f75ba8586c55ef0fe986186dd1e817824e18e4bf'
CASES = {
    'read': ('''total = 0
for i in range(len(a)):
    total += a[i]
return total''', 1000, sum(range(1000))),
    'write': ('''for i in range(len(a)):
    a[i] += 1
return sum(a)''', 500, sum(range(1, 501))),
    'append': ('''b = []
for i in a:
    b.append(i)
return sum(b)''', 500, sum(range(500))),
    'mapping': ('''d = {}
for i in a:
    d[i] = i + 1
return sum(d.values())''', 500, sum(range(1, 501))),
    'control': ('''s = 0
for i in a:
    s += i
return s''', 1000, sum(range(1000))),
}


def program(case):
    body, length, expected = CASES[case]
    code = 'def check(a):\n    ' + body.replace('\n', '\n    ') + f'\ncheck(list(range({length})))'
    return code, str(expected)


def run_one(root, order):
    sys.path.insert(0, str(root))
    from rivet.python_trace import Trace
    for name in order:
        code, expected = program(name)
        start = perf_counter_ns()
        value = Trace().run(code)
        elapsed = perf_counter_ns() - start
        if value != expected:
            raise ValueError(f'Incorrect result for {name}')
        print(name, elapsed)


def checkout(revision, root):
    data = subprocess.check_output(['git', 'archive', '--format=zip', revision, '--', 'rivet'], cwd=ROOT)
    with ZipFile(BytesIO(data)) as archive:
        archive.extractall(root)


def summarize(report):
    if (report['before'] != BEFORE or report['after'] != AFTER or type(report['rounds']) is not int
            or not 2 <= report['rounds'] <= 50 or set(report['nanoseconds']) != set(CASES)
            or report['cases'] != {name: sha256(program(name)[0].encode()).hexdigest() for name in CASES}):
        raise ValueError('Different cases, revisions or design')
    summary = {}
    for name, pair in report['nanoseconds'].items():
        if (set(pair) != {BEFORE, AFTER} or any(len(row) != report['rounds'] or
                not all(type(t) is int and t > 0 for t in row) for row in pair.values())):
            raise ValueError('Invalid time series')
        old, new = median(pair[BEFORE]), median(pair[AFTER])
        summary[name] = (old / 1e6, new / 1e6, old / new)
    if {name: row[2] for name, row in summary.items()} != report['median_speedup']:
        raise ValueError('Ratio does not match observations')
    return summary


def measure(rounds):
    samples = {key: {rev: [] for rev in (BEFORE, AFTER)} for key in CASES}
    with tempfile.TemporaryDirectory() as tmp:
        for rev in (BEFORE, AFTER):
            checkout(rev, Path(tmp) / rev)
        for row in range(rounds):
            order = list(CASES)
            offset = row % len(order)
            order = order[offset:] + order[:offset]
            for rev in ((AFTER, BEFORE) if row % 2 else (BEFORE, AFTER)):
                args = [sys.executable, '-I', '-B', str(Path(__file__).resolve()), '--worker', str(Path(tmp) / rev), *order]
                lines = subprocess.check_output(args, cwd=tmp, text=True, timeout=60).splitlines()
                for name, line in zip(order, lines, strict=True):
                    actual, elapsed = line.split()
                    if actual != name or int(elapsed) <= 0:
                        raise ValueError('Invalid observation')
                    samples[name][rev].append(int(elapsed))
    return dict(before=BEFORE, after=AFTER, python=sys.version.split()[0], rounds=rounds,
                cases={name: sha256(program(name)[0].encode()).hexdigest() for name in CASES},
                nanoseconds=samples, median_speedup={name: median(pair[BEFORE]) / median(pair[AFTER])
                                                     for name, pair in samples.items()})


def main():
    if sys.argv[1:2] == ['--worker']:
        run_one(Path(sys.argv[2]), sys.argv[3:])
        return
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rounds', type=int, default=10, choices=range(2, 51))
    p.add_argument('--out', type=Path)
    p.add_argument('--check', type=Path)
    args = p.parse_args()
    if args.check:
        if args.out:
            p.error('Choose either --out or --check')
        print(json.dumps(summarize(json.loads(args.check.read_bytes())), sort_keys=True))
        return
    if args.out and args.out.exists():
        p.error('Use a fresh path for the observations')
    report = measure(args.rounds)
    summarize(report)
    if args.out:
        with args.out.open('x', encoding='utf-8', newline='\n') as file:
            print(json.dumps(report, sort_keys=True, separators=(',', ':')), file=file)
    print(json.dumps(report['median_speedup'], sort_keys=True))


if __name__ == '__main__':
    main()
