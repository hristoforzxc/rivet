"""Public Natural Plan split. Assignment uses only zero-shot prompts and problem sizes."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

from bench import study
from .scorecard import require


BASE = Path(__file__).resolve().parents[1]
FILE = BASE / 'benchmarks/017/planning.json'
REPO = 'google-deepmind/natural-plan'
REVISION = 'ca76db336072ff8931db43bc1ca8d381038cf073'
SOURCES = {
    'data/calendar_scheduling.json': (6660095, '3f34ff275b22202e16f750560f39805860378ba30f4e15cd80cf37986bcd484d'),
    'data/meeting_planning.json': (23857401, 'cabd5537667e97d15faf0c3f0187b8eefc720abf0e03fedf8e52dd01c596d53a'),
    'data/trip_planning.json': (18989726, '15c4755daec9433115f3a9f0dfdca5edafd4a10a7f51b742315eee65c6281e08'),
    'evaluate_calendar_scheduling.py': (3521, '94ac5d86ef051fd54cb3eb765dd3f82900cc2f047a6484c245566d555c7581ea'),
    'evaluate_meeting_planning.py': (8274, '0227d6ecefe48881e25b073127681c48e0835f837c77bea354f9b3aaa959c5a8'),
    'evaluate_trip_planning.py': (4573, 'a4544b15abab82caa0dd65ea2706f6df19a93b7128792ecb5ffd5acc0bfccd13'),
}
SETS = ('calendar_scheduling', 'meeting_planning', 'trip_planning')
SEED = 'rivet-itinerary-1/'
GROUPS = {'development': 5, 'first': 45, 'second': 45, 'reserve': 5}
STRATA = {
    SETS[0]: {f'{d}d-{n}p': 100 for d in range(1, 6) for n in range(2, 8) if d == 1 or n == 2},
    SETS[1]: {f'{n}p': 100 for n in range(1, 11)},
    SETS[2]: {f'{n}c': 200 for n in range(3, 11)},
}


def check(blob, path):
    size, digest = SOURCES[path]
    require(len(blob) == size and sha256(blob).hexdigest() == digest, 'Unexpected Natural Plan input: ' + path)
    return blob


def load(root, path):
    return check((root / path).read_bytes(), path)


def fetch(root):
    for name, (size, _) in SOURCES.items():
        dest = root / name
        if not dest.exists():
            with urlopen(f'https://raw.githubusercontent.com/{REPO}/{REVISION}/{name}', timeout=90) as response:
                blob = check(response.read(size + 1), name)
            dest.parent.mkdir(exist_ok=True, parents=True)
            with dest.open('xb') as output:
                output.write(blob)
        load(root, name)


def source(root, suite):
    return json.loads(load(root, f'data/{suite}.json'))


def questions(root, suite):
    """The source release also contains solutions. Project strictly to ID, dimensions and the raw question."""
    tasks = {}
    for key, row in source(root, suite).items():
        if suite == SETS[0]:
            size = f"{int(row['num_days'])}d-{int(row['num_people'])}p"
        elif suite == SETS[1]:
            size = f"{int(row['num_people'])}p"
        else:
            size = f"{int(row['num_cities'])}c"
        tasks[key] = (size, row['prompt_0shot'])
    require(Counter(size for size, _ in tasks.values()) == STRATA[suite], 'Unexpected dimensions')
    return tasks


def split(suite, questions_by_id):
    ranked = defaultdict(list)
    require(len(questions_by_id) == len({p.strip() for _, p in questions_by_id.values()}), 'Repeated prompt')
    for key, (size, prompt) in questions_by_id.items():
        ranked[size].append((sha256((SEED + prompt).encode()).hexdigest(), key))
    require({k: len(v) for k, v in ranked.items()} == STRATA[suite], 'Unexpected group counts')
    rows = []
    for size, count in STRATA[suite].items():
        names = [key for _, key in sorted(ranked[size])]
        start = 0
        for group, percent in GROUPS.items():
            stop = start + count * percent // 100
            for key in names[start:stop]:
                prompt = questions_by_id[key][1]
                rows.append(dict(task=key, size=size, group=group, sha256=sha256(prompt.encode()).hexdigest()))
            start = stop
        require(start == count, 'Unassigned tasks')
    return rows


def protocol(root):
    for name in SOURCES:
        if name.endswith('.py'):
            load(root, name)
    tasks = {name: split(name, questions(root, name)) for name in SETS}
    require(len({q['sha256'] for rows in tasks.values() for q in rows}) == 3600, 'Duplicate across releases')
    return study._seal(dict(
        schema=1, kind='natural-plan-zero-shot-local', repository=REPO, revision=REVISION,
        sources=SOURCES, seed=SEED, program=sha256(Path(__file__).read_bytes()).hexdigest(),
        selection='Rank by SHA-256(seed + prompt_0shot) within each dimension. No answers or predictions.',
        percent_by_rank=list(GROUPS.items()), questions=tasks,
        input='Unmodified prompt_0shot only. No few-shot examples, locations table, constraints, durations or labels.',
        runner='Rivet local-first without a provider, network or subprocesses during inference.',
        primary='Per-suite solve rate across first and second. No output, timeout, error and fallback score zero. '
                'Use the pinned evaluators for typed day and time, number of valid visits, and ordered city stays.',
        secondary='Separate first and second samples and difficulty strata. Also count full consistency of '
                  'times, routes and durations in complete plans, in addition to upstream grading.',
        reserve='Not used in local scoring. Any comparison with other harnesses requires a separate protocol.',
    ))


def verify(root):
    plan = protocol(root)
    require(FILE.read_bytes() == study._bytes(plan) + b'\n', 'Selection differs from the public plan')
    return plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('fetch', 'check', 'freeze'))
    parser.add_argument('--data', required=True, type=Path)
    args = parser.parse_args(argv)
    if args.action == 'fetch':
        fetch(args.data)
    if args.action == 'freeze':
        FILE.parent.mkdir(exist_ok=True, parents=True)
        study._write(FILE, protocol(args.data))
    plan = verify(args.data)
    print(plan['id'])
    for name, rows in plan['questions'].items():
        print(name, dict(Counter(q['group'] for q in rows)))


if __name__ == '__main__':
    main()
