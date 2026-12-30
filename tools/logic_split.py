"""Freeze disjoint grid puzzles by ID before evaluating complete, ordered answers."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.request import urlopen

from bench import questions, study
from .scorecard import require


SEED = 'rivet-logic-grid-v1'
ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / 'benchmarks/016/logic-split.json'
ORIGIN = 'https://huggingface.co/datasets/'
SOURCE = {
    'ZebraLogicBench-grid_mode-test-00000-of-00001.parquet': dict(
        owner='allenai/ZebraLogicBench', revision='2f94a445d7079f20146f5443e2606049de8543e0',
        size=324151, sha256='0886953f65988c2c14965192e8df0abf345dd84a31657bdb4f78fdf004907bc6'),
    'ZebraLogic-grid_mode-test-00000-of-00001.parquet': dict(
        owner='WildEval/ZebraLogic', revision='0a473f5a0054835754ed156d5a79c6ce27178bb1',
        size=345826, sha256='545cd5cce9c54575c7f74769b8f1250b8bb94f5745519c83b99b8db01f95924d'),
}
REQUEST = ('Return only a JSON array of rows in house order, with no header. In each row give the house '
           'number as a string followed by the values in the listed category order. Use the exact listed spelling.')
SIZES = tuple(f'{n}*{m}' for n in range(2, 7) for m in range(2, 7))
PER_SIZE = dict(development=4, clients=2, local=30, unused=4)


def _check(blob, spec):
    require(len(blob) == spec['size'] and sha256(blob).hexdigest() == spec['sha256'], 'Source checksum mismatch')


def fetch(folder):
    folder.mkdir(exist_ok=True, parents=True)
    for name, spec in SOURCE.items():
        path = folder / name
        if not path.exists():
            url = f"{ORIGIN}{spec['owner']}/resolve/{spec['revision']}/grid_mode/test-00000-of-00001.parquet"
            with urlopen(url, timeout=90) as response:
                blob = response.read(spec['size'] + 1)
            _check(blob, spec)
            with path.open('xb') as handle:
                handle.write(blob)
        _check(path.read_bytes(), spec)


def inventory(folder):
    """Read metadata and prompts only. Even preview exclusion must not rely on an answer."""
    import duckdb

    copies = []
    for name, spec in SOURCE.items():
        path = folder / name
        _check(path.read_bytes(), spec)
        copies.append(duckdb.read_parquet(str(path)).project('id, size, puzzle').fetchall())
    rows, labeled = copies
    require(rows == labeled and len(rows) == len({q[2].strip() for q in rows}) == 1000,
            'The two releases must contain the same ordered set of 1000 distinct questions')
    return rows


def split(items):
    buckets = defaultdict(list)
    require(len({t for t, _ in items}) == len(items) == 1000, 'Bad question count or duplicate ID')
    preview = {t for t, _ in items[:16]}
    for task, size in items:
        require(re.fullmatch(r'lgp-test-[2-6]x[2-6]-[0-9]{1,2}', task) and size.replace('*', 'x') == task.split('-')[2],
                'Unrecognized size or ID')
        buckets[size].append(task)
    require(set(buckets) == set(SIZES) and all(len(b) == 40 for b in buckets.values()), 'Unexpected strata')
    groups = {k: {} for k in PER_SIZE}
    for size in SIZES:
        ranked = sorted(buckets[size], key=lambda t: sha256(f'{SEED}/{t}'.encode()).digest())
        eligible = [t for t in ranked[4:] if t not in preview]
        require(len(eligible) >= 32, 'Insufficient unexposed tasks')
        groups['development'][size] = ranked[:4]
        groups['clients'][size] = eligible[:2]
        groups['local'][size] = eligible[2:32]
        groups['unused'][size] = [t for t in ranked[4:] if t not in eligible[:32]]
    # Interleave sizes in a fixed order so a partial run spans all difficulties.
    return {name: [rows[size][i] for i in range(PER_SIZE[name]) for size in SIZES]
            for name, rows in groups.items()}


def prompt(puzzle):
    return puzzle.strip() + '\n\n' + REQUEST


def grade(answer, reference):
    """One point for a complete table. No trimming, recasing, coercion or partial credit."""
    if not isinstance(answer, str) or len(answer) > 100_000:
        return False
    try:
        grid = json.loads(answer)
    except (ValueError, RecursionError):
        return False
    return grid == reference


def protocol(rows):
    groups = split([(task, size) for task, size, _ in rows])
    return study._seal(dict(
        schema=1, kind='zebralogic-grid-mode-exact-rows', sources=SOURCE, seed=SEED,
        program=sha256(Path(__file__).read_bytes()).hexdigest(), request=REQUEST, groups=groups,
        sizes=SIZES, per_size=PER_SIZE, preview_excluded_from_scoring=16,
        questions={t: sha256(prompt(q).encode()).hexdigest() for t, _, q in rows},
        metric='JSON rows exactly equal to the reference, all houses and attributes, strings, case sensitive',
        local='Correct tables / all 750 tasks via local-first with no provider. Fallback and errors score zero.',
        clients=dict(products=['rivet', 'freehand', 'opencode', 'pi', 'deepseek'], model='gpt-6.2-sol',
                     calls=5, seconds=180, mode='compute', allow_offline=True, tasks=50,
                     primary='Exact tables on tasks scored for all five clients',
                     inference='Two-sided exact McNemar, Holm across the four comparisons to Rivet if complete',
                     secondary=['median client seconds', 'model calls', 'estimated USD per attempt and solved table'],
                     sampling='First accepted attempt, six tries for infrastructure failures, no score-based retries')))


def select(folder, group, *, plan_path=PATH):
    """Load labels only for the requested partition, never for the quarantine."""
    import duckdb

    require(group in ('development', 'local', 'clients'), 'Unknown sample')
    rows = inventory(folder)
    plan = protocol(rows)
    require(plan_path.read_bytes() == study._bytes(plan) + b'\n', 'Study definition changed')
    questions_by_id = {t: (size, prompt(p)) for t, size, p in rows}
    wanted = plan['groups'][group]
    src = folder / list(SOURCE)[1]
    with duckdb.connect() as con:
        found = con.execute('SELECT id, solution.rows FROM read_parquet(?) WHERE id IN (SELECT unnest(?))',
                            [str(src), wanted]).fetchall()
    answers = dict(found)
    require(len(found) == len(answers) and set(answers) == set(wanted), 'Unexpected label set')
    result = []
    for task in wanted:
        size, text = questions_by_id[task]
        n, m = map(int, size.split('*'))
        grid = answers[task]
        require(len(grid) == n and all(len(row) == m + 1 and row[0] == str(i) and
                all(isinstance(v, str) and v and v != '___' for v in row) for i, row in enumerate(grid, 1)),
                'Invalid reference grid')
        result.append(questions.Question('logic', task, size, text, grid))
    require(Counter(q.stratum for q in result) == dict.fromkeys(SIZES, PER_SIZE[group]), 'Unbalanced partition')
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('fetch', 'sample', 'check'))
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--plan', type=Path, default=PATH)
    args = p.parse_args(argv)
    if args.action == 'fetch':
        fetch(args.data)
        return
    plan = protocol(inventory(args.data))
    if args.action == 'sample':
        args.plan.parent.mkdir(parents=True, exist_ok=True)
        study._write(args.plan, plan)
    require(args.plan.read_bytes() == study._bytes(plan) + b'\n', 'Plan mismatch')
    print(plan['id'], {k: len(g) for k, g in plan['groups'].items()})


if __name__ == '__main__':
    main()
