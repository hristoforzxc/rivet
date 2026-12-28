"""Pair two local routers on two untouched BBEH samples. This trial makes no API calls."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from bench import questions, study
from . import reasoning_eval as evaluation, reasoning_field as field, reasoning_route as routing
from . import reasoning_split as split
from .scorecard import exact, require

DATA = evaluation.ROOT / 'benchmarks/016'
BASE = '6de9596458e36907d983338e101cb5831c53dd93b2c73a9d180344e857dd9eb4'
SEED = 'rivet-new-local-coverage-v1'
ROUNDS = ('first', 'second')
SIZE = 16
OUTCOMES = ('correct', 'incorrect', 'needs_model', 'error')


def select(entries, exclude, strata, *, size=SIZE):
    """Choose indices without looking at answer fields. No text may occur twice."""
    seen = {e['input'].strip() for i, e in enumerate(entries) if i in exclude or e['mini']}
    available = defaultdict(list)
    for i in sorted(range(len(entries)), key=lambda x: sha256(f'{SEED}/{x}'.encode()).digest()):
        e = entries[i]
        prompt = e['input'].strip()
        if prompt not in seen:
            available[e['task']].append(i)
            seen.add(prompt)
    require(size > 0 and len(strata) == len(set(strata)) and set(available) == set(strata)
            and min(map(len, available.values())) >= len(ROUNDS)*size, 'Insufficient unused questions')
    return {name: [available[label][start*size+i] for i in range(size) for label in strata]
            for start, name in enumerate(ROUNDS)}


def draw(folder):
    old = evaluation.STUDY / 'reasoning-split.json'
    require(evaluation._sha(old) == evaluation.LOCKED_SPLIT, 'Original split changed')
    earlier = json.loads(old.read_bytes())
    require(earlier == split.protocol(folder), 'Source or earlier sample changed')
    data = json.loads(questions._check('bbeh.json', (folder/'bbeh.json').read_bytes()))
    used = {i for group in earlier['groups'].values() for i in group}
    prior = field.sampling()
    used.update(int(q['id'].removeprefix('bbeh-')) for q in prior['questions'])
    groups = select(data, used, earlier['strata'])
    plan = study._seal(dict(schema=1, kind='paired-local-coverage', baseline=BASE, seed=SEED, per_stratum=SIZE,
                            exclude=[evaluation.LOCKED_SPLIT, prior['id']], exclude_mini=True,
                            strata=earlier['strata'], sources=earlier['sources'], suffix=split.SUFFIX, groups=groups,
                            order='round then category', program=evaluation._sha(Path(__file__)),
                            primary='correct without a model divided by all tasks, paired across both samples',
                            secondary=['incorrect answers', 'correct divided by answered', 'model needed', 'errors'],
                            inference='one two-sided exact McNemar test across both samples on the primary metric'))
    return plan, data


def check(folder, plan_path):
    plan, data = draw(folder)
    require(plan_path.read_bytes() == study._bytes(plan) + b'\n', 'Different trial definition')
    return plan, data


def measure(folder, plan_path, lock):
    engine = evaluation.check_lock(lock)
    plan, entries = check(folder, plan_path)
    grade = evaluation.grader(folder)
    runs = {}
    for name in ROUNDS:
        rows = [questions.Question('bbeh', f'bbeh-{i}', entries[i]['task'],
                                   entries[i]['input'].strip() + split.SUFFIX, entries[i]['target'])
                for i in plan['groups'][name]]
        summary, records = routing.measure(rows, grade, [])
        runs[name] = dict(summary=summary, records=records)
    require(engine == evaluation.manifest(), 'Engine changed during the run')
    return study._seal(dict(schema=1, kind='local-coverage-result', plan=plan['id'], engine=engine['id'],
                            version=engine['version'], runs=runs))


def validate(plan, result):
    require(result['plan'] == plan['id'] and set(result['runs']) == set(ROUNDS) and
            result['schema'] == 1 and result['kind'] == 'local-coverage-result', 'Invalid run metadata')
    seen = set()
    for name in ROUNDS:
        run = result['runs'][name]
        counts = Counter(dict.fromkeys(OUTCOMES, 0))
        strata = plan['strata']
        expected = plan['groups'][name]
        require(len(run['records']) == len(expected) == len(strata) * plan['per_stratum'], 'Wrong sample size')
        for pos, (i, record) in enumerate(zip(expected, run['records'], strict=True)):
            value = record['outcome']
            require(i not in seen and value in OUTCOMES and
                    record == dict(task=f'bbeh-{i}', stratum=strata[pos % len(strata)], outcome=value),
                    'Unexpected task, order or outcome')
            seen.add(i)
            counts[value] += 1
        total = dict(total=len(expected), local=counts['correct'] + counts['incorrect'], outcomes=dict(counts))
        require(study._bytes(run['summary']) == study._bytes(total), 'Inconsistent totals')


def compare(plan, baseline, candidate):
    for record in (baseline, candidate):
        validate(plan, record)
    require(baseline['engine'] == plan['baseline'] == BASE and candidate['engine'] != BASE, 'Wrong engine pair')
    wins = losses = 0
    groups = {}
    for name in ROUNDS:
        a, b = (r['runs'][name] for r in (baseline, candidate))
        groups[name] = dict(baseline=a['summary'], candidate=b['summary'])
        for before, after in zip(a['records'], b['records'], strict=True):
            was, now = before['outcome'] == 'correct', after['outcome'] == 'correct'
            wins += now and not was
            losses += was and not now
    total = sum(len(indices) for indices in plan['groups'].values())
    return dict(total=total, groups=groups, wins=wins, losses=losses, ties=total-wins-losses,
                delta_points=100*(wins-losses)/total, two_sided_p=exact(wins, losses))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('sample', 'lock', 'run', 'compare'))
    p.add_argument('--data', type=Path)
    p.add_argument('--plan', type=Path, default=DATA/'protocol.json')
    p.add_argument('--engine', type=Path, default=DATA/'engine.json')
    p.add_argument('--out', type=Path)
    p.add_argument('--check', type=Path)
    opts = p.parse_args(argv)
    if opts.action == 'compare':
        plan = study._read(opts.plan)
        require(plan['program'] == evaluation._sha(Path(__file__)), 'Trial code changed')
        candidate = study._read(DATA/'candidate.json')
        require(candidate['engine'] == study._read(opts.engine)['id'], 'Wrong candidate')
        print(json.dumps(compare(plan, study._read(DATA/'baseline.json'), candidate), sort_keys=True))
        return
    if not opts.data or bool(opts.out) == bool(opts.check):
        p.error('Use --data with exactly one of --out or --check')
    if opts.action == 'sample':
        result = draw(opts.data)[0]
    elif opts.action == 'lock':
        check(opts.data, opts.plan)
        result = evaluation.manifest()
    else:
        result = measure(opts.data, opts.plan, opts.engine)
        validate(study._read(opts.plan), result)
    if opts.out:
        opts.out.parent.mkdir(exist_ok=True, parents=True)
        study._write(opts.out, result)
    else:
        require(opts.check.read_bytes() == study._bytes(result) + b'\n', 'Replay mismatch')
    print(opts.action, result['id'])


if __name__ == '__main__':
    main()
