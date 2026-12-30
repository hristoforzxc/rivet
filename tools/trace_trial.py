"""Run both complete output-prediction releases offline. The runner never executes tasks or contacts a model."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from bench import study
from . import reasoning_eval as evaluation, reasoning_route as routing, trace_protocol as trace
from .scorecard import require

DATA = trace.PATH.parent
LOCK = DATA / 'engine.json'
RESULT = DATA / 'trace-local.json'
PLAN = '6b67c3ccd961ee6a6ab80bf252071b1ffc8757be407c305b3a556d186d26feb5'
OUTCOMES = ('correct', 'incorrect', 'needs_model', 'error')


def sampling(engine):
    plan = study._read(trace.PATH)
    require(plan['id'] == PLAN and plan['sources'] == trace.SOURCES and
            trace.PATH.read_bytes() == study._bytes(plan) + b'\n', 'Unexpected Python task plan')
    sources = engine['sources']
    require(engine['kind'] == 'rivet-reasoning-engine' and
            sources['tools/trace_protocol.py'] == plan['program'] == evaluation._sha(Path(trace.__file__)) and
            sources['tools/trace_trial.py'] == evaluation._sha(Path(__file__)) and
            sources['benchmarks/016/trace-plan.json'] == evaluation._sha(trace.PATH),
            'Program, plan or evaluator changed since freeze')
    return plan


def count(outcomes):
    counts = Counter(dict.fromkeys(OUTCOMES, 0))
    counts.update(outcomes)
    require(set(counts) == set(OUTCOMES), 'Unknown outcome')
    return dict(total=sum(counts.values()), local=counts['correct'] + counts['incorrect'], outcomes=dict(counts))


def build(engine, records):
    plan = sampling(engine)
    require(len(records) == len(plan['questions']), 'Incomplete task list')
    suites = {key: [] for key in trace.SOURCES}
    distinct = {key: {} for key in trace.SOURCES}
    expected = []
    for q, row in zip(plan['questions'], records, strict=True):
        suite, outcome = q['suite'], row['outcome']
        require(type(outcome) is str and outcome in OUTCOMES, 'Unknown Python result')
        suites[suite].append(outcome)
        distinct[suite].setdefault(q['sha256'], outcome)
        expected.append(dict(task=q['id'], stratum=suite, outcome=outcome))
    require(study._bytes(records) == study._bytes(expected), 'Wrong task order or unexpected details')
    summary = {}
    for key, source in trace.SOURCES.items():
        require(len(suites[key]) == source['rows'] and len(distinct[key]) == source['distinct'],
                'Unexpected count or duplicate prompt')
        summary[key] = dict(all=count(suites[key]), distinct=count(distinct[key].values()))
    return study._seal(dict(schema=1, kind='typed-python-output-local', engine=engine['id'], version=engine['version'],
                            plan=plan['id'], summary=summary, records=expected))


def validate(result, engine):
    rebuilt = build(engine, result['records'])
    require(study._bytes(rebuilt) == study._bytes(result), 'Unexpected evaluation totals or identity')
    return {k: v for k, v in rebuilt.items() if k != 'records'}


def measure(folder, lock=LOCK):
    engine = evaluation.check_lock(lock)
    plan = sampling(engine)
    require(trace.check(folder) == plan, 'Input mismatch')
    rows = list(trace.inventory(folder, labels=True))
    require(trace.protocol(rows) == plan, 'Mismatch with and without labels')
    totals, records = routing.measure(rows, trace.grade, [])
    require(totals == count(r['outcome'] for r in records), 'Inconsistent trial totals')
    require(engine == evaluation.check_lock(lock), 'Software changed during evaluation')
    return build(engine, records)


def report(path=RESULT, lock=LOCK):
    result = study._read(path)
    require(path.read_bytes() == study._bytes(result) + b'\n', 'Noncanonical trial file')
    return validate(result, study._read(lock))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'check', 'report'))
    parser.add_argument('--data', type=Path)
    parser.add_argument('--result', type=Path, default=RESULT)
    parser.add_argument('--engine', type=Path, default=LOCK)
    args = parser.parse_args(argv)
    if args.action != 'report':
        if not args.data:
            parser.error('Use --data with the two pinned releases')
        if args.action == 'run' and args.result.exists():
            parser.error('Choose a new result file or replay with check')
        new = measure(args.data, args.engine)
        if args.action == 'run':
            study._write(args.result, new)
        if args.result.read_bytes() != study._bytes(new) + b'\n':
            old = study._read(args.result)
            validate(old, study._read(args.engine))
            changed = [r['task'] for r, s in zip(old['records'], new['records'], strict=True) if r != s]
            raise ValueError(f'Python replay mismatch on {len(changed)} rows. Differences: {changed}')
    view = report(args.result, args.engine)
    print(json.dumps(view, sort_keys=True))
    return 2 if any(row['all']['outcomes']['error'] for row in view['summary'].values()) else 0


if __name__ == '__main__':
    raise SystemExit(main())
