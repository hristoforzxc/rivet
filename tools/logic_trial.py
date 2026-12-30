"""Score the predeclared ZebraLogic holdout through Rivet's public offline route."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from bench import study
from . import logic_split as split, reasoning_eval as evaluation, reasoning_route as routing
from .scorecard import require

DATA = split.PATH.parent
LOCK = DATA / 'engine.json'
RESULT = DATA / 'logic-local.json'
SAMPLE = '3a2b308ea8020a29ebdcf2af5712ddeede660833033f63237ef106d0f6e3b806'
OUTCOMES = ('correct', 'incorrect', 'needs_model', 'error')


def sampling():
    plan = study._read(split.PATH)
    require(plan['id'] == SAMPLE and plan['program'] == evaluation._sha(Path(split.__file__)) and
            split.PATH.read_bytes() == study._bytes(plan) + b'\n', 'Different grid sample or judge')
    return plan


def verify_engine(engine):
    require(engine['kind'] == 'rivet-reasoning-engine' and
            engine['sources']['benchmarks/016/logic-split.json'] == evaluation._sha(split.PATH) and
            engine['sources']['tools/logic_split.py'] == sampling()['program'] and
            engine['sources']['tools/logic_trial.py'] == evaluation._sha(Path(__file__)),
            'Grid protocol or runner not bound to the engine')


def counts(outcomes):
    values = Counter(dict.fromkeys(OUTCOMES, 0))
    values.update(outcomes)
    require(set(values) == set(OUTCOMES), 'Unexpected grid outcome')
    return dict(total=sum(values.values()), local=values['correct'] + values['incorrect'], outcomes=dict(values))


def validate(result, engine):
    """Rebuild every public field. No free text, duration, answer or reference is exported."""
    plan = sampling()
    verify_engine(engine)
    records = result['records']
    keys = plan['groups']['local']
    require(len(records) == len(keys) == 750, 'Incomplete holdout')
    buckets = {size: [] for size in split.SIZES}
    expected = []
    for i, (record, task) in enumerate(zip(records, keys, strict=True)):
        size = split.SIZES[i % len(split.SIZES)]
        outcome = record['outcome']
        require(isinstance(outcome, str) and outcome in OUTCOMES, 'Unrecognized outcome')
        expected.append(dict(task=task, stratum=size, outcome=outcome))
        buckets[size].append(outcome)
    summary = counts(r['outcome'] for r in expected)
    rebuilt = study._seal(dict(schema=1, kind='grid-exact-local', plan=plan['id'], engine=engine['id'],
                               version=engine['version'], summary=summary, records=expected))
    require(study._bytes(rebuilt) == study._bytes(result), 'Grid result does not match protocol, order or totals')
    return dict(id=rebuilt['id'], plan=plan['id'], engine=engine['id'], version=engine['version'],
                summary=summary, sizes={s: counts(items) for s, items in buckets.items()})


def measure(folder, lock=LOCK):
    engine = evaluation.check_lock(lock)
    verify_engine(engine)
    plan = sampling()
    rows = split.select(folder, 'local')
    summary, records = routing.measure(rows, split.grade, [])
    require(engine == evaluation.check_lock(lock), 'Changed source during grid replay')
    result = study._seal(dict(schema=1, kind='grid-exact-local', plan=plan['id'], engine=engine['id'],
                              version=engine['version'], summary=summary, records=records))
    validate(result, engine)
    return result


def report(path=RESULT, lock=LOCK):
    result = study._read(path)
    require(path.read_bytes() == study._bytes(result) + b'\n', 'Noncanonical grid result')
    return validate(result, study._read(lock))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('run', 'check', 'report'))
    p.add_argument('--data', type=Path)
    p.add_argument('--result', type=Path, default=RESULT)
    p.add_argument('--engine', type=Path, default=LOCK)
    args = p.parse_args(argv)
    if args.action != 'report':
        if not args.data:
            p.error('Provide --data with the two pinned Parquet files')
        if args.action == 'run' and args.result.exists():
            p.error('Choose a new --result file, or use check to replay')
        trial = measure(args.data, args.engine)
        if args.action == 'run':
            study._write(args.result, trial)
        require(args.result.read_bytes() == study._bytes(trial) + b'\n', 'Offline replay differs from record')
    view = report(args.result, args.engine)
    print(json.dumps(view if args.action == 'report' else dict(id=view['id'], **view['summary']), sort_keys=True))
    return 2 if view['summary']['outcomes']['error'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
