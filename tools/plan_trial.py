"""Run both registered Natural Plan samples offline. Scoring follows inference."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from bench import study
from rivet import answer
from . import plan_grade, plan_split as split, reasoning_eval as evaluation, reasoning_route as routing
from .scorecard import is_hash, require


DATA = split.FILE.parent
LOCK = DATA / 'engine.json'
RESULT = DATA / 'planning-local.json'
PLAN = '3a0d1668403ed285d325d5f362d3770bef182ae3c0f51a00fb3e50f7f1f542e4'
ROUNDS = ('first', 'second')
OUTCOMES = ('correct', 'incorrect', 'needs_model', 'error')


def sampling(engine):
    plan = study._read(split.FILE)
    require(plan['id'] == PLAN and plan['program'] == evaluation._sha(Path(split.__file__)) and
            split.FILE.read_bytes() == study._bytes(plan) + b'\n', 'Natural Plan sample changed')
    require(engine['kind'] == 'rivet-reasoning-engine' and is_hash(engine['id']), 'Unexpected engine')
    for path in (Path(__file__), Path(split.__file__), Path(plan_grade.__file__), split.FILE):
        require(engine['sources'][path.resolve().relative_to(split.BASE).as_posix()] == evaluation._sha(path),
                'Planning protocol is not bound to the frozen engine')
    return plan


def inputs(folder, plan, groups):
    for suite in split.SETS:
        prompts = split.questions(folder, suite)
        for spec in plan['questions'][suite]:
            if spec['group'] not in groups:
                continue
            size, prompt = prompts[spec['task']]
            require(spec['size'] == size and sha256(prompt.encode()).hexdigest() == spec['sha256'],
                    'Source question changed')
            yield suite, spec, prompt


def predict(rows, run=routing.route):
    """The public --local-first path receives just the original question, never an ID or label."""
    records = []
    answers = {suite: {} for suite in split.SETS}
    with (patch('socket.socket.connect', side_effect=RuntimeError('Offline trial')),
          patch('subprocess.Popen', side_effect=RuntimeError('No subprocess at inference')),
          patch.object(answer, 'Client', side_effect=RuntimeError('Provider disabled'))):
        for suite, spec, prompt in rows:
            key = spec['task']
            try:
                text = run(prompt)
                if type(text) is not str or not text.strip() or len(text) > 10_000:
                    raise ValueError('Bad answer')
            except routing.NeedsModel:
                outcome = 'needs_model'
            except Exception:
                outcome = 'error'
            else:
                answers[suite][key] = text
                outcome = None
            records.append(dict(task=key, suite=suite, size=spec['size'], group=spec['group'],
                                outcome=outcome, strict=False, answer_sha256=None))
    return records, answers


def score(folder, suite, answers):
    # Each upstream script registers its own --data_path flag in absl. Run
    # unmodified, separately, and only after the last inference has returned.
    result = subprocess.run([sys.executable, '-B', '-X', 'utf8', '-m', 'tools.plan_grade',
                             str(folder.resolve()), suite], cwd=evaluation.ROOT, input=study._bytes(answers),
                            stdout=subprocess.PIPE, check=True, timeout=180)
    got = json.loads(result.stdout)
    require(set(got) == set(answers) and all(isinstance(v, list) and len(v) == 2 and
            all(type(b) is bool for b in v) for v in got.values()), 'Wrong grading response')
    return got


def count(rows):
    counts = Counter(dict.fromkeys(OUTCOMES, 0))
    counts.update(row['outcome'] for row in rows)
    return dict(total=len(rows), strict=sum(row['strict'] for row in rows), outcomes=dict(counts))


def build(plan, engine, records, groups=ROUNDS):
    require(groups in (ROUNDS, ('development',)), 'No reserve or ad hoc groups')
    expected = []
    summaries = {}
    cursor = 0
    for suite in split.SETS:
        start = cursor
        for q in plan['questions'][suite]:
            if q['group'] not in groups:
                continue
            require(cursor < len(records), 'Missing trial row')
            row = records[cursor]
            outcome, strict, digest = row['outcome'], row['strict'], row['answer_sha256']
            require(outcome in OUTCOMES and type(strict) is bool, 'Unknown grade')
            if outcome in ('correct', 'incorrect'):
                require(is_hash(digest), 'No answer receipt')
            else:
                require(not strict and digest is None, 'An unanswered question received credit')
            expected.append(dict(task=q['task'], size=q['size'], suite=suite, group=q['group'],
                                 outcome=outcome, strict=strict, answer_sha256=digest))
            cursor += 1
        rows = expected[start:cursor]
        summaries[suite] = dict(all=count(rows),
                                groups={g: count([r for r in rows if r['group'] == g]) for g in groups},
                                sizes={k: count([r for r in rows if r['size'] == k]) for k in split.STRATA[suite]})
    require(cursor == (3240 if groups == ROUNDS else 180) and study._bytes(records) == study._bytes(expected),
            'Task, ordering, coverage or schema mismatch')
    return study._seal(dict(schema=1, kind='natural-plan-local', engine=engine['id'], version=engine['version'],
                            plan=plan['id'], groups=list(groups), summary=summaries, records=expected))


def measure(folder, lock=LOCK, *, development=False):
    groups = ('development',) if development else ROUNDS
    engine = evaluation.manifest() if development else evaluation.check_lock(lock)
    plan = sampling(engine)
    require(study._bytes(plan) == study._bytes(split.verify(folder)), 'Input split changed')
    records, answers = predict(inputs(folder, plan, groups))
    grades = {suite: score(folder, suite, answers[suite]) for suite in split.SETS}
    for row in records:
        if row['outcome'] is None:
            suite, key = row['suite'], row['task']
            passed, strict = grades[suite][key]
            digest = sha256(answers[suite][key].encode()).hexdigest()
            row.update(outcome='correct' if passed else 'incorrect', strict=strict, answer_sha256=digest)
    require(engine == (evaluation.manifest() if development else evaluation.check_lock(lock)),
            'Software changed during trial')
    return build(plan, engine, records, groups)


def report(path=RESULT, lock=LOCK):
    engine = study._read(lock)
    result = study._read(path)
    rebuilt = build(sampling(engine), engine, result['records'])
    require(path.read_bytes() == study._bytes(rebuilt) + b'\n', 'Unexpected results, metadata or totals')
    return {k: v for k, v in rebuilt.items() if k != 'records'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('development', 'lock', 'run', 'check', 'report'))
    parser.add_argument('--data', type=Path)
    parser.add_argument('--result', type=Path, default=RESULT)
    parser.add_argument('--engine', type=Path, default=LOCK)
    args = parser.parse_args(argv)
    if args.action != 'report' and not args.data:
        parser.error('Provide the pinned checkout with --data')
    if args.action == 'lock':
        engine = evaluation.manifest()
        require(study._bytes(sampling(engine)) == study._bytes(split.verify(args.data)), 'Invalid plan')
        study._write(args.engine, engine)
        print(evaluation.check_lock(args.engine)['id'])
        return 0
    if args.action == 'development':
        result = measure(args.data, development=True)
    else:
        if args.action in ('run', 'check'):
            if args.action == 'run' and args.result.exists():
                parser.error('Use check to replay an existing result')
            trial = measure(args.data, args.engine)
            if args.action == 'run':
                study._write(args.result, trial)
            require(args.result.read_bytes() == study._bytes(trial) + b'\n', 'Replay differs from the sealed record')
        result = report(args.result, args.engine)
    print(result['id'])
    for name, summary in result['summary'].items():
        print(name, summary['all'], summary['groups'])
    return 2 if any(s['all']['outcomes']['error'] for s in result['summary'].values()) else 0


if __name__ == '__main__':
    raise SystemExit(main())
