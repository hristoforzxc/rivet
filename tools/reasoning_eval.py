"""Measure local calculation coverage, including every missing or incorrect answer."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

from bench import panel_plan, questions, study
from rivet import __version__, calculation
from . import reasoning_split as split


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / 'benchmarks/015'
LOCKED_SPLIT = 'a9a8226a5a036863632ded888af552b1c441679214569ada6f04d5315ebbc133'
OUTCOMES = ('correct', 'incorrect', 'partial', 'abstained', 'error')


def _sha(path):
    return sha256(path.read_bytes()).hexdigest()


def manifest(root=ROOT):
    sources = panel_plan.sources(root)
    scripts = set((root / 'tools').glob('reasoning_*.py'))
    scripts.update((root / 'tools').glob('transfer_*.py'))
    if (root / 'tools/logic_split.py').is_file():
        scripts.update(root / 'tools' / name for name in ('logic_split.py', 'logic_trial.py', 'logic_field.py',
                                                          'local_trial.py'))
        scripts.add(root / 'benchmarks/016/logic-split.json')
    if (root / 'tools/trace_protocol.py').is_file():
        scripts.update((root / 'tools/trace_protocol.py', root / 'tools/trace_trial.py',
                        root / 'tools/trace_field.py', root / 'benchmarks/016/trace-plan.json',
                        root / 'benchmarks/016/trace-compare.json'))
    if (root / 'tools/transfer_split.py').exists():
        scripts.update((root / 'benchmarks/013/plan.json', root / 'benchmarks/015/transfer-split.json'))
    if (root / 'tools/plan_trial.py').is_file():
        scripts.update(root / 'tools' / name for name in ('plan_split.py', 'plan_trial.py', 'plan_grade.py'))
        scripts.add(root / 'benchmarks/017/planning.json')
        if (root / 'tools/plan_field.py').is_file():
            scripts.update((root / 'tools/plan_field.py', root / 'benchmarks/017/planning-compare.json'))
    if (root / 'tools/reasoning_field_split.py').exists():
        scripts.add(root / 'benchmarks/015/routing-split.json')
    scripts.update(root / 'tools' / (name + '.py') for name in ('panel_data', 'panel_export', 'scorecard'))
    for path in sorted(scripts):
        if path.is_symlink() or not path.is_file():
            raise ValueError('Expected regular evaluation source files')
        sources[path.relative_to(root).as_posix()] = _sha(path)
    return study._seal(dict(schema=1, kind='rivet-reasoning-engine', version=__version__,
                            sources=sources, split_sha256=LOCKED_SPLIT))


def check_lock(path, root=ROOT):
    expected = manifest(root)
    if path.read_bytes() != study._bytes(expected) + b'\n':
        raise ValueError('The calculation engine or evaluation procedure changed since the lock')
    return expected


def inventory(data, group, plan_path=STUDY / 'reasoning-split.json'):
    if group not in split.GROUPS or _sha(plan_path) != LOCKED_SPLIT:
        raise ValueError('Expected a predeclared sample from the original split')
    plan = json.loads(plan_path.read_bytes())
    if split.protocol(data) != plan:
        raise ValueError('The local corpus does not reproduce the declared split')
    groups, items = split.select(data)
    rows = []
    for index in groups[group]:
        item = items[index]
        if item['mini']:
            raise ValueError('A mini item crossed the split')
        prompt = item['input'].strip() + split.SUFFIX
        rows.append(questions.Question('bbeh', f'bbeh-{index}', item['task'], prompt, item['target']))
    if (len({q.prompt for q in rows}) != len(rows) and group != 'development'
            or Counter(q.stratum for q in rows) != dict.fromkeys(plan['strata'], split.GROUPS[group])):
        raise ValueError('Invalid stratum sizes or duplicate questions')
    return rows


def grader(data):
    return questions._module(data, 'bbeh-evaluate.py.txt', 'bbeh_score').evaluate_correctness


def calculate(prompt):
    return calculation.for_prompt(prompt)


def evaluate(rows, check, compute=calculate):
    """Run the calculation with prompt alone, then expose the reference to the grader."""
    for q in rows:
        record = {'task': q.id, 'stratum': q.stratum, 'method': None, 'outcome': 'abstained'}
        try:
            item = compute(q.prompt)
            if item is not None:
                if not re.fullmatch(r'[\w .()/-]{1,96}', item.method):
                    raise ValueError('Invalid method metadata')
                record.update(method=item.method, outcome='partial')
        except Exception:
            # Never leak a prompt through an exception message. Count every failed invocation.
            record['outcome'] = 'error'
        else:
            if item is not None and item.value is not None:
                if not isinstance(item.value, str) or not item.value.strip():
                    record['outcome'] = 'error'
                else:
                    passed = check(item.value, q.reference)
                    if type(passed) is not bool:
                        raise ValueError('Grader returned a non-boolean result')
                    record['outcome'] = 'correct' if passed else 'incorrect'
        yield record


def summarize(records):
    groups = {}
    overall = Counter(dict.fromkeys(OUTCOMES, 0))
    seen = set()
    for row in records:
        if row['task'] in seen or row['outcome'] not in OUTCOMES:
            raise ValueError('Duplicate task or invalid outcome')
        seen.add(row['task'])
        count = groups.setdefault(row['stratum'], Counter(dict.fromkeys(OUTCOMES, 0)))
        count[row['outcome']] += 1
        overall[row['outcome']] += 1
    return dict(total=len(seen), outcomes=dict(overall), strata={k: dict(v) for k, v in sorted(groups.items())})


def report(data, group, lock):
    if group == 'paired':
        raise ValueError('The paired sample is reserved for live participants')
    engine = manifest() if group == 'development' else check_lock(lock)
    records = list(evaluate(inventory(data, group), grader(data)))
    if manifest() != engine:
        raise ValueError('Software changed during evaluation')
    return study._seal(dict(schema=1, kind='local-calculation-diagnostic', split_sha256=LOCKED_SPLIT,
                            engine=engine['id'], group=group, summary=summarize(records), records=records))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('lock', 'development', 'offline', 'replication'))
    p.add_argument('--data', type=Path, required=True, help='Directory containing the two pinned source files')
    p.add_argument('--lock', type=Path, default=STUDY / 'engine.json')
    outputs = p.add_mutually_exclusive_group()
    outputs.add_argument('--out', type=Path)
    outputs.add_argument('--check', type=Path)
    args = p.parse_args(argv)
    if args.action == 'lock':
        inventory(args.data, 'development')
        grader(args.data)
        item = manifest()
    else:
        item = report(args.data, args.action, args.lock)
    if args.out:
        if args.out.exists():
            raise FileExistsError('Choose a new result file')
        study._write(args.out, item)
    if args.check and args.check.read_bytes() != study._bytes(item) + b'\n':
        raise ValueError('Results differ from the replay')
    print(json.dumps(dict(id=item['id'], **item.get('summary', {})), sort_keys=True))
    return 2 if item.get('summary', {}).get('outcomes', {}).get('error') else 0


if __name__ == '__main__':
    raise SystemExit(main())
