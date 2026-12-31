"""Freeze the repair engine, save one suggestion per method, then grade a whole group."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter_ns

from bench import panel_plan, study
from rivet import __version__, repair
from . import repair_audit as audit, repair_grade as grade, repair_plan as plan
from .scorecard import require

ROOT = plan.ROOT
BATCH_SIZE = audit.BATCH_SIZE


def manifest(root=ROOT):
    sources = panel_plan.sources(root)
    for name in ('repair_plan', 'repair_trial', 'repair_grade', 'repair_audit', 'repair_runtime', 'panel_setup',
                 'scorecard'):
        path = root / 'tools' / (name + '.py')
        require(path.is_file() and not path.is_symlink(), 'Expected a regular evaluation source')
        sources[path.relative_to(root).as_posix()] = sha256(path.read_bytes()).hexdigest()
    require(plan.SEARCH == dict(candidate_limit=repair.MAX_CANDIDATES, time_limit_seconds=repair.MAX_SECONDS,
                                suggestions=1, model_calls=0), 'Search limits changed')
    return study._seal(dict(schema=1, version=__version__, sources=sources, plan=audit.PLAN, search=plan.SEARCH,
                            grader=dict(python=grade.PYTHON, numpy=grade.NUMPY, limit=grade.LIMIT,
                                        batch_size=BATCH_SIZE)))


def locked(folder=plan.DATA):
    split, engine = audit.protocol(folder)
    require(manifest() == engine, 'Expected the frozen repair engine and grader')
    return split, engine


def _save(path, record):
    """Complete an interrupted link. Never replace a completed result."""
    pending = path.with_suffix('.pending')
    if pending.exists():
        require(audit.read(pending) == record, 'Conflicting unfinished record')
        if not path.exists():
            path.hardlink_to(pending)
        require(audit.read(path) == record, 'Conflicting finished record')
        pending.unlink()
    elif path.exists():
        require(audit.read(path) == record, 'A different result already exists')
    else:
        study._write(path, record)
    return audit.read(path)


def _read_saved(path):
    pending = path.with_suffix('.pending')
    if pending.exists():
        return _save(path, audit.read(pending))
    return audit.read(path) if path.exists() else None


def _solve(item, method):
    start = perf_counter_ns()
    suggestion = repair.suggest(item.source, item.examples, method=method)
    elapsed = (perf_counter_ns() - start) // 1000
    return dict(status=suggestion.status, checked=suggestion.checked, failed=list(suggestion.failed),
                tried=suggestion.tried, line=suggestion.line, operation=suggestion.operation, elapsed_us=elapsed,
                source=plan.digest(suggestion.source) if suggestion.source is not None else None), suggestion.source


def _validate_entry(entry, item, engine):
    require(set(entry) == {'id', 'engine', 'input', 'candidate', 'programs'} and
            entry['engine'] == engine['id'] and entry['input'] == item.manifest(), 'Wrong private input or engine')
    row = entry['candidate']
    require(set(row) == {'key', *audit.METHODS} and row['key'] == item.key, 'Wrong private task')
    programs = entry['programs']
    for method in audit.METHODS:
        audit._candidate(row[method], entry['input']['source'])
    require(type(programs) is dict and set(programs) == {m for m in audit.METHODS if row[m]['source'] is not None},
            'Missing or unexpected submission')
    for method in audit.METHODS:
        if method in programs:
            src = programs[method]
            require(type(src) is str and 0 < len(src) <= repair.MAX_INPUT and plan.digest(src) == row[method]['source'],
                    'Submission does not match its public fingerprint')
    return row


def collect(split, engine, items, group, store, *, search):
    """This stage never imports test data or requests a verdict."""
    rows, programs = [], {}
    for index, key in enumerate(split['groups'][group]):
        item = items[key]
        path = store / f'candidate-{index:03d}.json'
        entry = _read_saved(path)
        if entry is None:
            require(search, 'Incomplete private selection')
            row = dict(key=key)
            changes = {}
            for method in audit.METHODS:
                row[method], code = _solve(item, method)
                if code is not None:
                    changes[method] = code
            entry = study._seal(dict(engine=engine['id'], input=item.manifest(), candidate=row, programs=changes))
            _validate_entry(entry, item, engine)
            _save(path, entry)
        rows.append(_validate_entry(entry, item, engine))
        programs[key] = entry['programs']
    chosen = study._seal(dict(engine=engine['id'], plan=split['id'], group=group, rows=rows))
    return audit.selection(chosen, split, engine, group), programs


def _batches(chosen, programs, source, store, guest):
    """Verify saved guest replies against the original request, including both test suites."""
    parts = []
    keys = [r['key'] for r in chosen['rows']]
    for start in range(0, len(keys), BATCH_SIZE):
        number = start // BATCH_SIZE
        path = store / f'batch-{number:03d}.json'
        data = grade.batch(source, {k: programs[k] for k in keys[start:start + BATCH_SIZE]})
        saved = _read_saved(path)
        if saved is None:
            require(guest is not None, 'Incomplete private grades')
            print('guest', number + 1, 'tasks', len(data['cases']), data['id'], flush=True)
            result = grade.validate(data, grade.run(guest, data))
            saved = _save(path, study._seal(dict(selection=chosen['id'], result=result)))
        require(set(saved) == {'id', 'selection', 'result'} and saved['selection'] == chosen['id'],
                'Verdict from another selection')
        parts.append(grade.validate(data, saved['result']))
    return study._seal(dict(selection=chosen['id'], parts=parts))


def trial(action, group, source, private, output, guest=None, *, folder=plan.DATA):
    require(action in ('search', 'grade', 'verify') and group in ('development', 'holdout'), 'Invalid stage')
    require(sys.version_info[:2] == (3, 12), 'Use Python 3.12')
    require(not private.resolve().is_relative_to(ROOT.resolve()) and
            not output.resolve().is_relative_to(private.resolve()) and
            not private.resolve().is_relative_to(output.resolve()), 'Separate the private directory from public data')
    require((action == 'grade') == (guest is not None), 'Only grading requires the Linux directory')
    split, engine = locked(folder)
    check, items = plan.load(source)
    require(check == split, 'Wrong repair inputs')
    store = private / group
    require(not store.is_symlink() and store.resolve().is_relative_to(private.resolve()), 'Unexpected private path')
    if action == 'search':
        store.mkdir(parents=True, exist_ok=True)
        output.mkdir(parents=True, exist_ok=True)
    select_path = output / (group + '-search.json')
    grade_path = output / (group + '-grades.json')
    with study._writer(store):
        earlier = _read_saved(select_path)
        if earlier is not None:
            audit.selection(earlier, split, engine, group)
        else:
            require(action == 'search' and not grade_path.exists() and not grade_path.with_suffix('.pending').exists()
                    and not any(store.glob('batch-*')),
                    'Save the entire group before grading')
        chosen, programs = collect(split, engine, items, group, store, search=earlier is None)
        if earlier is not None:
            require(chosen == earlier, 'Public selection differs from the private record')
        require(locked(folder) == (split, engine), 'Sources changed during selection')
        if action == 'search':
            _save(select_path, chosen)
            return dict(group=group, tasks=len(chosen['rows']), selection=chosen['id'])
        existing = _read_saved(grade_path)
        if existing is not None:
            audit.validate(existing, chosen)
        elif action == 'verify':
            raise ValueError('Incomplete private grades or missing public results')
        results = _batches(chosen, programs, source, store, guest if existing is None else None)
        summary = audit.summary(chosen, results)
        require(locked(folder) == (split, engine) and audit.read(select_path) == chosen,
                'Sources or selection changed during evaluation')
        if action == 'grade':
            _save(grade_path, results)
        require(audit.read(grade_path) == results, 'Public verdicts differ from the private record')
        return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='stage', required=True)
    for name in ('lock', 'check', 'search', 'grade', 'verify'):
        cmd = commands.add_parser(name)
        if name in ('lock', 'check'):
            continue
        cmd.add_argument('group', choices=('development', 'holdout'))
        cmd.add_argument('--data', type=Path, required=True)
        cmd.add_argument('--private', type=Path, required=True)
        cmd.add_argument('--output', type=Path, required=True)
        if name == 'grade':
            cmd.add_argument('--guest', required=True, type=Path)
    args = parser.parse_args(argv)
    if args.stage in ('lock', 'check'):
        if args.stage == 'lock':
            require(audit.read(plan.PLAN)['id'] == audit.PLAN and __version__ == '0.19.0', 'Wrong release')
            _save(plan.DATA / 'engine.json', manifest())
        _, engine = locked()
        print(engine['id'], len(engine['sources']), 'files')
    else:
        print(json.dumps(trial(args.stage, args.group, args.data, args.private, args.output,
                               getattr(args, 'guest', None)), indent=2))


if __name__ == '__main__':
    main()
