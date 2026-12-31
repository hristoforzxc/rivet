"""Read-only evaluation of the first workspace hints. Grading runs after retrieval."""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import json
from pathlib import Path, PurePosixPath
from time import monotonic
from unittest.mock import patch
import warnings

from rivet import agent, __version__
from rivet.workspace import Workspace
from . import placement_data as data
from .panel_data import canonical, digest
from .scorecard import require

PLAN = '057ad11d545ac196b78f0fc94c5535c45532c6e183d97b39905f095c45b8b6b2'
BASELINE = '8ee90cb325e8c4697caf5154e23fab9a5f86e3cec515a6236f913c72020cd29a'


def manifest():
    files = sorted((data.ROOT / 'rivet').glob('*.py'))
    files.extend(data.ROOT / 'tools' / name for name in ('placement_data.py', 'placement_trial.py',
                                                        'panel_data.py', 'scorecard.py'))
    sources = {p.relative_to(data.ROOT).as_posix(): data.sha(p.read_bytes()) for p in files}
    return dict(schema=1, version=__version__, protocol=PLAN, sources=sources)


def verify_engine(kind):
    current = manifest()
    if kind == 'base':
        lock = json.loads((data.ROOT / 'benchmarks/017/engine.json').read_bytes())
        require(lock.pop('id') == BASELINE == digest(lock), 'Changed baseline manifest')
        old = {k: v for k, v in lock['sources'].items() if k.startswith('rivet/') and k.endswith('.py')}
        require(old == {k: v for k, v in current['sources'].items() if k.startswith('rivet/')},
                'Expected original Rivet 0.17 sources')
    elif kind == 'candidate':
        require((data.DATA / 'navigation.json').read_bytes() == canonical(current) + b'\n', 'Unexpected candidate')
    else:
        require(kind == 'dev', 'Unknown engine')
    return current


class SourceTree:
    """File enumeration from verified Git blobs. No disk reads, model, patch or issue ID."""
    root = PurePosixPath('/workspace')
    files = Workspace.files

    def __init__(self, contents):
        self.contents = contents
        self.scans = 0

    def _entries(self, *, strict_io=False):
        self.scans += 1
        require(self.scans == 1, 'Extra scan')
        for path, text in self.contents.items():
            yield self.root / path, text


def _check_hints(snapshot, files):
    require('contents' not in snapshot and snapshot.get('total_files') == len(files), 'Unexpected preload')
    rows = snapshot.get('related', [])
    require(type(rows) is list and len(rows) <= 5 and len(agent._json(rows)) <= 3000, 'Oversized hints')
    paths = []
    for row in rows:
        name = row['path']
        require(name in files and name not in paths and set(row) <= {'path', 'line', 'read_offset', 'definitions'},
                'Unknown, duplicated or extraneous hint')
        paths.append(name)
        require(('line' in row) == ('read_offset' in row), 'Incomplete anchor')
        if 'line' in row:
            require(type(row['line']) is int and row['line'] > 0 and type(row['read_offset']) is int and
                    0 <= row['read_offset'] <= len(files[name]), 'Invalid anchor')
        require(len(row.get('definitions', ())) <= 6, 'Excessive definitions')
        for item in row.get('definitions', ()):
            require(set(item) == {'name', 'read_offset'} and isinstance(item['name'], str) and
                    0 < len(item['name']) <= 160 and type(item['read_offset']) is int and
                    0 <= item['read_offset'] <= len(files[name]), 'Invalid definition')
    return paths


def predict(files, task, clock=monotonic):
    tree = SourceTree(files)
    parse = ast.parse
    budget = Counter()
    deadline = clock() + 10

    def remaining():
        if clock() >= deadline:
            raise TimeoutError('Navigation deadline')

    def checked(source, *args, **kwargs):
        budget['files'] += 1
        budget['chars'] += len(source)
        require(budget['files'] <= 64 and budget['chars'] <= 3_000_000, 'Exceeded parser budget')
        return parse(source, *args, **kwargs)

    status, paths = 'ok', []
    try:
        with warnings.catch_warnings(), patch.object(ast, 'parse', checked):
            warnings.simplefilter('ignore', SyntaxWarning)
            messages, empty = agent._initial(tree, [], task, remaining=remaining)
        remaining()
        require(not empty and tree.scans == 1 and messages[-1]['content'] == task, 'Bad initial workspace')
        snapshot = json.loads(messages[0]['content'].split('\n', 1)[1])
        paths = _check_hints(snapshot, files)
    except TimeoutError:
        status = 'timeout'
    except Exception as error:
        status = 'error:' + type(error).__name__
    return dict(paths=paths, status=status, scans=tree.scans, ast_files=budget['files'], ast_chars=budget['chars'])


def measure(directory, group, kind, *, verbose=False):
    require(group == 'dev' or kind in ('base', 'candidate'), 'Reserve requires a frozen version')
    engine = verify_engine(kind)
    plan = data.protocol(directory)
    require(digest(plan) == PLAN and (data.DATA / 'placement.json').read_bytes() == canonical(plan) + b'\n',
            'Unexpected issue set')
    trees, records = data.Trees(directory), []
    for issue in data.issues(directory, group):
        files, inventory = trees.read(issue)
        start = monotonic()
        row = predict(files, issue.text)
        records.append(dict(key=issue.key, inventory=inventory, files=len(files), **row))
        if verbose:
            print(len(records), issue.key, len(files), row['status'], len(row['paths']),
                  row['ast_files'], row['ast_chars'], round(monotonic() - start, 4), flush=True)
        del files
    require([r['key'] for r in records] == [r['key'] for r in plan['groups'][group]], 'Lost an issue')
    require(manifest() == engine, 'Engine changed during trial')
    return dict(schema=1, group=group, engine=digest(engine), protocol=PLAN, records=records)


def grade(directory, result):
    targets = data.targets(directory, result['group'])
    records = result['records']
    require([r['key'] for r in records] == list(targets), 'Missing or unscheduled issue')
    rows = []
    for row in records:
        wanted = targets[row['key']]
        rows.append(dict(**row, targets=wanted))
    return dict(result, records=rows)


def counts(records):
    ranks = [next((i for i, path in enumerate(r['paths'], 1) if path in r['targets']), 0) for r in records]
    return dict(total=len(records), hit1=ranks.count(1), hit3=sum(0 < i <= 3 for i in ranks),
                hit5=sum(bool(i) for i in ranks), mrr=sum(60 // i for i in ranks if i) / (60 * len(records)),
                all5=sum(bool(r['targets']) and set(r['targets']) <= set(r['paths']) for r in records),
                empty=sum(not r['paths'] for r in records), errors=sum(r['status'] != 'ok' for r in records))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('cache', type=Path)
    ap.add_argument('operation', choices=('fetch', 'check', 'dev', 'base', 'candidate'))
    ap.add_argument('--group', choices=data.GROUPS, default='dev')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--verbose', action='store_true')
    opts = ap.parse_args(argv)
    if opts.operation in ('fetch', 'check'):
        plan = (data.fetch if opts.operation == 'fetch' else data.protocol)(opts.cache)
        require(digest(plan) == PLAN and (data.DATA / 'placement.json').read_bytes() == canonical(plan) + b'\n',
                'Unexpected issue set')
        print(PLAN, {k: len(v) for k, v in plan['groups'].items()})
        return
    run = measure(opts.cache, opts.group, opts.operation, verbose=opts.verbose)
    graded = grade(opts.cache, run)
    print(opts.group, run['engine'], counts(graded['records']), digest(graded), flush=True)
    if opts.out:
        with opts.out.open('xb') as out:
            out.write(canonical(graded) + b'\n')


if __name__ == '__main__':
    main()
