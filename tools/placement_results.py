"""Replay paired file retrieval scores from the pinned, redacted path ledgers."""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import re

from . import placement_data as data, placement_trial as trial
from .panel_data import canonical, digest
from .scorecard import exact, holm, is_hash, require

BASE = '309a3548dadc7a95f68088a282ed34c9dcb46d584cfbcf4d1cc49711d3ae3ef8'
CANDIDATE = '0d330f811807af9c587428c5b9b12c82eae0e4710316d91b9385656bf34a1fb1'
DEVELOPMENT = 'b45f8f9219333be5f32c6619c07c9eb2ad7a6787b4f3d591765abc6ade18ae4d'
TESTS = ('science', 'data')
ENGINES = {'base': BASE, 'candidate': CANDIDATE}
LIMITS = dict(hints=5, chars=3000, scans=1, max_seconds=10, ast_files=64, ast_chars=3_000_000)


def _load(path, expected=None):
    raw = path.read_bytes()
    doc = json.loads(raw)
    require(type(doc) is dict and raw == canonical(doc) + b'\n', f'Noncanonical input {path.name}')
    require(expected is None or digest(doc) == expected, f'Unexpected hash for {path.name}')
    return doc


def _paths(values):
    return (type(values) is list and all(type(p) is str and data._relative(p) and '\0' not in p for p in values)
            and len(set(values)) == len(values))


def _check(run, group, engine, tasks):
    require(set(run) == {'records', 'group', 'engine', 'protocol', 'schema'} and
            type(run['schema']) is int and run['schema'] == 1 and run['protocol'] == trial.PLAN and
            run['engine'] == engine and run['group'] == group, 'Wrong group, engine or protocol')
    rows = run['records']
    require(type(rows) is list and [r['key'] for r in rows] == [q['key'] for q in tasks], 'Missing or reordered issue')
    for r in rows:
        require(set(r) == {'inventory', 'files', 'key', 'scans', 'ast_files', 'ast_chars', 'paths', 'status', 'targets'},
                'Unknown record field')
        require(is_hash(r['inventory']) and type(r['files']) is int and 12 < r['files'] <= 40_000,
                'Bad workspace snapshot')
        require(all(type(r[k]) is int and 0 <= r[k] <= LIMITS[k] for k in ('scans', 'ast_files', 'ast_chars')),
                'Invalid scan or parser counts')
        require(_paths(r['paths']) and len(r['paths']) <= LIMITS['hints'] and _paths(r['targets']) and
                r['targets'] == sorted(r['targets']), 'Invalid target or suggestion list')
        if r['status'] == 'ok':
            require(r['scans'] == 1, 'No workspace scan')
        else:
            require(not r['paths'] and re.fullmatch(r'timeout|error:[a-zA-Z_]\w*', r['status']), 'Invalid failure')
    return rows


def _same_inputs(left, right):
    for a, b in zip(left, right, strict=True):
        require(all(a[k] == b[k] for k in ('key', 'files', 'inventory', 'targets')), 'Unequal inputs or targets')


def _development(root, tasks, old, new):
    selection = _load(root / 'development.json', DEVELOPMENT)
    require(selection['protocol'] == trial.PLAN and selection['baseline'] == digest(old) and
            selection['candidate'] == CANDIDATE and selection['selected'] == 12, 'Unrecognized dev selection')
    before = trial.counts(old['records'])
    contenders = {}
    baseline = _load(root / 'baseline.json', BASE)
    candidate = _load(root / 'navigation.json', CANDIDATE)
    require(baseline['protocol'] == candidate['protocol'] == trial.PLAN and
            (baseline['version'], candidate['version']) == ('0.17.0', '0.18.0'), 'Wrong manifests')
    for number, entry in enumerate(selection['variants'], 1):
        require(number == entry['number'], 'Unregistered variant')
        run = _load(root / f'development/v{number}.json', entry['trial'])
        manifest = dict(baseline, sources={**baseline['sources'], **entry['sources']})
        require(entry['engine'] == digest(manifest), 'Invalid development hash')
        rows = _check(run, 'dev', entry['engine'], tasks)
        _same_inputs(old['records'], rows)
        counts = trial.counts(rows)
        require(canonical(counts) == canonical(entry['counts']), 'Development statistics changed')
        if (not counts['errors'] and counts['hit1'] >= before['hit1'] and counts['mrr'] >= before['mrr'] and
                10 * (counts['hit5'] - before['hit5']) >= len(tasks)):
            contenders[number] = (counts['hit5'], counts['mrr'], counts['hit1'])
        if number == selection['selected']:
            require(rows == new['records'], 'Development replay changed')
            sources = dict(manifest['sources'])
            sources['rivet/__init__.py'] = candidate['sources']['rivet/__init__.py']
            require(sources == candidate['sources'], 'Untested source change')
    require(len(selection['variants']) == 12 and contenders and
            contenders.get(selection['selected']) == max(contenders.values()), 'Selection rule violated')
    return [n for n in contenders if contenders[n] == max(contenders.values())]


def _hit(row):
    return bool(set(row['targets']).intersection(row['paths']))


def compare(left, right):
    """Pair by the entire registered order. A failed task never disappears."""
    _same_inputs(left, right)
    require(left, 'Empty comparison')
    cells = Counter((_hit(a), _hit(b)) for a, b in zip(left, right))
    old, new = (trial.counts(rows) for rows in (left, right))
    n = len(left)
    wins, losses = cells[False, True], cells[True, False]
    require(wins - losses == new['hit5'] - old['hit5'], 'Inconsistent paired difference')
    return dict(n=n, base=old, candidate=new, wins=wins, losses=losses, both=cells[True, True],
                neither=cells[False, False], delta=100 * (wins - losses) / n,
                ratio=new['hit5'] / old['hit5'] if old['hit5'] else None,
                no_targets=sum(not r['targets'] for r in left))


def _holdout(tasks, old, new):
    result = compare(old, new)
    projects = {}
    for repo in sorted(set(q['repo'] for q in tasks)):
        indices = [i for i, q in enumerate(tasks) if q['repo'] == repo]
        projects[repo] = compare([old[i] for i in indices], [new[i] for i in indices])
    result.update(projects=projects, p=exact(result['wins'], result['losses']))
    # Two descriptive sensitivity checks. Neither changes the confirmatory test.
    result['mean_project_delta'] = math.fsum(p['delta'] for p in projects.values()) / len(projects)
    result['omitting_project'] = {repo: 100 * (result['wins'] - result['losses'] - p['wins'] + p['losses']) /
                                  (len(tasks) - p['n']) for repo, p in projects.items() if p['n'] < len(tasks)}
    return result


def adjust(held):
    require(set(held) == set(TESTS), 'Both holdouts required')
    adjusted = holm({g: r['p'] for g, r in held.items()})
    for g, r in held.items():
        r['holm_p'] = adjusted[g]
        r['passed'] = (10 * (r['wins'] - r['losses']) >= r['n'] and adjusted[g] < .05)
    return all(r['passed'] for r in held.values())


def _check_cache(cache, group, tasks, runs):
    targets = data.targets(cache, group)
    trees = data.Trees(cache)
    for i, (q, issue) in enumerate(zip(tasks, data.issues(cache, group), strict=True)):
        require(issue.manifest() == q, 'Changed issue text or base revision')
        files, inventory = trees.read(issue)
        for run in runs.values():
            row = run['records'][i]
            require(row['inventory'] == inventory and row['files'] == len(files) and
                    row['targets'] == targets[q['key']] and set(row['paths']) <= files.keys(), 'Git or patch mismatch')
        del files


def read(root: Path = data.DATA, *, cache=None, expected=None):
    plan = _load(root / 'placement.json', trial.PLAN)
    require(plan['constraints'] == LIMITS and set(plan['groups']) == {'dev', *TESTS}, 'Incorrect scope')
    if cache is not None:
        require(digest(data.protocol(cache)) == trial.PLAN, 'Source data differs from protocol')
    hashes, held = {}, {}
    for group in ('dev', *TESTS):
        tasks = plan['groups'][group]
        require(Counter(q['repo'] for q in tasks) == data.GROUPS[group][1], 'Project sample differs')
        runs = {kind: _load(root / f'{group}-{kind}.json') for kind in ENGINES}
        hashes[group] = {kind: digest(run) for kind, run in runs.items()}
        old, new = [_check(runs[k], group, v, tasks) for k, v in ENGINES.items()]
        if cache is not None:
            _check_cache(cache, group, tasks, runs)
        if group == 'dev':
            winners = _development(root, tasks, runs['base'], runs['candidate'])
            dev = compare(old, new)
        else:
            held[group] = _holdout(tasks, old, new)
    confirmed = adjust(held)
    result = dict(schema=1, protocol=trial.PLAN, engines=ENGINES, inputs=hashes, development=DEVELOPMENT,
                  dev=dev, tied=winners, held=held, confirmed=confirmed)
    require(expected is None or expected == digest(result), 'Result hash mismatch')
    return result
