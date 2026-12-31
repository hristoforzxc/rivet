"""Independently recount the 0.19 repair study. No program execution or dataset access."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import re
from statistics import median

DATA = Path(__file__).resolve().parents[1] / 'benchmarks/019'
PLAN = '4ef78f5ab0a4623f0325017fe3ef7033401774502dba0a47906ef2732395363d'
METHODS = ('simple', 'guided')
CONTROLS = ('original', 'control', 'plus_control')
OUTCOMES = ('pass', 'assertion', 'exception', 'timeout', 'memory')
STATES = ('suggested', 'passing', 'no_match', 'no_examples', 'unsupported', 'timeout')
LIMIT = 120
BATCH_SIZE = 16


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()


def digest(data):
    return sha256(canonical(data)).hexdigest()


def is_hash(value):
    return type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None


def read(path):
    raw = path.read_bytes()
    data = json.loads(raw)
    require(type(data) is dict and raw == canonical(data) + b'\n', 'Noncanonical record')
    check(data)
    return data


def check(data):
    require(type(data) is dict and data.get('id') == digest({k: v for k, v in data.items() if k != 'id'}),
            'Invalid record id')


def protocol(folder=DATA):
    plan = read(folder / 'plan.json')
    require(plan['id'] == PLAN and plan['methods'] == list(METHODS), 'Unexpected plan')
    engine = read(folder / 'engine.json')
    require(set(engine) == {'id', 'schema', 'version', 'plan', 'sources', 'search', 'grader'} and
            type(engine['schema']) is int and engine['schema'] == 1 and engine['version'] == '0.19.0' and
            engine['plan'] == PLAN and canonical(engine['search']) == canonical(plan['search']), 'Unexpected engine')
    require(canonical(engine['grader']) == canonical(dict(python='3.12.14', numpy='2.4.6', limit=LIMIT,
                                                          batch_size=BATCH_SIZE)),
            'Wrong guest settings')
    paths = engine['sources']
    required = {'rivet/repair.py', 'rivet/repair_edits.py', 'rivet/python_trace.py', 'tools/repair_trial.py',
                'tools/repair_grade.py', 'tools/repair_plan.py', 'tools/repair_audit.py', 'bench/terminal_verifier.py'}
    require(type(paths) is dict and required <= set(paths) and all(is_hash(v) for v in paths.values()),
            'Missing source digests')
    return plan, engine


def _candidate(row, source):
    require(type(row) is dict and set(row) == {'status', 'checked', 'failed', 'tried', 'source', 'line', 'operation',
                                             'elapsed_us'}, 'Inconsistent candidate fields')
    status, count, failed = row['status'], row['checked'], row['failed']
    require(status in STATES and type(count) is int and 0 <= count <= 64 and
            type(row['tried']) is int and 0 <= row['tried'] <= 512 and
            type(row['elapsed_us']) is int and row['elapsed_us'] >= 0, 'Invalid candidate counters')
    require(type(failed) is list and len(failed) <= count and
            all(type(n) is int and 0 < n <= 16_384 for n in failed) and failed == sorted(failed) and
            (failed or not row['tried']),
            'Invalid failing example locations')
    if status == 'suggested':
        require(failed and row['tried'] and is_hash(row['source']) and row['source'] != source and
                type(row['line']) is int and 0 < row['line'] <= 16_384 and type(row['operation']) is str and
                re.fullmatch('[a-z][a-z-]{0,39}', row['operation']), 'Unchanged or unidentified patch')
    else:
        require(all(row[k] is None for k in ('source', 'line', 'operation')), 'Patch without suggestion')
        if status in ('passing', 'no_examples'):
            require((count > 0) == (status == 'passing') and not failed and not row['tried'], 'Unjustified search')
        if status == 'no_match':
            require(failed, 'Search without failing input')


def selection(data, plan, engine, group):
    check(data)
    keys = plan['groups'][group]
    before = {x['key']: x['source'] for x in plan['inputs']}
    require(set(data) == {'id', 'engine', 'plan', 'group', 'rows'} and data['group'] == group and
            data['engine'] == engine['id'] and data['plan'] == PLAN and type(data['rows']) is list and
            all(type(r) is dict for r in data['rows']) and [r.get('key') for r in data['rows']] == keys,
            'Selection order or assignment changed')
    for row in data['rows']:
        require(set(row) == {'key', *METHODS}, 'Omitted method or extra selection data')
        for method in METHODS:
            _candidate(row[method], before[row['key']])
        pair = [row[m] for m in METHODS]
        if all(r['status'] not in ('timeout', 'unsupported') for r in pair):
            require(len({(r['checked'], tuple(r['failed'])) for r in pair}) == 1, 'Different examples across methods')
    return data


def _verdict(row, candidate):
    variants = [m for m in METHODS if candidate[m]['status'] == 'suggested']
    require(set(row) == {'key', *CONTROLS, *variants}, 'Expected both controls, original and all proposed changes')
    for name in (*CONTROLS, *variants):
        scores = row[name]
        require(type(scores) is list and len(scores) == 2 and all(v in OUTCOMES for v in scores), 'Unknown grade')
    if len(variants) == 2 and candidate['simple']['source'] == candidate['guided']['source']:
        require(row['simple'] == row['guided'], 'Same patch has contradictory scores')


def validate(data, chosen):
    check(chosen)
    check(data)
    require(set(data) == {'id', 'selection', 'parts'} and data['selection'] == chosen['id'] and
            type(data['parts']) is list, 'Wrong selection or result shape')
    rows = chosen['rows']
    require(len(data['parts']) == (len(rows) + BATCH_SIZE - 1) // BATCH_SIZE, 'Missing or excess guest batches')
    grades, batches = [], set()
    for i, guest in enumerate(data['parts']):
        group = rows[i * BATCH_SIZE:(i + 1) * BATCH_SIZE]
        require(type(guest) is dict and set(guest) == {'batch', 'python', 'numpy', 'grades'} and
                is_hash(guest['batch']) and
                guest['batch'] not in batches and guest['python'] == '3.12.14' and guest['numpy'] == '2.4.6' and
                type(guest['grades']) is dict, 'Wrong or repeated guest')
        batches.add(guest['batch'])
        expected = set()
        for item in group:
            key = item['key']
            prefix = key + '.'
            row = {'key': key}
            for label, outcome in guest['grades'].items():
                if label.startswith(prefix):
                    name = label[len(prefix):]
                    require(name in CONTROLS + METHODS, 'Foreign verdict label')
                    row[name] = outcome
                    expected.add(label)
            _verdict(row, item)
            grades.append(row)
        require(expected == set(guest['grades']), 'Unexpected grade outside its batch')
    return grades


def exact(wins, losses):
    n = wins + losses
    return min(1.0, sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2**(n-1))


def _passes(row, method, indices):
    return method in row and all(row[method][i] == 'pass' for i in indices)


def summary(chosen, data):
    grades = validate(data, chosen)
    n = len(grades)
    require(n, 'No tasks')

    def point(row, m, indices=(0, 1)):
        return _passes(row, m, indices) and not _passes(row, 'original', (0, 1))

    result = dict(total=n, group=chosen['group'], selection=chosen['id'], grades=data['id'])
    for method in METHODS:
        candidates = [r[method] for r in chosen['rows']]
        states = Counter(r['status'] for r in candidates)
        both = sum(point(r, method) for r in grades)
        result[method] = dict(states=dict(states), proposed=states['suggested'], both=both,
                              pack=sum(point(r, method, (0,)) for r in grades),
                              plus=sum(point(r, method, (1,)) for r in grades),
                              grade_timeouts=sum(method in r and 'timeout' in r[method] for r in grades),
                              precision=both/states['suggested'] if states['suggested'] else None,
                              median_ms=median(x['elapsed_us'] for x in candidates)/1000,
                              tried=sum(x['tried'] for x in candidates))
    pairs = Counter((point(r, 'guided'), point(r, 'simple')) for r in grades)
    wins, losses = pairs[True, False], pairs[False, True]
    result['paired'] = dict(guided_only=wins, simple_only=losses, both=pairs[True, True], neither=pairs[False, False],
                            difference=(wins-losses)/n, p=exact(wins, losses))
    result['controls'] = {name: dict(pack=sum(_passes(r, name, (0,)) for r in grades),
                                   plus=sum(_passes(r, name, (1,)) for r in grades),
                                   both=sum(_passes(r, name, (0, 1)) for r in grades),
                                   timeouts=sum('timeout' in r[name] for r in grades)) for name in CONTROLS}
    return result


def recount(group, folder=DATA):
    plan, engine = protocol(folder)
    chosen = selection(read(folder / (group + '-search.json')), plan, engine, group)
    return summary(chosen, read(folder / (group + '-grades.json')))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group', nargs='?', choices=('development', 'holdout'))
    args = parser.parse_args(argv)
    for group in (args.group,) if args.group else ('development', 'holdout'):
        print(json.dumps(recount(group), indent=2))


if __name__ == '__main__':
    main()
