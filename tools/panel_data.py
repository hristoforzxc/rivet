"""Read the redacted panel using only Python's standard library. No model or network."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
import re

from .scorecard import is_hash, require

DATA = Path(__file__).resolve().parents[1] / 'benchmarks/013'
CLIENTS = {'rivet': 'Rivet', 'freehand': 'FreeHand', 'opencode': 'OpenCode', 'pi': 'Pi', 'deepseek': 'DeepSeek Harness'}
SUITES = {'lcb': 'LiveCodeBench v6', 'terminal': 'Terminal-Bench 4.1', 'bbeh': 'BBEH mini', 'mmlu': 'MMLU-Pro',
          'aime': 'AIME 2025', 'charxiv': 'CharXiv Reasoning', 'ifeval': 'IFEval strict', 'aa': 'AA-Omniscience v1.1'}
BINARY = tuple(k for k in SUITES if k != 'aa')
ARTIFACTS = {'plan.json', 'audit.json', 'trials.jsonl', 'scores.jsonl', 'judges.jsonl'}
FIELDS = {'input', 'output', 'cached', 'missing_cache', 'missing_usage', 'tool_calls', 'requests', 'calls',
          'queue_refusals', 'quarter_micro_usd'}
EFFORTS = {'none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max', 'auto', 'unknown', 'other'}
LABELS = {'A': 1, 'B': -1, 'C': 0, 'D': 0}


def canonical(row):
    return json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(',', ':')).encode()


def digest(row):
    return sha256(canonical(row)).hexdigest()


def _record(line, *, sealed=True):
    value = json.loads(line)
    require(type(value) is dict and canonical(value) == line, 'Invalid or repeated JSON fields')
    if sealed:
        require(value.get('id') == digest({k: v for k, v in value.items() if k != 'id'}), 'Bad record digest')
    return value


def _finite(n):
    return type(n) in (int, float) and math.isfinite(n) and n >= 0


def _count(n):
    return type(n) is int and n >= 0


def _code(label):
    return isinstance(label, str) and re.fullmatch(r'[a-z0-9_-]{0,70}', label)


def _clients(plan):
    expected = {'rivet': {'version'}, 'freehand': {'version', 'sha256', 'source_sha256'},
                'opencode': {'version', 'sha256'}}
    require(set(plan['clients']) == set(CLIENTS), 'Expected all five participants')
    for name, info in plan['clients'].items():
        require(set(info) == expected.get(name, {'version', 'runtime_sha256', 'entry_sha256', 'bundle_sha256'}),
                'Unexpected client metadata')
        require(re.fullmatch(r'[0-9]+\.[0-9]+\.[0-9]+(?:-rc\.[0-9]+)?', info['version']) and
                all(is_hash(v) for k, v in info.items() if k != 'version'), 'Bad client identity')


def _schedule(plan):
    """Independently reconstruct the proportional interleave and each Williams row."""
    require(plan['kind'] == 'rivet-eight-suite-panel' and plan['schema'] == 1 and plan['stream'] is True and
            plan['model'] == 'gpt-6.2-sol' and plan['endpoint'] == 'https://hollowapi.cv/v1/responses' and
            plan['output'] == 8192 and plan['parallel_contestants'] == 1 and plan['sent_effort'] is None and
            plan['store'] is False and (plan['max_attempts'], plan['attempts_per_block'], plan['retry_block_tasks'])
            == (6, 3, 8) and plan['judge']['attempts'] == 5, 'Unexpected study protocol')
    _clients(plan)
    require(plan['judge'] == dict(model=plan['model'], seconds=90, output=2048, attempts=5, tools=False,
                                  label='blinded response, adapted judge model, exact duplicate cache') and
            plan['primary'] == 'equal-weight mean of seven binary pass rates, AA index reported separately' and
            plan['unit'] == 'one first non-infrastructure result per task and client', 'Changed scoring protocol')
    require(plan['prices'] == dict(input=5, cached=.25, output=20, unit='USD per million tokens'), 'Changed rates')
    require(plan['coding_count'] in (6, 12, 18, 24) and plan['suites'] == dict(lcb=plan['coding_count'], terminal=4,
            bbeh=23, mmlu=14, aime=12, charxiv=8, ifeval=18, aa=12), 'Unexpected number of tasks')
    limits = dict(lcb=('project', 10, 240), terminal=('project', 16, 480), bbeh=('compute', 5, 180),
                  aime=('compute', 5, 210), mmlu=('closed', 2, 90), charxiv=('closed', 2, 120),
                  aa=('closed', 2, 90), ifeval=('closed', 2, 150))
    require(plan['limits'] == {s: dict(mode=m, calls=c, seconds=t) for s, (m, c, t) in limits.items()},
            'Different tool or time budget')
    points, counts, ids = [], Counter(), set()
    for i, q in enumerate(plan['questions']):
        suite, name = q['suite'], q['id']
        require(suite in SUITES and re.fullmatch(r'[A-Za-z0-9_-]+', name) and name.casefold() not in ids and
                is_hash(q['text_sha256']) and (is_hash(q['image_sha256']) if suite == 'charxiv' else
                                              q['image_sha256'] is None), 'Invalid question fingerprint')
        ids.add(name.casefold())
        row = [tuple(CLIENTS)[(pos + i) % 5] for pos in (0, 1, 4, 2, 3)]
        points.append((Fraction(counts[suite], plan['suites'][suite]), suite, name, row[::-1] if i % 10 >= 5 else row))
        counts[suite] += 1
    require(counts == plan['suites'], 'Missing task')
    coding = plan['inputs']['coding']['manifest']
    require(len(coding) == counts['lcb'] and
            {r['id']: r['prompt_sha256'] for r in coding} ==
            {q['id']: q['text_sha256'] for q in plan['questions'] if q['suite'] == 'lcb'} and
            all(_count(r[k]) and r[k] > 0 for r in coding for k in ('public', 'private')), 'Bad coding manifest')
    slots = [dict(task=t, product=p, key=f'{t}.{p}', suite=s) for _, s, t, names in sorted(points) for p in names]
    require(slots == plan['slots'], 'Invalid order of tasks or participants')
    return {slot['key']: slot for slot in slots}


def _usage(row, maximum, output_limit):
    u = row['usage']
    require(set(u) == FIELDS | {'effort', 'completed'} and all(_count(u[k]) for k in FIELDS | {'completed'}),
            'Invalid telemetry')
    n = u['calls']
    require(n <= maximum and n <= u['requests'] <= 2*n and u['completed'] <= n and
            u['queue_refusals'] + u['completed'] <= u['requests'] and u['missing_usage'] <= n and
            (not u['missing_usage'] or u['missing_usage'] <= n - u['completed'] or row['reason'] == 'invalid_usage')
            and u['missing_cache'] <= n and u['cached'] <= u['input'] and
            (u['output'] <= n * output_limit or row['reason'] == 'output_limit_exceeded') and
            (n or not any(u[k] for k in FIELDS)),
            'Inconsistent call or token counts')
    require(type(u['effort']) is dict and set(u['effort']) <= EFFORTS and
            all(_count(k) and k for k in u['effort'].values()) and
            sum(u['effort'].values()) == u['completed'], 'Unexpected effort reports')
    require(u['quarter_micro_usd'] == 20*u['input'] - 19*u['cached'] + 80*u['output'], 'Incorrect charge estimate')
    if row['seconds'] is None:
        require(not any(u[k] for k in FIELDS) and row['reason'] == 'interrupted', 'Missing run duration')
    else:
        require(_finite(row['seconds']) and row['reason'] != 'interrupted', 'Invalid run duration')
    require(_code(row['reason']), 'Invalid failure code')


def _order(slots, block_size):
    keys = tuple(slots)
    for band in (1, 4):
        for block in range(0, len(keys), block_size):
            for attempt in range(band, band + 3):
                for key in keys[block:block + block_size]:
                    yield key, attempt


def _trials(plan, slots, rows):
    accepted, requests, counts, seen = {}, {}, Counter(), set()
    order = _order(slots, plan['retry_block_tasks'] * len(plan['clients']))
    previous, end = plan['id'], datetime.fromisoformat(plan['created']).timestamp()
    for n, row in enumerate(rows, 1):
        expected = next((pair for pair in order if pair[0] not in accepted), None)
        key, attempt = row['key'], row['attempt']
        require((key, attempt) == expected and _count(attempt) and attempt == counts[key]+1 and
                _count(row['seq']) and row['seq'] == n, 'Unexpected slot, retry or sequence number')
        slot = slots[key]
        status, suite = row['status'], slot['suite']
        budget = plan['limits'][suite]
        _usage(row, budget['calls'], plan['output'])
        require(status in {'score', 'client', 'budget', 'fail', 'infra'}, 'Unexpected outcome')
        require(is_hash(row['id']) and row['id'] not in seen, 'Repeated submission')
        seen.add(row['id'])
        counts[key] += 1
        reservation = dict(**slot, previous=previous, seq=n, plan=plan['id'], attempt=attempt, utc=row['utc'])
        require(digest(reservation) == row['reservation'], 'Invalid reservation chain')
        previous = row['id']
        start = datetime.fromisoformat(row['utc'])
        require(start.utcoffset() is not None and start.timestamp() + .2 >= end, 'Overlapping trial times')
        end = start.timestamp() + (row['seconds'] or 0)
        fields = {'key', 'attempt', 'seq', 'id', 'reservation', 'utc', 'seconds', 'usage', 'timeout', 'final',
                  'status', 'reason'}
        if row['seconds'] is None:
            require(status == 'infra' and row['timeout'] is row['final'] is None, 'Bad interruption')
        else:
            require(type(row['timeout']) is bool and type(row['final']) is bool, 'Invalid completion flags')
        if status == 'score':
            offline = ((plan.get('kind'), suite) in {('rivet-five-client-routing', 'bbeh'),
                                                     ('rivet-five-client-grid', 'logic'),
                                                     ('rivet-five-client-python', 'trace'),
                                                     ('rivet-five-client-planning', 'plan')}
                       and slot.get('allow_offline') is True and row['usage']['calls'] == 0)
            require(row['usage']['completed'] > 0 or offline, 'Unobserved submission')
            if budget['mode'] != 'project':
                require(row['final'] and not row['timeout'] and row['seconds'] <= budget['seconds'] and
                        not row['reason'], 'No timely final answer')
            if suite in ('charxiv', 'aa'):
                fields.add('request')
                h = row['request']
                require(is_hash(h) and requests.setdefault(h, slot['task']) == slot['task'], 'Invalid blind request')
        else:
            require(row['reason'], 'Missing reason for failure')
        require(set(row) == fields, 'Unrecognized public trial field')
        if status != 'infra':
            accepted[key] = row
    return accepted, counts, requests, previous



def _judges(plan, requests, rows):
    suites = {q['id']: q['suite'] for q in plan['questions']}
    counts, verdicts, ids = Counter(), {}, set()
    if not rows and not requests:
        return verdicts, counts
    judge = plan['judge']
    for row in rows:
        h, suite, number = row['request'], row['suite'], row['attempt']
        require(set(row) == {'id', 'reservation', 'request', 'suite', 'attempt', 'started', 'seconds',
                             'failure', 'reason', 'verdict', 'usage'}, 'Unexpected judge data')
        require(h in requests and h not in verdicts and suites[requests[h]] == suite and
                _count(number) and number == counts[h]+1 <= judge['attempts'], 'Unplanned judge attempt')
        start = dict(plan=plan['id'], suite=suite, request=h, attempt=number, started=row['started'])
        require(is_hash(row['id']) and row['id'] not in ids and digest(start) == row['reservation'] and
                datetime.fromisoformat(row['started']).utcoffset() is not None, 'Invalid judge reservation')
        ids.add(row['id'])
        counts[h] += 1
        _usage(row, 1, judge['output'])
        val = row['verdict']
        if row['failure'] is not None:
            require(_code(row['failure']) and row['failure'] and row['reason'] and val is None and
                    (row['failure'] == 'interrupted') == (row['seconds'] is None), 'Invalid failed verdict')
        else:
            require(not row['reason'] and row['usage']['completed'] == 1 and not row['usage']['tool_calls'],
                    'No valid judge completion')
            require((suite == 'aa' and val in LABELS) or
                    (suite == 'charxiv' and type(val) is int and val in (0, 1)), 'Unknown verdict')
            verdicts[h] = row
    return verdicts, counts


def _program(result, task):
    require(set(result) == {'passed', 'points', 'elapsed', 'reason', 'tests', 'evaluated'}, 'Invalid code grade')
    total, ran, reason = result['tests'], result['evaluated'], result['reason']
    require(_finite(result['elapsed']) and _count(ran) and _count(total) and ran <= total and
            total == task['public'] + task['private'] > 0, 'Invalid LiveCodeBench test counts')
    if result['passed']:
        require(ran == total and reason == '', 'Tests incomplete')
    else:
        require(reason in {'missing_or_invalid_solution', 'timeout', 'output_limit', 'runtime_error',
                           'invalid_output', 'wrong_answer'} and (ran == 0) == (reason == 'missing_or_invalid_solution'),
                'Wrong failure category')


def _terminal(result, task):
    hashes = {'ctrf_sha256', 'log_sha256', 'artifacts_sha256'}
    require(set(result) == hashes | {'passed', 'points', 'reward', 'tests', 'tests_passed', 'tests_skipped', 'seconds'}
            and all(is_hash(result[k]) for k in hashes), 'Invalid terminal evidence')
    total, passed, skipped = (result[k] for k in ('tests', 'tests_passed', 'tests_skipped'))
    require(all(_count(i) for i in (total, passed, skipped)) and 0 < total and passed + skipped <= total and
            _finite(result['seconds']) and _finite(result['reward']), 'Invalid terminal test counts')
    credit = passed + skipped if task == 'cargo-flight-dispatch' else passed
    require((credit == total and passed > 0) == result['passed'] and result['points'] == result['reward'],
            'Terminal-Bench verdict differs from the report')


def _grades(plan, slots, accepted, judges, rows):
    coding = {t['id']: t for t in plan['inputs']['coding']['manifest']} if 'lcb' in plan['suites'] else {}
    grades = {}
    lengths = {}
    for item in rows:
        k = item['key']
        require(k in accepted and k not in grades and item['plan'] == plan['id'] and
                item['submission'] == accepted[k]['id'] and set(item) == {'key', 'id', 'submission', 'plan', 'result'},
                'Grade is unplanned, repeated or refers to a different submission')
        row, r = accepted[k], item['result']
        suite, name = slots[k]['suite'], slots[k]['task']
        passed, points = r['passed'], r['points']
        require(type(passed) is bool and type(points) is int and
                (suite == 'aa' or points == int(passed)), 'Inconsistent score')
        if row['status'] != 'score':
            zero = dict(passed=False, points=0)
            if suite == 'aa':
                zero['grade'] = 'D'
            require(r == zero, 'Credit without a submission')
        elif suite in ('charxiv', 'aa'):
            judge = judges.get(row['request'])
            require(judge is not None and r['judge'] == judge['id'], 'Missing or incorrect blind verdict')
            v = judge['verdict']
            want = dict(judge=judge['id'], passed=v == 1, points=v)
            if suite == 'aa':
                want.update(grade=v, passed=v == 'A', points=LABELS[v])
            require(r == want, 'Inconsistent blind grade')
        elif suite == 'lcb':
            _program(r, coding[name])
        elif suite == 'terminal':
            _terminal(r, name)
        elif suite == 'ifeval':
            checks = r['checks']
            require(set(r) == {'passed', 'points', 'checks'} and isinstance(checks, list) and checks and
                    all(type(c) is bool for c in checks) and all(checks) == passed and
                    lengths.setdefault(name, len(checks)) == len(checks), 'Inconsistent strict instruction grade')
        else:
            require(set(r) == {'passed', 'points'}, 'Unexpected grade fields')
        grades[k] = item
    return grades


def _total(rows):
    return {k: sum(r['usage'][k] for r in rows) for k in FIELDS}


def _status(plan, trials, calls, slots, accepted, counts, pending, judge_counts, grades):
    agents, judges = _total(trials), _total(calls)
    coverage = Counter(slots[k]['task'] for k in grades)
    return dict(plan=plan['id'], planned=len(slots), attempts=len(trials), accepted=len(accepted),
                interrupted=sum(t['seconds'] is None for t in trials), infra=len(trials)-len(accepted),
                scored=len(grades), matched_tasks=sum(n == len(plan['clients']) for n in coverage.values()),
                exhausted=sum(k not in accepted and counts[k] >= plan['max_attempts'] for k in slots),
                remaining_grader_requests=len(pending),
                exhausted_grades=sum(judge_counts[h] >= plan['judge']['attempts'] for h in pending),
                grader_interruptions=sum(t['seconds'] is None for t in calls), complete=len(grades) == len(slots),
                agent_usage=agents, judge_usage=judges,
                estimated_usd=(agents['quarter_micro_usd'] + judges['quarter_micro_usd']) / 4e6)


@dataclass(frozen=True)
class Panel:
    plan: dict
    status: dict
    trials: list
    calls: list
    accepted: dict
    grades: dict
    manifest: str

    def matched(self, suite):
        return [q['id'] for q in self.plan['questions'] if q['suite'] == suite and
                all(f"{q['id']}.{p}" in self.grades for p in self.plan['clients'])]


def _read(root, *, schedule=_schedule):
    root = Path(root)
    names = ARTIFACTS | {'manifest.json'}
    require({p.name for p in root.iterdir()} == names, 'Unexpected export contents')
    files = {}
    for name in names:
        path = root / name
        require(path.is_file() and not path.is_symlink(), 'Expected regular data files')
        raw = path.read_bytes()
        require(not raw and name.endswith('.jsonl') or raw.endswith(b'\n'), 'Noncanonical file ending')
        files[name] = raw
    manifest = _record(files.pop('manifest.json')[:-1])
    require(set(manifest) == {'id', 'files', 'schema', 'plan', 'audit', 'status'} and
            type(manifest['schema']) is int and manifest['schema'] == 1 and
            manifest['files'] == {k: sha256(v).hexdigest() for k, v in files.items()}, 'Export checksum mismatch')
    plan, audit = (_record(files[k][:-1]) for k in ('plan.json', 'audit.json'))
    require(plan['id'] == manifest['plan'] and manifest['audit'] == audit['id'], 'Wrong plan or audit')
    slots = schedule(plan)
    trials, calls, scores = ([_record(line, sealed=name == 'scores') for line in files[name+'.jsonl'].split(b'\n')[:-1]]
                             for name in ('trials', 'judges', 'scores'))
    accepted, counts, requests, chain = _trials(plan, slots, trials)
    judges, judge_counts = _judges(plan, requests, calls)
    grades = _grades(plan, slots, accepted, judges, scores)
    want = dict(plan=plan['id'], chain=chain, attempts=len(trials), complete=len(grades) == len(slots),
                replay=True, grades={k: r['id'] for k, r in grades.items()}, judges=sorted(c['id'] for c in calls))
    require(audit['id'] == digest(want), 'Audit or replay mismatch')
    status = _status(plan, trials, calls, slots, accepted, counts, requests.keys()-judges.keys(), judge_counts, grades)
    require(canonical(status) == canonical(manifest['status']), 'Totals differ from the ledger')
    return Panel(plan, status, trials, calls, accepted, grades, manifest['id'])


def read_panel(root=DATA, *, expected=None, complete=False):
    """Verify consistency. External attestation requires an independently known manifest ID."""
    try:
        panel = _read(root)
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError('Invalid panel schema') from exc
    require(expected is None or panel.manifest == expected, 'Unexpected manifest ID')
    require(not complete or panel.status['complete'], 'Incomplete panel')
    return panel
