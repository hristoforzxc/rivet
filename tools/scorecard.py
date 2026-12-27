"""Recompute a paired scorecard from the public records. No API calls or model code."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'benchmarks' / '012'
PEERS = ('freehand', 'opencode')
SIZES = {'python': 16, 'evaluation': 8, 'reserve': 24, 'projects': 12}
STATUSES = {'pass', 'fail', 'infra', 'budget', 'client'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def is_hash(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def exact(wins, losses):
    """Two-sided exact McNemar test, including the no-disagreement case."""
    n = wins + losses
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / 2**n)


def holm(probabilities):
    adjusted = {}
    floor = 0.0
    for index, key in enumerate(sorted(probabilities, key=probabilities.get)):
        value = probabilities[key] * (len(probabilities) - index)
        floor = min(1.0, max(floor, value))
        adjusted[key] = floor
    return adjusted


def validate(plan, raw, clients, *, previous_end=None):
    """Each original slot is counted once. Only infrastructure outcomes can be retried."""
    require(sha256(raw).hexdigest() == plan['records_sha256'], 'Record digest mismatch')
    schedule = [(t['task'], p) for t in plan['tasks'] for p in t['order']]
    require(len(schedule) == len(set(schedule)), 'Duplicate slot')
    tasks = {t['task'] for t in plan['tasks']}
    require(set(schedule) == {(t, p) for t in tasks for p in clients}, 'Unbalanced schedule')
    rows, outcomes, seen = [], {}, set()
    attempts = Counter()
    for line in raw.splitlines():
        row = json.loads(line)
        key = row['task'], row['product']
        require(key in schedule and key not in outcomes, 'Unexpected attempt or repeated score')
        if not attempts[key]:
            require(key == schedule[len(attempts)], 'Initial attempt out of order')
        attempts[key] += 1
        require(row['attempt'] == attempts[key], 'Non-consecutive attempt')
        for field in ('submission_id', 'score_id'):
            digest = row[field]
            require(is_hash(digest) and digest not in seen, 'Invalid or reused record ID')
            seen.add(digest)
        start = datetime.fromisoformat(row['started_utc'])
        require(start.utcoffset() is not None, 'Timestamp has no time zone')
        require(math.isfinite(row['seconds']) and row['seconds'] >= 0, 'Invalid duration')
        if previous_end is not None:
            require(start.timestamp() + 0.15 >= previous_end, 'Overlapping attempts')
        previous_end = start.timestamp() + row['seconds']
        for field in ('calls', 'requests', 'input', 'output', 'cached', 'missing_cache', 'unknown_usage'):
            require(type(row[field]) is int and row[field] >= 0, 'Invalid counter')
        require(row['calls'] <= 10 and row['unknown_usage'] <= row['calls'], 'Call budget exceeded')
        require(row['cached'] <= row['input'] and row['missing_cache'] + row['unknown_usage'] <= row['calls'],
                'Invalid cache counter')
        require(row['status'] in STATUSES, 'Unknown score')
        require(bool(row['infra_reason']) == (row['status'] == 'infra'), 'Missing or unexpected reason')
        if row['status'] != 'infra':
            if row['status'] == 'pass':
                require(row['seconds'] <= 240 and row['calls'] > 0 and not row['client_timeout'],
                        'Pass outside the budget')
            if 'input_count' in row:
                require(0 <= row['input_matches'] <= row['input_count'] and row['input_count'] > 0,
                        'Invalid grid score')
                require((row['status'] == 'pass') == (row['input_count'] == row['input_matches']),
                        'Grid task must pass all inputs')
            outcomes[key] = row
        rows.append(row)
    require(set(outcomes) == set(schedule), 'Incomplete study')
    return rows, outcomes, previous_end


def summarize(tasks, clients, outcomes, attempts):
    scores, contrasts = {}, {}
    for client in clients:
        rows = [outcomes[t, client] for t in tasks]
        all_rows = [r for r in attempts if r['product'] == client and r['task'] in tasks]
        times = sorted(r['seconds'] for r in rows)
        entry = {'passed': sum(r['status'] == 'pass' for r in rows), 'matched': len(rows),
                 'median': median(times), 'p95': times[math.ceil(.95 * len(times)) - 1],
                 'attempts': len(all_rows), 'infra': len(all_rows) - len(rows),
                 'timeouts': sum(bool(r['client_timeout']) for r in rows),
                 'failures': dict(Counter(r['status'] for r in rows if r['status'] != 'pass'))}
        for field in ('calls', 'requests', 'input', 'output', 'cached', 'missing_cache', 'unknown_usage', 'seconds'):
            entry[field] = sum(r[field] for r in all_rows)
        entry['known_usd'] = ((entry['input'] - entry['cached']) * 5 + entry['cached'] * .25
                              + entry['output'] * 20) / 1_000_000
        if 'input_matches' in rows[0]:
            for field in ('input_matches', 'input_count'):
                entry[field] = sum(r[field] for r in rows)
        scores[client] = entry
        if client != 'rivet':
            wins, losses = 0, 0
            for task in tasks:
                a = outcomes[task, 'rivet']['status'] == 'pass'
                b = outcomes[task, client]['status'] == 'pass'
                wins += a and not b
                losses += b and not a
            contrasts[client] = {'wins': wins, 'losses': losses, 'ties': len(tasks)-wins-losses,
                                 'p': exact(wins, losses)}
    return {'products': scores, 'pairs': contrasts,
            'strict_lead': all(contrasts[p]['wins'] > contrasts[p]['losses'] for p in PEERS)}


def calculate(folder=DATA):
    schedule = json.loads((folder / 'schedule.json').read_bytes())
    require(schedule['budget'] == {'seconds': 240, 'calls': 10, 'output_per_call': 8192, 'concurrency': 1}
            and schedule['model'] == 'gpt-6.2-sol' and schedule['sent_effort'] is None, 'Unexpected protocol')
    require(list(schedule['plans']) == list(SIZES), 'Expected the four registered studies in order')
    done, end, covered = {}, None, set()
    for name, plan in schedule['plans'].items():
        clients = ['rivet', 'baseline', *PEERS] if name == 'python' else ['rivet', *PEERS]
        by_suite = defaultdict(list)
        for item in plan['tasks']:
            require(item['task'] not in covered and is_hash(item['sha256']), 'Task overlap or invalid hash')
            require(sorted(item['order']) == sorted(clients), 'Missing or extra participant')
            covered.add(item['task'])
            by_suite[item['suite']].append(item['task'])
        tasks = [item['task'] for item in plan['tasks']]
        require(len(tasks) == SIZES[name], 'Changed study size')
        if name == 'python':
            require({k:len(v) for k,v in by_suite.items()} == {'humaneval':8, 'mbpp':8}, 'Changed suites')
        file = folder / (name + '.jsonl')
        if 'records_sha256' not in plan:
            require(not file.exists(), 'Unregistered study records')
            continue
        for field in ('id','plan_sha256','summary_sha256','audit_sha256','report_sha256'):
            require(is_hash(plan[field]), 'Invalid study digest')
        rows, outcomes, end = validate(plan, file.read_bytes(), clients, previous_end=end)
        result = summarize(tasks, clients, outcomes, rows)
        result['infra'] = dict(Counter(r['infra_reason'] for r in rows if r['status'] == 'infra'))
        result['suites'] = {k:summarize(v, clients, outcomes, rows) for k,v in by_suite.items()} if name == 'python' else {}
        done[name] = result
    if len(done) == len(SIZES):
        family = {(name,p):study['pairs'][p]['p'] for name,study in done.items() for p in PEERS}
        for (name,p), value in holm(family).items():
            done[name]['pairs'][p]['holm'] = value
    return schedule, done


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', action='store_true', help='Print all derived metrics as JSON')
    parser.add_argument('--complete', action='store_true', help='Require all four audited plans')
    args = parser.parse_args()
    schedule, studies = calculate()
    if args.complete:
        require(len(studies) == 4, 'Incomplete family of studies')
    if args.json:
        print(json.dumps(studies, ensure_ascii=False, indent=2, allow_nan=False))
        return
    for name, plan in schedule['plans'].items():
        print(plan['title'])
        if name not in studies:
            print('  Нет завершённого аудита')
            continue
        for client, row in studies[name]['products'].items():
            print(f"  {schedule['clients'][client]:<20} {row['passed']:>2}/{row['matched']:<3}  "
                  f"p50 {row['median']:6.2f} s    p95 {row['p95']:6.2f} s    {row['calls']:3d} calls")


if __name__ == '__main__':
    main()
