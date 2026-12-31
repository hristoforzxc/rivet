"""Rebuild the five-benchmark comparison from the four original public ledgers."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from statistics import fmean, median

from . import five_protocol as protocol, panel_stats, study_report
from .panel_data import CLIENTS, _count, _finite, canonical, digest
from .scorecard import holm, require


def _ratio(a, b):
    return a / b if a is not None and b else None


def _average(numbers):
    values = list(numbers)
    return fmean(values) if values and None not in values else None


def _client(rows, planned):
    """A matched task contributes exactly once to every client's metrics."""
    common = [(r, point) for matched, r, point in rows if matched]
    earned = sum(point for _, _, point in rows if point is not None)
    missing = sum(point is None for _, _, point in rows)
    require(len(rows) == planned and len(common) <= planned - missing, 'Unequal selection')
    n = len(common)
    solved = sum(point for r, point in common)
    costs = sum(r['usage']['quarter_micro_usd'] for r, _ in common)
    times = [r['seconds'] for r, _ in common]
    local = [point for r, point in common if r['status'] == 'score' and not r['usage']['calls']]
    return dict(matched=n, correct=solved, accuracy=_ratio(100 * solved, n),
                local=len(local), local_correct=sum(local), calls=sum(r['usage']['calls'] for r, _ in common),
                timeouts=sum(r['timeout'] for r, _ in common), missing_usage=sum(r['usage']['missing_usage'] for r, _ in common),
                mean_seconds=_average(times), median_seconds=median(times) if n else None,
                cost_units=costs, usd=costs / 4e6, mean_usd=_ratio(costs, n * 4e6),
                per_solution=_ratio(costs, solved * 4e6), observed=planned-missing, observed_correct=earned,
                bounds=[100 * earned / planned, 100 * (earned + missing) / planned])


def _differences(groups, full):
    available = [v for group in groups.values() for v in group]
    result = dict(wins=available.count(1), ties=available.count(0), losses=available.count(-1),
                  delta=None, exact_p=None, holm_p=None, interval95=None)
    drops = {}
    for skip in groups:
        rest = _average(_average(v) for name, v in groups.items() if name != skip)
        drops[skip] = None if rest is None else 100 * rest
    result['omitting'] = drops
    if all(groups.values()):
        result['delta'] = 100 * fmean(fmean(v) for v in groups.values())
    if full:
        check = panel_stats.paired(list(groups.values()), uncertainty=True)
        require(check['tasks'] == len(available) and abs(result['delta']-check['delta_points']) < 1e-9
                and all(result[k] == check[k] for k in ('wins', 'ties', 'losses')), 'Different paired comparison')
        result.update(exact_p=check['p'], interval95=check['interval95'])
    return result


def _point(ledger, task, client):
    key = task + '.' + client
    if ledger is None or key not in ledger.grades:
        return None, None
    row = ledger.accepted[key]
    score = ledger.grades[key]['result']
    value = score['points']
    require(type(value) is int and value in (0, 1) and score['passed'] is bool(value)
            and (row['status'] == 'score' or not value) and row['seconds'] is not None,
            'Expected binary grades with measured time')
    return row, value


def _end_of_trial(row):
    usage = row['usage']
    require(all(_count(usage[k]) for k in ('calls', 'missing_usage', 'quarter_micro_usd'))
            and usage['missing_usage'] <= usage['calls'], 'Invalid cost or usage')
    start = datetime.fromisoformat(row['utc'])
    duration = row['seconds']
    require(start.utcoffset() is not None and (_finite(duration) or duration is None and row['status'] == 'infra'),
            'Invalid time or duration')
    return start + timedelta(seconds=duration or 0)


def _study(ledger, plan):
    if ledger is None:
        return dict(manifest=None, plan=plan['id'], attempts=0, infra=0, matched=0, scored=0, planned=len(plan['slots']),
                    cost_units=0, complete=False, closed=False, end=None)
    require(canonical(ledger.plan) == canonical(plan), 'Ledger does not belong to this plan')
    status = ledger.status
    require(not ledger.calls and set(ledger.grades) == set(ledger.accepted) and len(ledger.trials) == status['attempts']
            and len(ledger.grades) == status['scored'] == status['accepted'] and len(plan['slots']) == status['planned'],
            'Missing scores, extra judges or inconsistent run totals')
    slots = {s['key'] for s in plan['slots']}
    accepted = [t for t in ledger.trials if t['status'] != 'infra']
    require(all(t['key'] in slots for t in ledger.trials) and len(accepted) == status['accepted']
            and status['infra'] == status['attempts'] - len(accepted)
            and {t['key']: t for t in accepted} == ledger.accepted, 'Inconsistent accepted attempts')
    dates = [_end_of_trial(t) for t in ledger.trials]
    cost = sum(row['usage']['quarter_micro_usd'] for row in ledger.trials)
    require(cost / 4e6 == status['estimated_usd'], 'Different overall study cost')
    return dict(manifest=ledger.manifest, plan=plan['id'], attempts=status['attempts'], infra=status['infra'],
                matched=status['matched_tasks'], scored=status['scored'], planned=status['planned'], cost_units=cost,
                complete=status['complete'], closed=status['complete'] or panel_stats.closed_with_gaps(status),
                end=max(dates).astimezone(timezone.utc).isoformat() if dates else None)


def assemble(plans, ledgers):
    """Call after validating the input protocols, without using client grades for selection."""
    require(list(ledgers) == list(plans) == list(protocol.TRIALS), 'Unexpected study order')
    studies = {k: _study(ledgers[k], p) for k, p in plans.items()}
    collected = {k: {c: [] for c in CLIENTS} for k in protocol.SIZES}
    owners = {}
    for name, plan in plans.items():
        matches = 0
        for q in plan['questions']:
            suite = protocol.category(q)
            require(owners.setdefault(suite, name) == name, 'Suite crosses studies')
            cells = {c: _point(ledgers[name], q['id'], c) for c in CLIENTS}
            matched = all(s is not None for _, s in cells.values())
            matches += matched
            for c, (row, value) in cells.items():
                collected[suite][c].append((matched, row, value))
        require(matches == studies[name]['matched'], 'Inconsistent count of matched tasks')
    suites = {}
    for label, size in protocol.SIZES.items():
        clients = {c: _client(collected[label][c], size) for c in CLIENTS}
        n = clients['rivet']['matched']
        require(all(d['matched'] == n for d in clients.values()), 'Not a common sample')
        suites[label] = dict(planned=size, matched=n, clients=clients, trial=owners[label],
                             version=plans[owners[label]]['clients']['rivet']['version'])
    total = sum(protocol.SIZES.values())
    count = sum(v['matched'] for v in suites.values())
    full = count == total
    require(full == all(s['complete'] for s in studies.values()), 'Different completion status')
    results = {}
    for client in CLIENTS:
        per = [s['clients'][client] for s in suites.values()]
        rows = [r for suite in collected.values() for r in suite[client]]
        merged = _client(rows, total)
        for key in ('correct', 'matched', 'cost_units', 'calls', 'local', 'local_correct', 'missing_usage', 'timeouts'):
            require(merged[key] == sum(r[key] for r in per), 'Different combined denominators')
        balanced = {k: _average(r[k] for r in per) for k in ('accuracy', 'mean_usd', 'mean_seconds')}
        balanced['bounds'] = [fmean(r['bounds'][i] for r in per) for i in range(2)]
        results[client] = dict(pooled=merged, macro=balanced)
    rivalries = {}
    for other in list(CLIENTS)[1:]:
        groups = {k: [a-b for (ok, _, a), (_, _, b) in zip(g['rivet'], g[other], strict=True) if ok]
                  for k, g in collected.items()}
        pair = _differences(groups, full)
        our, peer = results['rivet'], results[other]
        require(pair['wins'] - pair['losses'] == our['pooled']['correct'] - peer['pooled']['correct']
                and pair['wins'] + pair['losses'] + pair['ties'] == count, 'Different win totals')
        if pair['delta'] is not None:
            require(abs(pair['delta'] - (our['macro']['accuracy'] - peer['macro']['accuracy'])) < 1e-9,
                    'Different weighted margin')
        pair['ratio'] = dict(accuracy=_ratio(our['macro']['accuracy'], peer['macro']['accuracy']),
                             mean_seconds=_ratio(peer['macro']['mean_seconds'], our['macro']['mean_seconds']),
                             mean_usd=_ratio(peer['macro']['mean_usd'], our['macro']['mean_usd']),
                             per_solution=_ratio(peer['pooled']['per_solution'], our['pooled']['per_solution']))
        rivalries[other] = pair
    if full:
        for other, p in holm({c: r['exact_p'] for c, r in rivalries.items()}).items():
            rivalries[other]['holm_p'] = p
    end = max((r['end'] for r in studies.values() if r['end']), default=None)
    return dict(protocol=digest(protocol.summary(plans)), version=1, studies=studies, suites=suites, results=results,
                contrasts=rivalries, complete=full, closed=all(r['closed'] for r in studies.values()), end=end,
                matched=count, planned=total, model=plans['field']['model'],
                versions={k: r['version'] for k, r in plans['field']['clients'].items() if k != 'rivet'},
                cost_usd=sum(s['cost_units'] for s in studies.values()) / 4e6)


def read(root=protocol.ROOT, *, partial=False, expected=None):
    plans = protocol.load(root)
    ledgers = {}
    for name, (relative, _) in protocol.TRIALS.items():
        folder = root / 'benchmarks' / relative.split('/')[0] / name
        if not folder.exists() and partial:
            ledgers[name] = None
            continue
        require(folder.is_dir() and not folder.is_symlink(), 'Missing public ledger, partial results need --partial')
        module = study_report.STUDIES[name]
        ledgers[name] = module.read_public(folder)
    report = assemble(plans, ledgers)
    require(report['complete'] or partial, 'Incomplete data requires --partial')
    require(report['matched'] > 0, 'No common questions')
    require(expected is None or digest(report) == expected, 'Unexpected result digest')
    return report
