"""Recompute the eight-suite comparison, offline, with Python's standard library."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from random import Random
from statistics import median

from .panel_data import BINARY, CLIENTS, DATA, SUITES, Panel, read_panel
from .scorecard import holm, require


RESAMPLES = 10000


def closed_with_gaps(status):
    """Every slot is scored or out of retries. No grades are still pending."""
    return (not status['complete'] and status['exhausted'] > 0 and
            status['accepted'] + status['exhausted'] == status['planned'] and
            status['scored'] == status['accepted'] and status['remaining_grader_requests'] == 0)


def _average(values):
    return math.fsum(values) / len(values) if values else None


def _ratio(a, b):
    return a / b if a is not None and b and b > 0 else None


def sign_flip(groups):
    """Exact two-sided paired test of an equally weighted mean of suite means.

    An exchange of the two labels within a task negates the paired difference.
    Work with integers, collapse repeated weights and split the distribution
    in two so that even very different suite sizes remain tractable.
    """
    if not groups or not all(groups):
        return None
    scale = math.lcm(*map(len, groups))
    values = [x * (scale // len(group)) for group in groups for x in group if x]
    threshold = abs(sum(values))
    if not threshold:
        return 1.0
    sides = [{0: 1}, {0: 1}]
    for weight, n in Counter(map(abs, values)).most_common():
        weights = [(weight * (2*i-n), math.comb(n, i)) for i in range(n+1)]
        side = int(len(sides[0]) > len(sides[1]))
        dist = defaultdict(int)
        for start, count in sides[side].items():
            for delta, ways in weights:
                dist[start + delta] += count * ways
        sides[side] = dist
    # Use symmetry to sum only the upper tail. Include outcomes at the observed difference.
    high = sorted(sides[1].items())
    at, tail, total = len(high), 0, 0
    for value, ways in sorted(sides[0].items()):
        while at and value + high[at-1][0] >= threshold:
            at -= 1
            tail += high[at][1]
        total += ways * tail
    return 2 * total / (1 << len(values))


def _interval(groups):
    """Percentile interval over paired task resamples, stratified by suite."""
    if not groups or any(len(g) < 2 for g in groups):
        return None
    rng = Random(188103)
    # Constant strata stay constant. Never use bootstrap samples as extra trials.
    constant = sum(g[0] for g in groups if len(set(g)) == 1)
    parts = [(g, len(g)) for g in groups if len(set(g)) > 1]
    if not parts:
        return None
    samples = sorted(100 * (constant + math.fsum(sum(rng.choices(g, k=n)) / n for g, n in parts))
                     / len(groups) for _ in range(RESAMPLES))
    return [samples[RESAMPLES // 40 - 1], samples[-RESAMPLES // 40 - 1]]


def paired(groups, *, uncertainty=False):
    values = [v for group in groups for v in group]
    stats = dict(wins=sum(v > 0 for v in values), losses=sum(v < 0 for v in values), ties=values.count(0),
                 tasks=len(values), delta_points=None, p=None, interval95=None)
    if groups and all(groups):
        stats['delta_points'] = 100 * _average([_average(g) for g in groups])
        stats['p'] = sign_flip(groups)
        if uncertainty:
            stats['interval95'] = _interval(groups)
    return stats


def _telemetry(trials):
    costs = [t['usage']['quarter_micro_usd'] for t in trials]
    times = [t['seconds'] for t in trials if t['seconds'] is not None]
    usage = Counter()
    effort = Counter()
    for t in trials:
        u = t['usage']
        usage.update({k: v for k, v in u.items() if k != 'effort'})
        effort.update(u['effort'])
    return dict(runs=len(trials), no_api=sum(not t['usage']['calls'] and t['seconds'] is not None for t in trials),
                timeouts=sum(t.get('timeout') is True for t in trials),
                interrupted=len(trials)-len(times), status=dict(Counter(t.get('status') or t.get('failure') or 'ok'
                                                                       for t in trials)),
                reasons=dict(Counter(t['reason'] for t in trials if t['reason'])),
                seconds=sum(times), median_seconds=median(times) if times else None,
                measured_usd=sum(costs)/4e6, mean_usd=sum(costs)/(4e6*len(costs)) if costs else None,
                usage=dict(usage), effort=dict(effort))


def _detail(panel, product, tasks, suite):
    results = [panel.grades[f'{name}.{product}']['result'] for name in tasks]
    points = [r['points'] for r in results]
    stats = dict(passed=sum(r['passed'] for r in results), tasks=len(results),
                 score=100 * _average(points) if results else None)
    if suite == 'aa':
        stats['grades'] = dict(Counter(r['grade'] for r in results))
    elif suite == 'ifeval':
        checks = [c for r in results for c in r.get('checks', [])]
        stats.update(instructions_passed=sum(checks), instructions_checked=len(checks))
    return stats


def _bounds(panel, product):
    """Range of possible planned scores given every observed grade, matched or not."""
    per_suite = {}
    for suite, size in panel.plan['suites'].items():
        scored = [panel.grades[s['key']]['result']['points'] for s in panel.plan['slots']
                  if s['suite'] == suite and s['product'] == product and s['key'] in panel.grades]
        missing = size - len(scored)
        low = sum(scored) - (missing if suite == 'aa' else 0)
        per_suite[suite] = [100 * low / size, 100 * (sum(scored)+missing) / size]
    return dict(primary=[_average([per_suite[s][i] for s in BINARY]) for i in (0, 1)], suites=per_suite)


def _outcomes(panel, tasks, product):
    suites = {s: _detail(panel, product, group, s) for s, group in tasks.items()}
    primary = _average([suites[s]['score'] for s in BINARY]) if all(tasks[s] for s in BINARY) else None
    scored = [panel.accepted[f'{name}.{product}'] for group in tasks.values() for name in group]
    return dict(primary=primary, binary_passed=sum(suites[s]['passed'] for s in BINARY),
                binary_tasks=sum(len(tasks[s]) for s in BINARY), suites=suites, matched=_telemetry(scored))


def _api_sensitivity(panel, tasks):
    """Secondary diagnostic. Drop a whole task if any selected run made no calls."""
    omitted = {}
    for group in tasks.values():
        for name in group:
            missing = [p for p in CLIENTS if not panel.accepted[f'{name}.{p}']['usage']['calls']]
            if missing:
                omitted[name] = missing
    common = {s: [name for name in group if name not in omitted] for s, group in tasks.items()}
    return dict(omitted=omitted, matched=common, products={p: _outcomes(panel, common, p) for p in CLIENTS})


def report(panel: Panel, *, uncertainty=True):
    tasks = {s: panel.matched(s) for s in SUITES}
    names = [task for group in tasks.values() for task in group]
    require(len(names) == panel.status['matched_tasks'], 'Unexpected number of matched tasks')
    products, comparisons = {}, {}
    for product in CLIENTS:
        trials = [r for r in panel.trials if r['key'].endswith('.' + product)]
        products[product] = dict(**_outcomes(panel, tasks, product), attempted=_telemetry(trials),
                                 infra=sum(t['status'] == 'infra' for t in trials), bounds=_bounds(panel, product))
    for peer in CLIENTS.keys() - {'rivet'}:
        diffs = {s: [panel.grades[f'{name}.rivet']['result']['points'] -
                     panel.grades[f'{name}.{peer}']['result']['points'] for name in group]
                 for s, group in tasks.items()}
        comparison = paired([diffs[s] for s in BINARY], uncertainty=uncertainty)
        rivet, other = products['rivet'], products[peer]
        comparison.update(quality_ratio=_ratio(rivet['primary'], other['primary']),
                          suites={s: paired([g]) for s, g in diffs.items()},
                          time_ratio=_ratio(other['matched']['median_seconds'], rivet['matched']['median_seconds']),
                          cost_ratio=_ratio(other['matched']['mean_usd'], rivet['matched']['mean_usd']))
        comparisons[peer] = comparison
    if all(c['p'] is not None for c in comparisons.values()):
        for peer, value in holm({p: c['p'] for p, c in comparisons.items()}).items():
            comparisons[peer]['holm_p'] = value
    return dict(plan=panel.plan['id'], manifest=panel.manifest, status=panel.status, matched=tasks,
                products=products, paired=comparisons, judge=_telemetry(panel.calls),
                api_sensitivity=_api_sensitivity(panel, tasks))


def _fmt(value, digits=1):
    return f'{value:.{digits}f}' if value is not None else '—'


def table(panel, stats):
    info = panel.status
    stage = 'Complete' if info['complete'] else 'Incomplete'
    if closed_with_gaps(info):
        stage += ' (closed, retries exhausted)'
    lines = [f"{stage} · {info['matched_tasks']}/{len(panel.plan['questions'])} tasks scored for all five clients",
             '', '| Metric | ' + ' | '.join(CLIENTS.values()) + ' |', '|---|' + '---:|' * len(CLIENTS)]
    clients = stats['products']

    def row(label, render):
        lines.append('| ' + label + ' | ' + ' | '.join(render(clients[x]) for x in CLIENTS) + ' |')

    for suite, label in SUITES.items():
        group = stats['matched'][suite]
        if suite == 'aa':
            row(f'{label} (index, n={len(group)})', lambda p: _fmt(p['suites']['aa']['score']))
        else:
            row(label, lambda p: f"{p['suites'][suite]['passed']}/{len(group)}" if group else '—')
    row('Mean of seven pass rates (%)', lambda p: _fmt(p['primary']))
    row('Median time (s)', lambda p: _fmt(p['matched']['median_seconds']))
    row('Estimated USD per task', lambda p: _fmt(p['matched']['mean_usd'], 5))
    row('Calls lacking usage', lambda p: str(p['matched']['usage'].get('missing_usage', 0)))
    row('Trials without API calls', lambda p: str(p['matched']['no_api']))
    row('Infrastructure failures (all attempts)', lambda p: str(p['infra']))
    reduced = stats['api_sensitivity']
    if reduced['omitted']:
        clients = reduced['products']
        row('All five called the API · binary passes', lambda p: f"{p['binary_passed']}/{p['binary_tasks']}"
            if p['binary_tasks'] else '—')
        row('All five called the API · seven-suite mean (%)', lambda p: _fmt(p['primary']))
        row('All five called the API · AA index', lambda p: _fmt(p['suites']['aa']['score']))
    lines += ['', '| Rivet vs. | Wins | Ties | Losses | Δ (pp) | 95% interval | p (Holm) |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for name in tuple(CLIENTS)[1:]:
        c = stats['paired'][name]
        ci = ' to '.join(map(_fmt, c['interval95'])) if c['interval95'] else '—'
        lines.append(f"| {CLIENTS[name]} | {c['wins']} | {c['ties']} | {c['losses']} | "
                     f"{_fmt(c['delta_points'])} | {ci} | {_fmt(c.get('holm_p'), 4)} |")
    lines += ['', 'Paired tests use the seven binary suites. Time and estimated cost use all matched tasks.',
              'Only reported tokens contribute to cost. The provider may bill differently.',
              f"Plan {panel.plan['id']}", f'Manifest {panel.manifest}']
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', nargs='?', type=Path, default=DATA)
    parser.add_argument('--expect', help='Independently recorded public manifest ID')
    parser.add_argument('--complete', action='store_true', help='Reject incomplete journals')
    parser.add_argument('--json', action='store_true', help='All metrics, paired tests, and missing-score bounds')
    args = parser.parse_args(argv)
    panel = read_panel(args.root, expected=args.expect, complete=args.complete)
    stats = report(panel)
    if args.json:
        print(json.dumps(stats, sort_keys=True, allow_nan=False, indent=2))
    else:
        print(table(panel, stats))


if __name__ == '__main__':
    main()
