"""Сравнить проверки Rivet с оценкой судьи в полных тройках одного плана."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
import sys

from tools import paired


_REVIEW_LABELS = {
    'consumer': 'запросов примера API',
    'challenge': 'запросов теста',
    'probe_skipped': 'явных пропусков',
    'direct_review': 'прямых ревью',
    'regression_review': 'разборов регрессий',
}


def _review_counts(events):
    # The driver records emitted kinds only. A request alone says nothing about execution.
    if not isinstance(events, dict):
        return {}
    return {kind: n for kind in _REVIEW_LABELS if type(n := events.get(kind)) is int and n >= 0}


def _probe_counts(events, verification):
    if not isinstance(events, dict) or any(type(n) is not int or n < 0 for n in events.values()):
        return {}
    # Before 0.5, starts, results and replays all used 'check'. Require split outcomes.
    starts = events.get('check', 0)
    passed = events.get('check_passed', 0)
    failed = events.get('check_failed', 0)
    regressions = events.get('regression', 0)
    replays = events.get('replay', 0)
    if not starts or starts != passed + failed + regressions or verification not in ('passed', 'failed', 'stale'):
        return {}
    if verification == 'failed' and not (failed or regressions):
        return {}
    # Direct call i can replay at most i-1 earlier distinct snippets. An
    # automatic regression needs a prior pass in addition to the trigger.
    direct = starts - replays
    if direct < 1 or replays > direct * (direct - 1) // 2 or replays and not passed:
        return {}
    if regressions and (not passed or replays and direct == 2 and passed < 2):
        return {}
    # A green finish needs a pass per snippet, plus a prior pass if one regressed.
    if verification == 'passed' and passed < 1 + bool(replays) + bool(regressions):
        return {}
    return dict(attempts=1, starts=starts, passed=passed, failed=failed, regressions=regressions,
                replays=replays, recovered=int(verification == 'passed' and failed + regressions > 0))


def _rows(root, triples):
    # verify guarantees a contiguous chain ending in the only valid attempt for each matched slot.
    latest = {p.name.partition('.')[0]: p for p in sorted((root / 'attempts').glob('*-rivet.*.json'))}
    suites = defaultdict(list)
    for (task, suite, repeat), triple in sorted(triples.items()):
        client = paired._read(latest[f'{task}-{repeat}-rivet'])['client']
        check = client.get('verification')
        # The legacy verified=False cannot distinguish failed, stale and skipped checks.
        if check not in ('passed', 'failed', 'stale', 'not_run', 'disabled'):
            check = 'нет статуса'
        events = client.get('events')
        counts = _probe_counts(events, check) | _review_counts(events)
        suites[suite].append((task, repeat, check, triple, counts))
    return suites


def _counts(counts):
    return ', '.join(f'{label}: {n}' for label, n in counts.most_common())


def _suite(name, planned, rows):
    print(f'\n{name} · полные тройки: {len(rows)}/{planned}')
    if not rows:
        return
    checks, judge, reasons = Counter(), Counter(), Counter()
    totals, coverage = Counter(), Counter()
    missed, false_alarms = [], []
    wins, losses = defaultdict(Counter), defaultdict(list)
    for task, repeat, check, triple, counts in rows:
        status, reason = triple['rivet']['status'], triple['rivet']['reason']
        checks[check] += 1
        totals.update(counts)
        coverage.update(counts.keys())
        judge[status] += 1
        if check == 'passed' and status == 'fail':
            missed.append(f'{task}#{repeat}')
        if check == 'failed' and status == 'pass':
            false_alarms.append(f'{task}#{repeat}')
        if status == 'pass':
            continue
        if status != 'fail' and not re.fullmatch('[a-z][a-z0-9_-]{0,47}', reason):
            reason = 'другое'
        why = f'{status}: {reason}'
        reasons[why] += 1
        peers = [paired.PRODUCTS[p] for p in paired.PEERS if triple[p]['status'] == 'pass']
        if peers:
            wins[task].update(peers)
            losses[task].append(f'#{repeat} {check} → {why}')

    print(f"  Судья принял: {judge['pass']}, отклонил: {judge['fail']} · без оценки — "
          f"лимит: {judge['budget']}, ошибка клиента: {judge['client']}")
    print('  Проверки Rivet:', _counts(checks))
    if totals['attempts']:
        print(f"  Запуски проверок (охват попыток: {totals['attempts']}/{len(rows)}): {totals['starts']}, "
              f"из них автоповторов: {totals['replays']} · успехов: {totals['passed']}, "
              f"регрессий: {totals['regressions']}, других ошибок: {totals['failed']} · "
              f"попыток с итогом passed после ошибки: {totals['recovered']}")
    reviews = [f'{label}: {totals[kind]} ({coverage[kind]}/{len(rows)})'
               for kind, label in _REVIEW_LABELS.items() if coverage[kind]]
    if reviews:
        print('  События ревью (охват попыток):', ' · '.join(reviews))
    for label, cases in [('прошли, судья отклонил', missed), ('не прошли, судья принял', false_alarms)]:
        print(f'  Проверки {label}: {len(cases)}' + (' · ' + ', '.join(cases) if cases else ''))
    if reasons:
        print('  Причины:', _counts(reasons))
    print('  Приоритеты по числу побед соперников:', len(losses))
    for task in sorted(losses, key=lambda t: (-wins[t].total(), -len(losses[t]), t)):
        print(f"    {task} · {_counts(wins[task])} · {'; '.join(losses[task])}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='каталог запуска с audit.json')
    root = parser.parse_args(argv).root
    try:
        result, triples = paired.verify(root)
        rows = _rows(root, triples)
        print(f"Rivet · план {result['kind']} {result['id'][:12]}")
        for name, suite in result['suites'].items():
            _suite(name, suite['planned'], rows[name])
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, OverflowError, RecursionError):
        print('Ошибка сверки. Проверьте каталог запуска через tools.paired.', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
