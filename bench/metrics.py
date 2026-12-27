"""Paired quality on complete triples; resource use on every recorded attempt."""

from collections import Counter, defaultdict
from math import ceil, comb, fsum
from statistics import median


_PRODUCTS = {'rivet': 'Rivet', 'freehand': 'FreeHand', 'opencode': 'OpenCode'}
_SUITES = {'workshop': 'Мастерская', 'humaneval': 'HumanEval', 'mbpp': 'MBPP'}
_FULL = {'workshop': (8, 4), 'humaneval': (164, 1), 'mbpp': (427, 1)}


def _was_completed(event):
    if 'completed' in event:
        return event['completed'] is True
    # Legacy reports: these validation failures occur only after completion.
    return not event.get('failure') or (event['failure'] == 'protocol' and event.get('reason') in (
        'response_model', 'response_effort', 'invalid_usage', 'output_limit_exceeded', 'invalid_output'))


def _cost(rows):
    events = [event for row in rows for event in row['api']['events']]
    effort = Counter(e['effort'] for e in events if e.get('effort') and _was_completed(e))
    return {
        'attempts': len(rows), 'reruns': sum(row['attempt'] > 1 for row in rows),
        'retries': sum(max(0, len(e.get('attempts', ())) - 1) for e in events),
        'seconds': fsum(row['elapsed'] for row in rows), 'effort': dict(effort),
        **{field: sum(row['api'][field] for row in rows) for field in ('calls', 'input', 'output')},
    }


def _mcnemar(wins, losses):
    """Twice the smaller Binomial(n, 1/2) tail, conditional on discordance."""
    n = wins + losses
    tail = sum(comb(n, i) for i in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / (1 << n))


def _suite(name, groups, valid):
    repeats = Counter(task for task, _ in groups)
    tasks, runs = _FULL[name]
    matched = [group for group in groups.values() if group.keys() == _PRODUCTS.keys()
               and all(key in valid for key in group.values())]
    n = len(matched)
    single = name != 'workshop' and len(repeats) == len(groups)
    products, solved = {}, {}
    for product in _PRODUCTS:
        rows = [valid[group[product]] for group in matched]
        solved[product] = {i for i, row in enumerate(rows) if row['status'] == 'pass'}
        times = sorted(row['elapsed'] for row in rows)
        products[product] = {
            'passed': len(solved[product]), 'rate': len(solved[product]) / n if n else None,
            'cost': _cost(rows),
            'median': median(times) if n else None, 'p95': times[ceil(.95 * n) - 1] if n else None,
        }
    pairs = {}
    rivet = solved.pop('rivet')
    for peer, other in solved.items():
        wins, losses = len(rivet - other), len(other - rivet)
        pairs[peer] = {
            'wins': wins, 'losses': losses, 'ties': n - wins - losses,
            'delta': wins - losses, 'delta_pp': 100 * (wins - losses) / n if n else None,
            'p': _mcnemar(wins, losses) if n and single else None,
        }
    return {
        'planned': len(groups), 'matched': n, 'tasks': len(repeats),
        'full_size': len(repeats) == tasks and set(repeats.values()) == {runs},
        'products': products, 'pairs': pairs,
    }


def summarize(plan: dict, attempts: list[dict]) -> dict:
    """Count valid slots separately from matched task/repetition triples."""
    groups = defaultdict(dict)
    owners, valid = {}, {}
    by_product = defaultdict(list)
    infra = Counter()
    for slot in plan['slots']:
        key, product = slot['key'], slot['product']
        group = groups[slot['suite']].setdefault((slot['task'], slot['repeat']), {})
        if key in owners or product not in _PRODUCTS or product in group:
            raise ValueError('invalid or duplicate planned slot')
        owners[key] = product
        group[product] = key
    for row in attempts:
        key = row['key']
        if key not in owners:
            raise ValueError('unknown slot')
        by_product[owners[key]].append(row)
        if row['status'] == 'infra':
            infra[row['reason']] += 1
        elif key in valid:
            raise ValueError('duplicate valid result')
        else:
            valid[key] = row

    suites = {name: _suite(name, group, valid) for name, group in groups.items()}
    complete = len(valid) == len(owners)
    lead = plan['kind'] == 'full' and complete and suites.keys() == _FULL.keys() and all(
        suite['full_size'] and suite['matched'] == suite['planned']
        and all(pair['delta'] > 0 for pair in suite['pairs'].values())
        for suite in suites.values())
    return {
        'kind': plan['kind'], 'id': plan['id'], 'lead': lead, 'complete': complete,
        'valid': len(valid), 'planned': len(owners), 'infra': infra.total(),
        'infra_by_reason': dict(infra), 'suites': suites, 'totals': _cost(attempts),
        'costs': {product: _cost(by_product[product]) for product in _PRODUCTS},
    }


def _number(value, spec='.2f'):
    return '—' if value is None else format(value, spec).replace('.', ',')


def _counts(counts):
    return ', '.join(f'{name}: {count}' for name, count in sorted(counts.items())) or '—'


def markdown(summary: dict) -> str:
    kind = {'pilot': 'Пилот', 'calibration': 'Калибровка', 'full': 'Полный план'}[summary['kind']]
    if summary['kind'] == 'calibration':
        verdict = 'Задачи выбраны по предыдущим результатам. По калибровке лидерство не оценивается.'
    elif summary['kind'] == 'pilot':
        verdict = 'По пилоту лидерство не оценивается.'
    elif not summary['complete']:
        verdict = 'План ещё не завершён. Результаты предварительные.'
    elif summary['lead']:
        verdict = 'Во всех трёх наборах у Rivet больше успешных запусков, чем у каждого соперника.'
    else:
        verdict = 'Критерий лидерства на полном плане не выполнен.'
    reasons = f" ({_counts(summary['infra_by_reason'])})" if summary['infra'] else ''
    lines = [f'# {kind} · сравнение агентов', '', f"План: `{summary['id']}`  ",
             f"Зачтено запусков: {summary['valid']} из {summary['planned']}. "
             f"Сбоев инфраструктуры: {summary['infra']}{reasons}.",
             '', f'**{verdict}** Результаты относятся только к этим задачам и условиям.', '',
             'В зачёт идут только тройки с результатом всех агентов на одной задаче в одном повторе. '
             'Сбои инфраструктуры исключены, ошибки клиента и исчерпание лимита считаются неудачами.']
    for name, suite in summary['suites'].items():
        lines += ['', f"## {_SUITES[name]} · полных троек: {suite['matched']} из {suite['planned']}", '',
                  '| Агент | Успехи | Доля | Медиана, с | p95, с |', '|---|---:|---:|---:|---:|']
        for product, row in suite['products'].items():
            lines.append(f"| {_PRODUCTS[product]} | {row['passed']} | {_number(row['rate'], '.1%')} "
                         f"| {_number(row['median'])} | {_number(row['p95'])} |")
        lines += ['', '| Rivet против | Победы | Поражения | Ничьи | Разница | Разница, п. п. | p |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for peer, pair in suite['pairs'].items():
            lines.append(f"| {_PRODUCTS[peer]} | {pair['wins']} | {pair['losses']} | {pair['ties']} "
                         f"| {pair['delta']:+d} | {_number(pair['delta_pp'], '+.2f')} "
                         f"| {_number(pair['p'], '.4g')} |")
    lines += ['', 'p95 — время, за которое завершились не менее 95 % запусков. '
              'Разница — число успехов Rivet минус число успехов соперника.', '',
              'p — результат точного двустороннего теста Мак-Немара без поправки на множественные сравнения. '
              'Тест применён только к публичным наборам с одним запуском на задачу. '
              'Повторы в мастерской нельзя считать независимыми. '
              'Лидерство определяется числом успехов, а не статистической значимостью.', '',
              '## Затраты всех попыток, включая сбои', '',
              '| Агент | Попытки | Перезапуски | Вызовы API | Повторы API | Вход, токены | Выход, токены | Всего, с |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for product, cost in [*summary['costs'].items(), ('total', summary['totals'])]:
        lines.append(f"| {_PRODUCTS.get(product, 'Итого')} | {cost['attempts']} | {cost['reruns']} "
                     f"| {cost['calls']} | {cost['retries']} | {cost['input']} | {cost['output']} "
                     f"| {_number(cost['seconds'])} |")
    lines += ['', f"Уровень рассуждения в завершённых ответах: {_counts(summary['totals']['effort'])}."]
    return '\n'.join(lines) + '\n'
