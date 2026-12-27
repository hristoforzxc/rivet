"""Независимая сверка парных результатов по сохранённым данным аудита."""

import argparse
import builtins
from collections import Counter, defaultdict
import csv
import hashlib
from io import StringIO
import json
from math import comb, fsum, isfinite
import os
from pathlib import Path, PureWindowsPath
import re
from statistics import median
import sys


PRODUCTS = {'rivet': 'Rivet', 'opencode': 'OpenCode', 'freehand': 'FreeHand'}
PEERS = ('opencode', 'freehand')
FULL = {'workshop': (8, 4), 'humaneval': (164, 1), 'mbpp': (427, 1)}
_RETRY_ERRORS = {408: 'timeout', 429: 'rate', 500: 'transport', 502: 'transport', 503: 'transport', 504: 'timeout'}
# This verifier must also work without importing the runner from a saved study.
_OBSERVED_EFFORTS = (None, 'none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max', 'auto', 'other')


def _digest(data):
    text = json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    return hashlib.sha256(text.encode()).hexdigest()


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('Повтор поля JSON')
    return obj


def _read(path, *, sealed=True):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'Ожидался файл: {path.name}')
    obj = json.loads(path.read_bytes(), object_pairs_hook=_unique)
    if sealed:
        claimed = obj.pop('id')
        if _digest(obj) != claimed:
            raise ValueError(f'Не совпадает SHA-256: {path.name}')
        obj['id'] = claimed
    return obj


def _slots(plan):
    if (type(plan['schema']) is not int or plan['schema'] not in (1, 2)
            or plan['kind'] not in ('pilot', 'calibration', 'full')):
        raise ValueError('Неизвестная схема или вид плана')
    if (plan['sent_effort'] is not None or plan['observed_effort_required'] not in (None, 'medium')
            or plan['schema'] == 1 and plan['observed_effort_required'] is None):
        raise ValueError('Неверный уровень рассуждения в плане')
    if (not isinstance(plan['model'], str) or not plan['model'].strip()
            or any(type(plan[k]) is not int or plan[k] < 1 for k in ('calls', 'output'))):
        raise ValueError('Неверная модель или лимиты плана')
    owners, groups = {}, defaultdict(dict)
    for slot in plan['slots']:
        task, suite, repeat = slot['task'], slot['suite'], slot['repeat']
        key, product = slot['key'], slot['product']
        if (suite not in FULL or not re.fullmatch(suite + '-[a-z0-9_-]+', task)
                or type(repeat) is not int or repeat < 1 or product not in PRODUCTS
                or key != f'{task}-{repeat}-{product}' or key in owners):
            raise ValueError('Некорректный или повторный слот плана')
        owners[key] = product
        groups[suite].setdefault((task, repeat), {})[product] = key
    if (not owners or {t for group in groups.values() for t, _ in group} != plan['tasks'].keys()
            or any(not re.fullmatch('[0-9a-f]{64}', h) for h in plan['tasks'].values())
            or any(slots.keys() != PRODUCTS.keys() or (i > 1 and (t, i - 1) not in group)
                   for group in groups.values() for (t, i), slots in group.items())):
        raise ValueError('Неполные тройки или пропуски в плане')
    return owners, groups


def _usage(plan, api):
    events = api['events']
    if not api['failure'] and api['reason'] != '':
        raise ValueError('Указана причина сбоя API без ошибки')
    if type(api['calls']) is not int or api['calls'] != len(events) or len(events) > plan['calls']:
        raise ValueError('Не сходится число вызовов')
    tokens, efforts, retries = Counter(), [], 0
    for i, event in enumerate(events):
        attempts, usage, failure = event['attempts'], event['usage'], event['failure']
        if (not 1 <= len(attempts) <= 2 or event['sent_effort'] is not None
                or type(event['max_output_tokens']) is not int or event['max_output_tokens'] != plan['output']
                or event['effort'] not in _OBSERVED_EFFORTS):
            raise ValueError('Запрос не соответствует плану')
        if len(attempts) == 2:
            first = attempts[0]
            status = first['http']
            if status is None:
                expected = ('transport', 'connection')
            elif type(status) is int and status in _RETRY_ERRORS:
                expected = (_RETRY_ERRORS[status], f'http_{status}')
            else:
                raise ValueError('Недопустимый повтор HTTP-запроса')
            if (first.get('failure'), first.get('reason')) != expected:
                raise ValueError('Причина повтора расходится с ответом сервера')
            retries += 1
        if 'input_tokens' not in usage or 'output_tokens' not in usage:
            tokens['unknown'] += 1
        for field in ('input', 'output'):
            value = usage.get(field + '_tokens', 0 if failure else None)
            if type(value) is not int or value < 0:
                raise ValueError('Некорректный расход токенов')
            tokens[field] += value
        # Older evidence only identified completed responses by the validation stage.
        legacy = not failure or (failure == 'protocol' and event['reason'] in (
            'response_model', 'response_effort', 'invalid_usage', 'output_limit_exceeded', 'invalid_output'))
        completed = event.get('completed', legacy) is True
        if completed and event.get('effort'):
            efforts.append(event['effort'])
        if failure:
            if i != len(events) - 1 or (failure, event['reason']) != (api['failure'], api['reason']):
                raise ValueError('Противоречивый сбой API')
        elif (event.get('reason', '') != '' or not completed
              or type(attempts[-1]['http']) is not int or attempts[-1]['http'] != 200
              or attempts[-1].get('failure')
              or event['model'] != plan['model']
              or (plan['observed_effort_required'] is not None and event['effort'] != plan['observed_effort_required'])
              or usage['output_tokens'] > plan['output']):
            raise ValueError('Ответ не соответствует плану')
        elif 'total_tokens' in usage and (type(usage['total_tokens']) is not int
                                         or usage['total_tokens'] != usage['input_tokens'] + usage['output_tokens']):
            raise ValueError('Не сходится расход токенов ответа')
    if any(type(api[k]) is not int or tokens[k] != api[k] for k in ('input', 'output')):
        raise ValueError('Не сходится расход токенов')
    return dict(input=tokens['input'], output=tokens['output'], calls=len(events), retries=retries,
                effort=efforts, unknown=tokens['unknown'])


def _valid_text_tree(files):
    if not isinstance(files, dict) or len(files) > 8192:
        return False
    names = {path.casefold() for path in files}
    if len(names) != len(files):
        return False
    total = 0
    for path, text in files.items():
        if (not isinstance(text, str) or re.search(r'[\x00-\x08\x0e-\x1f]', text)
                or re.search(r'[\x00-\x1f<>:"\\|?*]|~\d', path)):
            return False
        size = len(text.encode('utf-8'))
        total += size
        if size > 1024**2 or total > 64 * 1024**2:
            return False
        parts = path.casefold().split('/')
        for i, part in enumerate(parts):
            if (not part or part.endswith((' ', '.')) or PureWindowsPath(part).is_reserved()
                    or i and '/'.join(parts[:i]) in names):
                return False
    return True


def _scored(files, reason):
    if not _valid_text_tree(files):
        return 'fail', 'invalid_submission'
    if not reason:
        return 'pass', ''
    # Workspace validation can also reject a snapshot before the test runner starts.
    if reason not in ('invalid_submission', 'timeout', 'exit'):
        name, at, line = reason.partition(' at test line ')
        kind = vars(builtins).get(name)
        if (not isinstance(kind, type) or not issubclass(kind, BaseException)
                or (at and not re.fullmatch('[1-9][0-9]{0,6}', line))):
            raise ValueError('Недопустимая причина ошибки тестов')
    return 'fail', reason


def _outcome(plan, row, reason):
    """Only the private test outcome has to come from the recorded verdict."""
    api, client = row['api'], row['client']
    failure, why, detail = api['failure'], api['reason'], client['detail']
    current = plan['schema'] == 2
    if current and why == 'max_output_tokens' and api['events']:
        last = api['events'][-1]
        if last['model'] != plan['model']:
            return 'infra', 'response_model'
        if plan['observed_effort_required'] is not None and last['effort'] != plan['observed_effort_required']:
            return 'infra', 'response_effort'
    if failure == 'budget' or why in ('deadline', 'max_output_tokens', 'output_limit_exceeded'):
        return 'budget', why
    if failure:
        if failure == 'protocol' and (why.startswith('http_4') or why in (
                'invalid_length', 'invalid_request', 'invalid_reasoning', 'request_model')):
            return 'client', why
        return 'infra', why or failure
    if detail == 'call_limit' or (current and detail == 'budget'):
        return 'budget', 'call_limit'
    if client['timeout'] or detail == 'deadline' or row['elapsed'] > plan['seconds']:
        return 'budget', 'deadline'
    if not api['calls'] and detail.startswith('native_os_error_'):
        return 'infra', detail
    if not api['calls'] or client['code'] != 0 or client['final'] is not True or detail:
        return 'client', detail or 'missing_evidence'
    if current and row.get('snapshot_error') == 'snapshot_io':
        return 'infra', 'snapshot_io'
    return _scored(row['files'], reason)


def _check_frozen(root, sources):
    # Use the sealed plan's relative paths, not the currently installed source list.
    if not sources or not _valid_text_tree(sources):
        raise ValueError('Некорректный список исходников в плане')
    for name, expected in sources.items():
        path = root
        for part in ('frozen', *name.split('/')):
            path /= part
            if path.is_symlink() or path.is_junction():
                raise ValueError(f'Ожидался локальный файл: {name}')
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Исходники не совпадают с планом: {name}')


def _records(root, plan, owners, *, cut=None, costs=None):
    attempts, scores = root / 'attempts', root / 'scores'
    if any(p.is_symlink() or p.is_junction() for p in (attempts, scores)):
        raise ValueError('Ожидались локальные каталоги')
    names = {p.name for p in attempts.iterdir()}
    if names != {p.name for p in scores.iterdir()} or any(not n.endswith('.json') for n in names):
        raise ValueError('Не все попытки и оценки опубликованы попарно')
    if cut is not None and (cut.keys() != {'id', 'plan', 'records'} or cut['plan'] != plan['id']
                            or not isinstance(cut['records'], dict) or cut['records'].keys() != names):
        raise ValueError('План или список пар не совпадает с checkpoint.json')
    counts, valid, infra = Counter(), {}, Counter()
    by_product = {p: [] for p in PRODUCTS}
    for name in sorted(names):
        row, score = _read(attempts / name), _read(scores / name)
        if cut is not None and cut['records'][name] != dict(attempt=row['id'], score=score['id']):
            raise ValueError(f'Пара не совпадает с checkpoint.json: {name}')
        key, number = row['key'], row['attempt']
        counts[key] += 1
        if (key not in owners or key in valid or type(number) is not int or number != counts[key]
                or name != f'{key}.{number:05d}.json' or row['plan'] != plan['id']
                or score['submission'] != row['id']):
            raise ValueError(f'Нарушена цепочка попыток: {name}')
        status, reason, elapsed = score['status'], score['reason'], row['elapsed']
        if (type(elapsed) not in (int, float) or not isfinite(elapsed) or elapsed < 0
                or not isinstance(reason, str) or not reason.isprintable()
                or (status, reason) != _outcome(plan, row, reason)):
            raise ValueError(f'Противоречивый результат: {name}')
        result = dict(status=status, reason=reason, elapsed=elapsed, reruns=int(number > 1),
                      **_usage(plan, row['api']))
        if costs is None:
            del result['unknown']  # Preserve the public triple fields outside the CLI report.
        by_product[owners[key]].append(result)
        if status == 'infra':
            infra[reason] += 1
            if costs is not None:
                costs['infra'].add(result)
        else:
            valid[key] = result
    return valid, infra, by_product


def _cost(rows):
    totals = {k: sum(r[k] for r in rows) for k in ('input', 'output', 'calls', 'retries', 'reruns')}
    return dict(totals, attempts=len(rows), seconds=fsum(r['elapsed'] for r in rows),
                effort=dict(Counter(e for r in rows for e in r['effort'])))


def _suite(name, group, matched):
    repeats = Counter(t for t, _ in group)
    tasks, runs = FULL[name]
    full = len(repeats) == tasks and all(n == runs for n in repeats.values())
    n, products, pairs = len(matched), {}, {}
    for product in PRODUCTS:
        rows = [triple[product] for triple in matched]
        passed = sum(r['status'] == 'pass' for r in rows)
        times = sorted(r['elapsed'] for r in rows)
        products[product] = dict(passed=passed, rate=passed / n if n else None, cost=_cost(rows),
                                 median=median(times) if n else None, p95=times[(95 * n - 1) // 100] if n else None)
    for peer in PEERS:
        outcomes = Counter((t['rivet']['status'] == 'pass', t[peer]['status'] == 'pass') for t in matched)
        wins, losses = outcomes[True, False], outcomes[False, True]
        delta = products['rivet']['passed'] - products[peer]['passed']
        p = None
        if n and name != 'workshop' and len(repeats) == len(group):
            k = wins + losses
            p = min(1.0, sum(comb(k, i) for i in range(min(wins, losses) + 1)) * 2 / 2**k)
        pairs[peer] = dict(wins=wins, losses=losses, ties=n - wins - losses, delta=delta,
                           delta_pp=100 * delta / n if n else None, p=p)
    return dict(planned=len(group), matched=n, tasks=len(repeats), full_size=full, products=products, pairs=pairs)


def verify(root, *, require_checkpoint=False):
    """Return the result and triples; when required, also return the verified cut."""
    return _verify(root, require_checkpoint=require_checkpoint)


def _verify(root, *, require_checkpoint=False, costs=None):
    root = Path(root)
    marker = root / 'checkpoint.json'
    cut = _read(marker) if require_checkpoint or os.path.lexists(marker) else None
    plan, audit = _read(root / 'plan.json'), _read(root / 'audit.json')
    saved = _read(root / 'summary.json', sealed=False)
    if audit['plan'] != plan['id'] or audit['summary'] != _digest(saved):
        raise ValueError('Аудит относится к другому плану или сводке')
    owners, groups = _slots(plan)
    valid, infra, by_product = _records(root, plan, owners, cut=cut, costs=costs)
    if cut is not None:
        _check_frozen(root, plan.get('source'))
    rows = [r for batch in by_product.values() for r in batch]
    counts = {'attempts': len(rows), 'valid': len(valid)}
    if any(type(audit[k]) is not int or audit[k] != n for k, n in counts.items()):
        raise ValueError('Число попыток расходится с аудитом')
    triples, suites = {}, {}
    for name, group in groups.items():
        matched = {}
        for (task, i), slots in group.items():
            present = {p: valid[k] for p, k in slots.items() if k in valid}
            full = len(present) == len(slots)
            if full:
                matched[task, name, i] = present
            if costs is not None:
                for product, row in present.items():
                    costs['matched' if full else 'unmatched'].add(row)
                    if full:
                        costs[product].add(row)
        triples.update(matched)
        suites[name] = _suite(name, group, matched.values())
    complete = len(valid) == len(owners)
    lead = plan['kind'] == 'full' and complete and suites.keys() == FULL.keys() and all(
        s['full_size'] and s['matched'] == s['planned'] and all(pair['delta'] > 0 for pair in s['pairs'].values())
        for s in suites.values())
    result = dict(id=plan['id'], kind=plan['kind'], planned=len(owners), valid=len(valid), complete=complete,
                  lead=lead, infra=infra.total(), infra_by_reason=dict(infra), suites=suites,
                  totals=_cost(rows), costs={p: _cost(batch) for p, batch in by_product.items()})
    if _digest(result) != audit['summary']:
        raise ValueError('Сводка не совпадает с независимым подсчётом')
    if require_checkpoint:
        return result, triples, cut
    return result, triples


class _Budget:
    """CLI-only totals; retain individual wall times for pooled medians and fsum."""

    def __init__(self):
        self.times = []
        self.calls = self.input = self.output = self.unknown = self.passed = 0

    def add(self, row):
        self.times.append(row['elapsed'])
        self.calls += row['calls']
        self.input += row['input']
        self.output += row['output']
        self.unknown += row['unknown']
        self.passed += row['status'] == 'pass'

    def columns(self):
        return f'{_seconds(fsum(self.times))} · {self.calls} · {self.input}/{self.output} · {self.unknown}'


def _seconds(value):
    return f'{value:.2f}'.replace('.', ',')


def _print_costs(costs):
    columns = 'сумма времени, с · вызовы API · известные токены (вход/выход) · вызовы без полного учёта токенов'
    print('Расходы: попытки · ' + columns)
    for key, label in (('matched', 'Полные тройки'), ('unmatched', 'Зачтено вне полных троек'),
                       ('infra', 'Сбои инфраструктуры')):
        budget = costs[key]
        print(f'{label}: {len(budget.times)} · {budget.columns()}')
    print('Агенты в полных тройках: успехи · медиана, с · ' + columns)
    for product, label in PRODUCTS.items():
        budget = costs[product]
        middle = _seconds(median(budget.times)) if budget.times else '—'
        print(f'  {label}: {budget.passed}/{len(budget.times)} · {middle} · {budget.columns()}')


def _print(result, triples):
    total = result['totals']
    print(f"Зачтено {result['valid']}/{result['planned']} · полных троек {len(triples)} · сбоев {result['infra']} · "
          f"токены всех попыток (вход/выход): {total['input']}/{total['output']}")
    print('Набор: тройки · успехи агентов [победы:поражения Rivet, разница]')
    for name, suite in result['suites'].items():
        parts = [f"{name}: {suite['matched']}/{suite['planned']}", f"Rivet {suite['products']['rivet']['passed']}"]
        for peer, pair in suite['pairs'].items():
            parts.append(f"{PRODUCTS[peer]} {suite['products'][peer]['passed']} "
                         f"[{pair['wins']}:{pair['losses']}, {pair['delta']:+}]")
        print(' · '.join(parts))
    if result['kind'] == 'calibration':
        print('По калибровке лидерство не оценивается.')
    elif result['kind'] == 'pilot':
        print('По пилоту лидерство не оценивается.')
    elif not result['complete']:
        print('План не завершён. Лидерство не оценивается.')
    else:
        print('Лидерство Rivet по полному плану:', 'да' if result['lead'] else 'нет')
    losses = []
    for (task, _, repeat), triple in triples.items():
        rivet = triple['rivet']
        winners = [PRODUCTS[p] for p in PEERS if triple[p]['status'] == 'pass']
        if winners and rivet['status'] != 'pass':
            losses.append(f"  {task} · повтор {repeat} · {rivet['status']}: {rivet['reason']} · {', '.join(winners)}")
    print(f'Поражения Rivet в полных тройках: {len(losses)}', *losses, sep='\n')


def _write_csv(stream, triples):
    columns = [(p, k) for p in PRODUCTS for k in ('status', 'elapsed', 'input', 'output')]
    writer = csv.writer(stream, lineterminator='\r\n')
    writer.writerow(['task', 'suite', 'repeat', *(f'{p}_{k}' for p, k in columns)])
    for key, triple in triples.items():
        writer.writerow([*key, *(triple[p][k] for p, k in columns)])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='каталог запуска с audit.json')
    parser.add_argument('--costs', action='store_true', help='показать расходы по попыткам и агентам в полных тройках')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--csv', type=Path, help='новый файл вне каталога запуска')
    group.add_argument('--verify-csv', type=Path, metavar='PATH', help='побайтово сверить существующий CSV с тройками')
    args = parser.parse_args(argv)
    try:
        costs = {k: _Budget() for k in ('matched', 'unmatched', 'infra', *PRODUCTS)} if args.costs else None
        result, triples = _verify(args.root, costs=costs)
        if args.csv:
            if args.csv.resolve().is_relative_to(args.root.resolve()):
                raise ValueError('CSV должен находиться вне каталога запуска')
            with args.csv.open('x', encoding='utf-8', newline='') as f:
                _write_csv(f, triples)
        elif args.verify_csv:
            if not args.verify_csv.is_file():
                raise ValueError(f'Ожидался файл CSV: {args.verify_csv}')
            stream = StringIO(newline='')
            _write_csv(stream, triples)
            expected = stream.getvalue().encode('utf-8')
            with args.verify_csv.open('rb') as f:
                if f.read(len(expected) + 1) != expected:
                    raise ValueError('CSV не совпадает с проверенными тройками')
        _print(result, triples)
        if costs is not None:
            _print_costs(costs)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, OverflowError, RecursionError) as exc:
        print(f'Ошибка сверки: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
