"""Сравнить два завершённых аудита Rivet на одинаковых задачах и при одинаковых условиях."""

import argparse
from pathlib import Path
import sys

from tools import paired


def _load(root):
    result, triples = paired.verify(root)
    plan = paired._read(root / 'plan.json')
    if plan['id'] != result['id']:
        raise ValueError('План изменился за время сверки')
    paired._check_frozen(root, plan['source'])
    if plan['kind'] not in ('calibration', 'full'):
        raise ValueError('Нужны две калибровки или два полных плана')
    if not result['complete'] or len(triples) * len(paired.PRODUCTS) != result['planned']:
        raise ValueError(f"План не завершён: {result['valid']}/{result['planned']}")
    suites = result['suites']
    if plan['kind'] == 'full' and (suites.keys() != paired.FULL.keys()
                                   or not all(s['full_size'] for s in suites.values())):
        raise ValueError('Неполный состав задач или повторов полного плана')
    return plan, result, triples


def _inputs(plan):
    # Retain file names and future fields. Compare canonical JSON since False == 0 in Python.
    inputs = {k: v for k, v in plan.items() if k not in ('id', 'created', 'rivet')}
    inputs['source'] = {path: None if path.startswith('rivet/') else sha for path, sha in plan['source'].items()}
    return {key: paired._digest(value) for key, value in inputs.items()}


def _seconds(a, b):
    return f'{a:.2f} → {b:.2f}'.replace('.', ',')


def _cases(keys, left, right):
    return ', '.join(f"`{k[0]}#{k[2]}` ({left[k]['rivet']['status']} → {right[k]['rivet']['status']})"
                     for k in sorted(keys)) or 'нет'


def compare(before, after):
    first, old, left = _load(Path(before))
    last, new, right = _load(Path(after))
    if first['id'] == last['id']:
        raise ValueError('Нужны разные идентификаторы планов')
    a, b = _inputs(first), _inputs(last)
    changed = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
    if changed:
        raise ValueError('Различаются условия: ' + ', '.join(changed))
    if left.keys() != right.keys():
        raise ValueError('Не совпадают задачи, наборы или повторы')

    kind = 'Калибровка' if first['kind'] == 'calibration' else 'Полный план'
    peers = ', '.join(f"{paired.PRODUCTS[p]} `{first['peers'][p]['version']}`" for p in paired.PEERS)
    lines = [f'# {kind} · до → после', '',
             f"- До: Rivet `{first['rivet']}` · план `{first['id']}`",
             f"- После: Rivet `{last['rivet']}` · план `{last['id']}`",
             f'- Соперники: {peers}', '',
             'Для каждой задачи и повтора успех — только `pass`. Медиана учитывает все зачтённые попытки. '
             'Различия не доказывают причинную связь или лидерство.', '',
             '| Набор | Агент | Успехи | Новые успехи | Потери | Без смены зачёта | Медиана, с |',
             '|---|---|---:|---:|---:|---:|---:|']
    gains, losses = [], []
    for name, suite in old['suites'].items():
        keys = [k for k in left if k[1] == name]
        n = len(keys)
        for product, label in paired.PRODUCTS.items():
            passed = {k for k in keys if left[k][product]['status'] == 'pass'}
            now = {k for k in keys if right[k][product]['status'] == 'pass'}
            gained, lost = now - passed, passed - now
            if product == 'rivet':
                gains.extend(gained)
                losses.extend(lost)
            times = _seconds(suite['products'][product]['median'], new['suites'][name]['products'][product]['median'])
            lines.append(f'| {name} | {label} | {len(passed)}/{n} → {len(now)}/{n} | {len(gained)} | '
                         f'{len(lost)} | {n - len(gained) - len(lost)} | {times} |')

    lines += ['', '## Затраты всех попыток, включая сбои', '',
              '| Агент | Попытки | Вызовы API | Вход, токены | Выход, токены | Всего, с |',
              '|---|---:|---:|---:|---:|---:|']
    for product, label in paired.PRODUCTS.items():
        prev, curr = old['costs'][product], new['costs'][product]
        counts = ' | '.join(f'{prev[k]} → {curr[k]}' for k in ('attempts', 'calls', 'input', 'output'))
        lines.append(f"| {label} | {counts} | {_seconds(prev['seconds'], curr['seconds'])} |")
    lines += ['', '## Rivet · задача#повтор', '', f'- Новые успехи: {_cases(gains, left, right)}',
              f'- Потери: {_cases(losses, left, right)}']
    return '\n'.join(lines) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('before', type=Path, metavar='BEFORE', help='первый каталог с audit.json')
    parser.add_argument('after', type=Path, metavar='AFTER', help='второй каталог с audit.json')
    parser.add_argument('--out', type=Path, metavar='NEW.md', help='новый файл вне обоих каталогов')
    args = parser.parse_args(argv)
    try:
        report = compare(args.before, args.after)
        if args.out:
            # Resolve parents, not the leaf: even a dangling link must fail exclusive creation.
            target = args.out.parent.resolve(strict=True) / args.out.name
            if (':' in target.name or target.is_reserved() or
                    any(p.samefile(root) for p in target.parents for root in (args.before, args.after))):
                raise ValueError('Файл должен находиться вне обоих каталогов запуска')
            with target.open('x', encoding='utf-8', newline='\n') as f:
                f.write(report)
        print(report, end='')
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, OverflowError, RecursionError) as exc:
        print(f'Ошибка сравнения: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
