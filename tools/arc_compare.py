"""Сравнение на восьми публичных задачах ARC-AGI-2. Сеть нужна только для run."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from getpass import getpass, GetPassWarning
import json
from math import ceil, fsum
import os
from pathlib import Path
import platform
from statistics import median
import sys
import tempfile
import warnings

from bench import arc, metrics, native, study
from rivet import provider
from tools import freeze_like, holdout, paired


_PRODUCTS = ('rivet', 'freehand', 'opencode')
_FILES = (*[p for p in study._SOURCES if p.endswith('.py')], *holdout._TOOLS, 'tools/arc_compare.py',
          'bench/arc.py', 'bench/data/arc/manifest.json', 'bench/data/arc/LICENSE', 'bench/data/arc/PROVENANCE.txt')


def _cases():
    # bench.arc supplies the public files and the authoritative all-or-nothing
    # judge. Read the pinned targets separately for the per-input diagnostic.
    tasks = {t['id']: t for t in arc.tasks()}
    manifest = json.loads(arc._verified(arc._DATA / 'manifest.json', arc._MANIFEST_SHA256))
    targets = {}
    for entry in manifest['puzzles']:
        name = entry['id']
        source = json.loads(arc._verified(arc._DATA / 'evaluation' / f'{name}.json', entry['sha256']))
        task = tasks['arc-' + name]
        public = {'train': source['train'], 'test': [{'input': pair['input']} for pair in source['test']]}
        if (task['prompt'] != arc._PROMPT or set(task['files']) != {'puzzle.json'}
                or json.loads(task['files']['puzzle.json']) != public):
            raise ValueError('Не совпадает публичная часть задачи ARC')
        targets[task['id']] = [pair['output'] for pair in source['test']]
    if list(tasks) != list(targets) or len(tasks) != 8 or sum(map(len, targets.values())) != 11:
        raise ValueError('Ожидались восемь задач ARC с одиннадцатью входами')
    return tasks, targets


def _schedule(tasks, products):
    slots = []
    for i, name in enumerate(tasks):
        # On adjacent tasks invert the order. Every participant precedes each
        # of the others on exactly four tasks in a three-client run.
        offset = (i // 2) % len(products)
        order = products[offset:] + products[:offset]
        for p in order[::-1] if i % 2 else order:
            slots.append(dict(key=f'{name}-1-{p}', task=name, suite='arc', repeat=1, product=p))
    return slots


def _inventory(tasks):
    for name in _FILES:
        yield name, study._ROOT / name
    for task in tasks:
        name = 'bench/data/arc/evaluation/' + task.removeprefix('arc-') + '.json'
        yield name, study._ROOT / name
    for name in holdout._CLIENT:
        yield 'clients/rivet/' + name, study._ROOT / name


def _conditions(root, tasks, targets, solo):
    if (type(solo) is not bool or provider.MODEL != 'gpt-6.2-sol' or provider.EFFORT is not None
            or provider.DEFAULT_BASE_URL != 'https://hollowapi.cv/v1'):
        raise ValueError('Нужны стандартный адрес Hollow, gpt-6.2-sol и выбор effort провайдером')
    products = _PRODUCTS[:1] if solo else _PRODUCTS
    frozen = root / 'frozen'
    sources = {name: holdout._hash(frozen / name) for name, _ in _inventory(tasks)}
    freeze_like._check_tree(root, sources)
    for name, src in _inventory(tasks):
        if name.startswith('clients/rivet/'):
            if sources[name] != sources[name.removeprefix('clients/rivet/')]:
                raise ValueError(f'Расхождение исходников клиента — {name}')
        elif name not in holdout._VARIABLE and sources[name] != holdout._hash(src):
            raise ValueError(f'Изменились данные или код проверки — {name}')
    return dict(schema=2, kind='arc-agi-2-public-8', rivet_only=solo, products=list(products),
                rivet=holdout._version(frozen / 'rivet/__init__.py'), jobs=1, slots=_schedule(tasks, products),
                source=sources, manifest=arc._MANIFEST_SHA256, tasks={k: study._digest(t) for k, t in tasks.items()},
                inputs={k: len(v) for k, v in targets.items()}, predictions_per_input=1,
                provider=provider.DEFAULT_BASE_URL + '/responses', model=provider.MODEL, sent_effort=None,
                observed_effort_required=None, store=False, stream=True, calls=study._CALLS, seconds=study._SECONDS,
                output=study.OUTPUT_TOKENS, score_seconds=study._SCORE_SECONDS, score_hash_seed=study._SCORE_HASH_SEED,
                python=platform.python_version(), python_sha256=holdout._hash(Path(sys.executable)), platform=sys.platform,
                timing='process: configuration to exit, perf_counter', retry_order='attempt-then-slot',
                max_consecutive_infra=study._MAX_FAILURES)


def freeze(out, *, rivet_only=False):
    """Create a fresh immutable schedule without starting a provider request."""
    out = Path(out).absolute()
    if os.path.lexists(out):
        raise FileExistsError(out)
    tasks, targets = _cases()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix='.arc-') as tmp:
        root = Path(tmp) / 'plan'
        for name, src in _inventory(tasks):
            if not src.is_file() or src.resolve(strict=True) != src:
                raise ValueError(f'Ожидался локальный файл — {name}')
            dest = root / 'frozen' / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(src.read_bytes())
        fields = _conditions(root, tasks, targets, rivet_only)
        fields.update(peers={} if rivet_only else native.identity(), created=datetime.now(timezone.utc).isoformat())
        if any(holdout._hash(p) != fields['source'][k] for k, p in _inventory(tasks)):
            raise ValueError('Исходники изменились при копировании')
        plan = study._seal(fields)
        for folder in ('attempts', 'scores'):
            (root / folder).mkdir()
        study._write(root / 'plan.json', plan)
        _publish(root, plan, [])
        if os.path.lexists(out):
            raise FileExistsError(out)
        root.rename(out)
    return plan


def _load(root, *, live):
    plan = paired._read(root / 'plan.json')
    tasks, targets = _cases()
    fields = _conditions(root, tasks, targets, plan['rivet_only'])
    fields.update(created=plan['created'], peers=plan['peers'])
    if study._digest(fields) != plan['id'] or set(fields['peers']) != set(fields['products'][1:]):
        raise ValueError('Изменился план, код, среда или набор задач')
    if live and not plan['rivet_only'] and native.identity() != plan['peers']:
        raise ValueError('Установленные соперники отличаются от плана')
    for name in ('attempts', 'scores'):
        directory = root / name
        if (not directory.is_dir() or directory.resolve() != directory or any(
                p.is_symlink() or not p.is_file() or p.suffix not in ('.json', '.pending')
                for p in directory.iterdir())):
            raise ValueError(f'Неверный каталог результатов — {name}')
    return plan, tasks, targets


def _predictions(files, expected):
    """One grid per input in order. An ambiguous number of guesses earns zero."""
    misses = [False] * len(expected)
    # The main judge opens answer.json on Windows, with case-insensitive filenames.
    answers = [value for name, value in files.items() if os.path.normcase(name) == 'answer.json']
    if len(answers) != 1 or not isinstance(answers[0], str):
        return misses
    try:
        grids = json.loads(answers[0])
    except (ValueError, RecursionError):
        return misses
    if not isinstance(grids, list) or len(grids) != len(expected):
        return misses
    return [arc._valid_grid(grid) and grid == target for grid, target in zip(grids, expected)]


def _annotate(result, submission, expected):
    status = result['status']
    if status == 'infra':
        return
    hits = [False] * len(expected)
    if status in ('pass', 'fail') and result['reason'] not in ('invalid_submission', 'timeout', 'exit'):
        hits = _predictions(submission['files'], expected)
    if all(hits) != (status == 'pass'):
        raise ValueError('Оценка по входам расходится с общим судьёй ARC')
    result['hits'] = hits


def _restore(root, plan, tasks, targets, *, replay):
    rows, done, counts = study._restore(root, plan, tasks, replay=replay)
    owner = {s['key']: s['task'] for s in plan['slots']}
    for row in rows:
        name = study._filename(row['key'], row['attempt'])
        submission = paired._read(root / 'attempts' / name)
        score = paired._read(root / 'scores' / name)
        if score['submission'] != submission['id']:
            raise ValueError('Изменилась привязка оценки к ответу')
        _annotate(row, submission, targets[owner[row['key']]])
    todo = holdout._queue(plan, rows, done, counts)
    return rows, done, counts, todo


def _cost(plan, rows):
    unknown = sum(paired._usage(plan, row['api'])['unknown'] for row in rows)
    return dict(metrics._cost(rows), unknown_usage=unknown)


def _quality(plan, rows):
    times = sorted(r['elapsed'] for r in rows)
    hits = [sum(r['hits']) for r in rows]
    sizes = [len(r['hits']) for r in rows]
    passed = sum(r['status'] == 'pass' for r in rows)
    n, inputs = len(rows), sum(sizes)
    return dict(tasks=n, passed=passed, rate=passed / n if n else None, inputs=inputs,
                correct_inputs=sum(hits), input_rate=sum(hits) / inputs if inputs else None,
                mean_input_rate=fsum(h / size for h, size in zip(hits, sizes)) / n if n else None,
                median=median(times) if n else None, p95=times[ceil(.95 * n) - 1] if n else None,
                cost=_cost(plan, rows))


def summarize(plan, rows):
    products = plan['products']
    slots = {s['key']: s for s in plan['slots']}
    groups = {s['task']: {} for s in plan['slots']}
    infra = Counter()
    attempts = {p: [] for p in products}
    for row in rows:
        slot = slots[row['key']]
        p, name = slot['product'], slot['task']
        attempts[p].append(row)
        if row['status'] == 'infra':
            infra[row['reason']] += 1
        elif p in groups[name] or len(row['hits']) != plan['inputs'][name]:
            raise ValueError('Повтор результата или неверное число входов')
        else:
            groups[name][p] = row
    matched = {name: g for name, g in groups.items() if len(g) == len(products)}
    quality = {p: _quality(plan, [g[p] for g in matched.values()]) for p in products}
    pairs = {}
    for peer in products[1:]:
        delta = Counter(int(g['rivet']['status'] == 'pass') - int(g[peer]['status'] == 'pass')
                        for g in matched.values())
        pairs[peer] = dict(wins=delta[1], losses=delta[-1], ties=delta[0],
                           delta_pp=100 * (delta[1] - delta[-1]) / len(matched) if matched else None,
                           p=metrics._mcnemar(delta[1], delta[-1]) if matched else None)
    outcomes = {name: {p: dict(status=g[p]['status'], hits=g[p]['hits']) if p in g else None
                       for p in products} for name, g in groups.items()}
    return dict(id=plan['id'], kind=plan['kind'], rivet_only=plan['rivet_only'], planned=len(slots),
                valid=len(rows) - infra.total(), infra=infra.total(), infra_by_reason=dict(infra),
                planned_tasks=len(groups), planned_inputs=sum(plan['inputs'].values()),
                matched=len(matched), matched_inputs=sum(plan['inputs'][t] for t in matched),
                complete=len(matched) == len(groups), outcomes=outcomes, products=quality, pairs=pairs,
                costs={p: _cost(plan, records) for p, records in attempts.items()}, totals=_cost(plan, rows))


def markdown(plan, result):
    def number(x):
        return '—' if x is None else f'{x:.2f}'.replace('.', ',')

    def ratio(n, d):
        return f'{n}/{d} ({number(100 * n / d)} %)' if d else '—'

    labels = {'rivet': 'Rivet', 'freehand': 'FreeHand', 'opencode': 'OpenCode'}
    products = plan['products']
    versions = {'rivet': plan['rivet'], **{p: peer['version'] for p, peer in plan['peers'].items()}}
    mode = 'диагностика Rivet' if plan['rivet_only'] else 'сравнение трёх агентов'
    lines = [f'# ARC-AGI-2 · {mode}', '', f"План {plan['id']}", '',
             ', '.join(f'{labels[p]} {versions[p]}' for p in products) + '.',
             f"Hollow {plan['model']}, effort выбирает провайдер. На запуск отведено {plan['seconds']} с, "
             f"до {plan['calls']} вызовов и до {plan['output']} выходных токенов на вызов.", '',
             f"Зачтено {result['valid']} из {result['planned']} запусков. Полный состав участников есть "
             f"на {result['matched']} из {result['planned_tasks']} задач "
             f"({result['matched_inputs']} из {result['planned_inputs']} входов). "
             f"Сбоев инфраструктуры {result['infra']}.", '',
             'Это первые восемь публичных задач по идентификатору. Результаты относятся только к этой выборке. '
             'На каждый вход отведена одна попытка предсказания.', '',
             '## Результаты на задачах с полным составом участников', '',
             '| Агент | Решено целиком | Верные входы | Среднее по задачам, % | Медиана, с | p95, с |',
             '|---|---:|---:|---:|---:|---:|']
    for p in products:
        q = result['products'][p]
        average = number(100 * q['mean_input_rate']) if q['tasks'] else '—'
        lines.append(f"| {labels[p]} | {ratio(q['passed'], q['tasks'])} | {ratio(q['correct_inputs'], q['inputs'])} "
                     f"| {average} | {number(q['median'])} | {number(q['p95'])} |")
    lines += ['', 'Задача решена, если совпали все клетки всех выходных сеток в заданном порядке. '
              'В столбце «Верные входы» у каждого входа одинаковый вес. В среднем по задачам одинаковый вес '
              'имеет каждая задача независимо от числа входов.', '']
    if result['pairs']:
        lines += ['| Rivet против | Победы | Поражения | Ничьи | Разница, п. п. | Точный p |',
                  '|---|---:|---:|---:|---:|---:|']
        for peer, d in result['pairs'].items():
            lines.append(f"| {labels[peer]} | {d['wins']} | {d['losses']} | {d['ties']} | "
                         f"{number(d['delta_pp'])} | {metrics._number(d['p'], '.4g')} |")
        lines += ['', 'Точный двусторонний тест Мак-Немара рассчитан по полным решениям без поправки на два сравнения.', '']
    lines += ['## Результаты по задачам', '', '| Задача | ' + ' | '.join(labels[p] for p in products) + ' |',
              '|---|' + '---|' * len(products)]
    for name, group in result['outcomes'].items():
        cells = [f"{r['status']} {sum(r['hits'])}/{len(r['hits'])}" if r else '—' for r in (group[p] for p in products)]
        lines.append('| ' + ' | '.join([name, *cells]) + ' |')
    lines += ['', 'Показаны статус и число верных входов. Прочерк означает отсутствие зачтённой попытки. '
              'Ошибки клиента и исчерпание бюджета дают ноль. Повтор возможен лишь после инфраструктурного сбоя.', '',
              '## Расход всех попыток, включая сбои', '',
              '| Агент | Попытки | Повторы задач | Вызовы | Повторы HTTP | Вход | Выход | Неполный usage | Время, с |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for label, c in [(labels[p], result['costs'][p]) for p in products] + [('Итого', result['totals'])]:
        lines.append(f"| {label} | {c['attempts']} | {c['reruns']} | {c['calls']} | {c['retries']} | "
                     f"{c['input']} | {c['output']} | {c['unknown_usage']} | {number(c['seconds'])} |")
    lines += ['', 'Указаны только известные токены. Сведения об effort в завершённых ответах и причинах сбоев приведены ниже.',
              '', '| Показатель | Число |', '|---|---:|']
    for label, values in [('effort', result['totals']['effort']), ('Сбой', result['infra_by_reason'])]:
        lines.extend(f'| {label} {name} | {count} |' for name, count in sorted(values.items()))
    return '\n'.join(lines) + '\n'


def _publish(root, plan, rows):
    result = summarize(plan, rows)
    study._write(root / 'summary.json', result, replace=True)
    study._write(root / 'report.md', markdown(plan, result), replace=True)
    return result


def prompt_key():
    """Never accept the echoing fallback when no interactive terminal is attached."""
    with warnings.catch_warnings():
        warnings.simplefilter('error', GetPassWarning)
        return getpass('Ключ Hollow (ввод скрыт) > ')


def run(out, limit=None, *, key_loader=None, progress=None):
    """Resume a plan. The optional zero-argument callback is evaluated only if work remains."""
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError('Нужен положительный лимит новых попыток')
    root = Path(out).resolve(strict=True)
    with study._writer(root):
        plan, tasks, targets = _load(root, live=True)
        study._recover(root)
        rows, done, counts, todo = _restore(root, plan, tasks, targets, replay=False)
        if not todo:
            return _publish(root, plan, rows)
        token = holdout._token(key_loader)
        (root / 'audit.json').unlink(missing_ok=True)
        failures = 0
        for _ in range(limit if limit is not None else len(plan['slots'])):
            if not todo:
                break
            slot = todo.pop(0)
            name, key = slot['task'], slot['key']
            task = tasks[name]
            public = {'prompt': task['prompt'], 'files': task['files']}
            counts[key] += 1
            submission = holdout._capture(root, plan, slot, counts[key], public, token)
            row = study._evaluate(root, submission, task['tests'])
            _annotate(row, submission, targets[name])
            rows.append(row)
            if row['status'] == 'infra':
                failures += 1
                todo.append(slot)
            else:
                failures = 0
                done.add(key)
            result = _publish(root, plan, rows)
            if progress:
                progress(row, len(done), len(plan['slots']))
            if failures and (failures >= study._MAX_FAILURES or row['api']['failure'] in ('auth', 'config', 'quota')
                             or row['reason'] in ('response_effort', 'response_model', 'certificate')
                             or row['reason'].startswith('native_os_error_')):
                break
        return result


def audit(out):
    """Re-execute the common ARC judge and recompute every per-input score offline."""
    root = Path(out).resolve(strict=True)
    with study._writer(root):
        plan, tasks, targets = _load(root, live=False)
        (root / 'audit.json').unlink(missing_ok=True)
        if any(any((root / d).glob('*.pending')) for d in ('attempts', 'scores')):
            raise ValueError('Публикация прервана. Сначала выполните run')
        rows, done, _, _ = _restore(root, plan, tasks, targets, replay=True)
        result = summarize(plan, rows)
        if study._digest(result) != study._digest(paired._read(root / 'summary.json', sealed=False)):
            raise ValueError('Сводка расходится с повторной оценкой')
        if markdown(plan, result) != (root / 'report.md').read_text(encoding='utf-8'):
            raise ValueError('Отчёт расходится с повторной оценкой')
        study._write(root / 'audit.json', study._seal(dict(plan=plan['id'], summary=study._digest(result),
                     valid=len(done), attempts=len(rows), matched=result['matched'], matched_inputs=result['matched_inputs'],
                     at=datetime.now(timezone.utc).isoformat())), replace=True)
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('freeze', 'run', 'audit'):
        cmd = commands.add_parser(name)
        cmd.add_argument('--out', type=Path, required=True, help='каталог плана')
        if name == 'freeze':
            cmd.add_argument('--rivet-only', action='store_true', help='только Rivet, без проверки установки соперников')
        elif name == 'run':
            cmd.add_argument('--limit', '--attempts', type=int, help='максимум новых попыток, включая сбои')
            cmd.add_argument('--ask-key', action='store_true', help='ввести ключ скрыто в интерактивном терминале')
    args = parser.parse_args(argv)
    try:
        if args.command == 'freeze':
            plan = freeze(args.out, rivet_only=args.rivet_only)
            print(f"План {plan['id']} · {len(plan['slots'])} запусков · {args.out / 'plan.json'}")
            return 0
        if args.command == 'run':
            result = run(args.out, args.limit, key_loader=prompt_key if args.ask_key else None, progress=study._progress)
        else:
            result = audit(args.out)
        print(f"Зачтено {result['valid']}/{result['planned']} · задач {result['matched']}/{result['planned_tasks']} "
              f"· входов {result['matched_inputs']}/{result['planned_inputs']} · сбоев {result['infra']} "
              f"· {args.out / 'report.md'}")
        return 3 if args.command == 'run' and not result['complete'] else 0
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError, SyntaxError, provider.Failure) as exc:
        print(f'Ошибка ARC — {exc}', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == '__main__':
    sys.exit(main())
