"""Четыре клиента на 6 или 16 заранее выбранных задачах. Только run обращается к Hollow."""

import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
from getpass import getpass, GetPassWarning
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
from math import ceil
import os
from pathlib import Path
from statistics import median
import sys
import tempfile
import warnings

from bench import metrics, native, study
from rivet import provider
from tools import freeze_like, paired


# First three per suite by SHA256(UTF8(prefix + id)), omitting every task with
# any attempt (including infra) in the original plans listed below. The IDs are
# fixed, so later trials cannot silently change the sample on another machine.
_TASKS = ('humaneval-23', 'mbpp-754', 'humaneval-58', 'mbpp-559', 'humaneval-31', 'mbpp-272')
_REPLICATION = ('humaneval-82', 'mbpp-391', 'humaneval-154', 'mbpp-797',
                'humaneval-52', 'mbpp-306', 'humaneval-44', 'mbpp-784',
                'humaneval-33', 'mbpp-802', 'humaneval-135', 'mbpp-573',
                'humaneval-107', 'mbpp-164', 'humaneval-143', 'mbpp-266')
_PRODUCTS = ('baseline', 'rivet', 'freehand', 'opencode')
_CONFIRMATION = ('humaneval-114', 'mbpp-794', 'humaneval-113', 'mbpp-450',
                 'humaneval-112', 'mbpp-101', 'humaneval-3', 'mbpp-250',
                 'humaneval-145', 'mbpp-420', 'humaneval-151', 'mbpp-59',
                 'humaneval-73', 'mbpp-753', 'humaneval-87', 'mbpp-749')
# The complete original 0.11 client in the previous sealed study. No helper
# from the candidate release is injected into the baseline process.
_BASELINE_011 = '59edd3d6727b00f644c4baa6a3d60ac686c3d1b8a2cc48d2790d9f7694c0f776'
_CLIENT_011 = ('bench/__init__.py', 'bench/driver.py', 'bench/native.py', 'rivet/__init__.py',
               'rivet/agent.py', 'rivet/evidence.py', 'rivet/grid_rules.py', 'rivet/grid_search.py',
               'rivet/grids.py', 'rivet/provider.py', 'rivet/workspace.py')
_ENGINES = _PRODUCTS[:2]
_VARIABLE = ('rivet/agent.py', 'rivet/__init__.py')
_SUPPORT = ('rivet/drafts.py', 'rivet/preview.py', 'rivet/evidence.py', 'rivet/streams.py',
            'rivet/navigation.py',
            'rivet/table_preview.py', 'rivet/record_linkage.py',
            'rivet/history.py', 'rivet/reference.py', 'rivet/scaling.py', 'rivet/constraints.py', 'rivet/recall.py',
            'rivet/rewrites.py', 'rivet/rewrite_task.py', 'rivet/answer_groups.py',
            'rivet/grids.py', 'rivet/grid_search.py', 'rivet/grid_rules.py',
            'rivet/grid_relations.py', 'rivet/grid_layouts.py', 'rivet/grid_patterns.py', 'rivet/grid_paint.py',
            'rivet/grid_panels.py', 'rivet/grid_counts.py', 'rivet/grid_motion.py', 'rivet/grid_routes.py',
            'rivet/grid_extract.py', 'rivet/grid_motifs.py', 'rivet/grid_tallies.py', 'rivet/grid_objects.py',
            'rivet/grid_regions.py',
            'rivet/grid_dynamics.py', 'rivet/grid_assembly.py', 'rivet/grid_completion.py', 'rivet/grid_stamps.py',
            'rivet/grid_composition.py', 'rivet/grid_sampling.py',
            'rivet/grid_spatial.py',
            'rivet/grid_rearrange.py', 'rivet/grid_extensions.py', 'rivet/grid_clues.py',
            'rivet/grid_extension_lines.py', 'rivet/grid_extension_paths.py',
            'rivet/grid_extension_tiles.py', 'rivet/grid_legends.py',
            'rivet/grid_extension_copies.py', 'rivet/grid_extension_routes.py',
            'rivet/grid_extension_masks.py', 'rivet/grid_ranking.py',
            'rivet/grid_mixed.py', 'rivet/grid_mixed_frames.py',
            'rivet/grid_mixed_motion.py', 'rivet/grid_mixed_patterns.py',
            'rivet/grid_mixed_dynamics.py',
            'rivet/grid_rearrange_frames.py', 'rivet/grid_rearrange_motion.py')
_STOCK_PROVIDER = '440916363c5bb84c4f92ca3d49221e50e20506bc3031acfbe10bb813aa765f70'
_CLIENT = tuple(p for p in study._SOURCES if p.startswith('rivet/')) + (
    'bench/__init__.py', 'bench/native.py', 'bench/driver.py')
_TOOLS = ('tools/holdout.py', 'tools/paired.py', 'tools/freeze_like.py', 'tools/compare.py')
_SOURCES = (*study._SOURCES, *_TOOLS)


def _selection(replication, *, confirmation=False):
    # IDs are LF-separated UTF-8, no trailing LF. Exclusions are sorted. The
    # selected IDs are hashed in task order, independently of the product order.
    previous = '639ac598cbd66182cce5a2f4dd16c7447a4de6d0a39b0e6996636f8aabc10c76'
    runs = {'pilot': [1, 5], 'calibration': [1, 11], 'full': [1, 4]}
    if confirmation:
        if replication:
            raise ValueError('Выберите только один протокол')
        return dict(prefix='rivet-independent-16-v1/', order='sha256-utf8-ascending',
                    exclude_any_attempt={**runs, 'holdout': [1, 1]}, exclude_planned=list(_REPLICATION),
                    previous_excluded_ids_sha256=_selection(True)['excluded_ids_sha256'],
                    excluded_ids_sha256='1ae7d609b882f1957e959b55fba50b7db07f99551b8d7e0fec10e288548e7136',
                    remaining_ids_sha256='948c8b5ed2aba739f95882ffb235226de882125282a2b6aa7b080d8b9b39c1a5',
                    selected_ids_sha256='9725fb5c2a3eb801303b547b5faa7d95c109821b2d9ff55febd2fa7c642a1c59',
                    excluded={'humaneval': 79, 'mbpp': 185}, per_suite=8)
    if not replication:
        return dict(prefix='rivet-0.8-holdout-v1/', order='sha256-utf8-ascending',
                    exclude_any_attempt=runs, excluded_ids_sha256=previous,
                    excluded={'humaneval': 68, 'mbpp': 174}, per_suite=3)
    return dict(prefix='rivet-independent-16-v1/', order='sha256-utf8-ascending',
                exclude_any_attempt={**runs, 'holdout': [1, 1]}, previous_excluded_ids_sha256=previous,
                excluded_ids_sha256='228334fa2551bc0817230e94f37b157af8267960b56091a3edb3222c52865cab',
                remaining_ids_sha256='18c916ef780ce39f87a8dfd4fb944545e627956cd8f749d36303e793bf6cbcbd',
                selected_ids_sha256='f9ea1796b14d8d643d39f9d3d431ec823bf2f09659b18e083eb926e487f9a6ea',
                excluded={'humaneval': 71, 'mbpp': 177}, per_suite=8)


def _schedule(names=_TASKS):
    # Adjacent tasks reverse the order. In the second cycle of four pairs
    # reverse the first cycle within each suite, including every pairwise order.
    slots = []
    for i, task in enumerate(names):
        cycle, offset = divmod(i // 2, len(_PRODUCTS))
        order = _PRODUCTS[offset:] + _PRODUCTS[:offset]
        for product in order[::-1] if (i + cycle) % 2 else order:
            slots.append(dict(task=task, suite=task.split('-')[0], repeat=1, product=product,
                              key=f'{task}-1-{product}'))
    return slots


def _version(path):
    # Baseline code is never imported into the controller.
    tree = ast.parse(path.read_bytes())
    versions = [ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == '__version__' for t in node.targets)]
    if len(versions) != 1 or not isinstance(versions[0], str) or not versions[0].strip():
        raise ValueError('Не удалось прочесть версию движка')
    return versions[0]


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _inventory(baseline, *, replication=False, confirmation=False):
    for name in _SOURCES:
        yield name, study._ROOT / name
    for engine, folder in zip(_ENGINES, (baseline, study._ROOT)):
        for name in (_CLIENT_011 if confirmation and engine == 'baseline' else _CLIENT):
            source = folder / name
            if replication and engine == 'baseline':
                # The 0.9.0 agent never imports the new helpers. Install exactly the
                # same helpers and measured HTTP transport in both isolated clients.
                # Only the known stock transport may be replaced, never arbitrary code.
                if name in _SUPPORT:
                    source = study._ROOT / name
                elif name == 'rivet/provider.py':
                    if source.resolve(strict=True) != source or not source.is_file():
                        raise ValueError('Ожидался обычный файл транспорта')
                    if _hash(source) == _STOCK_PROVIDER:
                        source = study._ROOT / name
            yield f'clients/{engine}/{name}', source


def _conditions(root, tasks, *, replication=False, confirmation=False):
    # Start from exactly the common study protocol, including Python identity,
    # gateway caps and fixed scoring seed. The pilot's own slots are discarded.
    fields = study._plan('pilot', 1, tasks)
    fields.pop('rivet')
    current = fields.pop('source')
    current.update({name: _hash(study._ROOT / name) for name in _TOOLS})
    frozen = root / 'frozen'
    source = {name: _hash(frozen / name) for name, _ in _inventory(frozen, confirmation=confirmation)}
    freeze_like._check_tree(root, source)
    for name, digest in current.items():
        if name not in _VARIABLE and source[name] != digest:
            raise ValueError(f'Изменился код проверки или среды: {name}')
    versions = {}
    # The 0.9.0 client predates changes to Workspace. Keep each client's own
    # implementation. The controller, gateway and judge are shared as before.
    client_files = (*_VARIABLE, 'rivet/workspace.py') if replication else _VARIABLE
    for engine in _ENGINES:
        prefix = f'clients/{engine}/'
        versions[engine] = _version(frozen / prefix / 'rivet/__init__.py')
        if confirmation and engine == 'baseline':
            if study._digest({name:source[prefix+name] for name in _CLIENT_011}) != _BASELINE_011:
                raise ValueError('Не совпадает зафиксированный клиент 0.11.0')
            if any(source[prefix+name] != source[name] for name in _CLIENT_011
                   if name.startswith('bench/') or name == 'rivet/provider.py'):
                raise ValueError('Не совпадает общий транспорт или адаптер')
            continue
        for name in _CLIENT:
            if (engine == 'rivet' or name not in client_files) and source[prefix + name] != source[name]:
                raise ValueError(f'Не совпадает общий код: {name}')
    names = _CONFIRMATION if confirmation else _REPLICATION if replication else _TASKS
    selection = _selection(replication, confirmation=confirmation)
    if confirmation or replication:
        fields['transport'] = dict(policy='shared-controller', stock_provider_sha256=_STOCK_PROVIDER,
                                   measured_sha256=source['rivet/provider.py'])
        expected = ('0.11.0', '0.12.0') if confirmation else ('0.9.0', '0.11.0')
        if versions != dict(zip(_ENGINES,expected)):
            raise ValueError(f'Для независимой проверки нужны Rivet {expected[0]} и {expected[1]}')
        if hashlib.sha256('\n'.join(names).encode()).hexdigest() != selection['selected_ids_sha256']:
            raise ValueError('Изменился список задач независимой проверки')
    fields.update(kind='confirmation' if confirmation else 'replication' if replication else 'holdout', selection=selection,
                  slots=_schedule(names), versions=versions,
                  tasks={task: study._digest(tasks[task]) for task in names}, source=source,
                  retry_order='attempt-then-slot', max_consecutive_infra=study._MAX_FAILURES)
    return fields


def freeze(baseline, out, *, replication=False, confirmation=False):
    options = dict(replication=replication, confirmation=confirmation)
    if replication and confirmation:
        raise ValueError('Выберите только один протокол')
    baseline = Path(baseline).resolve(strict=True)
    out = Path(out).absolute()
    if os.path.lexists(out):
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tasks = study.cases()
    with tempfile.TemporaryDirectory(dir=out.parent, prefix='.holdout-') as tmp:
        root = Path(tmp) / 'plan'
        for name, src in _inventory(baseline, **options):
            if not src.is_file() or src.resolve(strict=True) != src:
                raise ValueError(f'Ожидался локальный файл: {name}')
            dest = root / 'frozen' / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(src.read_bytes())
        fields = _conditions(root, tasks, **options)
        if any(_hash(path) != fields['source'][name] for name, path in _inventory(baseline, **options)):
            raise ValueError('Исходники изменились при подготовке плана')
        fields.update(peers=native.identity(), created=datetime.now(timezone.utc).isoformat())
        plan = study._seal(fields)
        for directory in ('attempts', 'scores'):
            (root / directory).mkdir()
        study._write(root / 'plan.json', plan)
        _publish(root, plan, [])
        if os.path.lexists(out):
            raise FileExistsError(out)
        root.rename(out)
    return plan


def _load(root, *, live):
    plan = paired._read(root / 'plan.json')
    tasks = study.cases()
    fields = _conditions(root, tasks, replication=plan['kind'] == 'replication',
                         confirmation=plan['kind'] == 'confirmation')
    fields.update(created=plan['created'], peers=plan['peers'])
    if study._digest(fields) != plan['id']:
        raise ValueError('Изменились план, задания, исходники или среда')
    if live and native.identity() != plan['peers']:
        raise ValueError('Установленные соперники не совпадают с планом')
    for name in ('attempts', 'scores'):
        directory = root / name
        if (not directory.is_dir() or directory.resolve() != directory or any(
                p.is_symlink() or not p.is_file() or p.suffix not in ('.json', '.pending')
                for p in directory.iterdir())):
            raise ValueError(f'Неверный каталог результатов: {name}')
    return plan, tasks


def _module(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    # Avoid creating bytecode files inside the sealed client tree.
    exec(compile(path.read_bytes(), str(path), 'exec', dont_inherit=True), vars(module))
    return module


def _capture(root, plan, slot, number, task, token):
    runner = study
    product = slot['product']
    if product in _ENGINES:
        # native.measured starts a fresh -I -S -B interpreter using the parent
        # of its own bench/ as the import root. Give it only the pinned driver
        # and this engine, never the controller's corpus or another engine.
        # A private module binding leaves the shared study and sys.path intact.
        runner = _module('bench._holdout_study', Path(study.__file__))
        runner.native = _module('bench._holdout_native',
                                root / 'frozen' / 'clients' / product / 'bench/native.py')
        slot = dict(slot, product='rivet')  # Keep the original, distinct evidence key.
    return runner._capture(root, plan['id'], slot, number, task['prompt'], task['files'], token)


def _queue(plan, rows, done, counts):
    # Sorting by attempt then frozen slot order preserves the same retry queue
    # across --limit boundaries, including an interrupted scoring operation.
    positions = {s['key']: i for i, s in enumerate(plan['slots'])}
    todo = sorted((s for s in plan['slots'] if s['key'] not in done),
                  key=lambda s: counts[s['key']])
    if todo and rows:
        first = todo[0]['key']
        last = max((r['attempt'], positions[r['key']]) for r in rows)
        if last >= (counts[first] + 1, positions[first]):
            raise ValueError('Нарушен порядок попыток')
    return todo


def _quality(matched):
    result = {}
    for product in _PRODUCTS:
        records = [group[product] for group in matched.values()]
        times = sorted(row['elapsed'] for row in records)
        successes = sum(row['status'] == 'pass' for row in records)
        result[product] = dict(passed=successes, rate=successes / len(times) if times else None,
                               median=median(times) if times else None,
                               p95=times[ceil(.95 * len(times)) - 1] if times else None,
                               cost=metrics._cost(records))
    pairs = {}
    for peer in _PRODUCTS:
        if peer == 'rivet':
            continue
        delta = {task: int(group['rivet']['status'] == 'pass') - int(group[peer]['status'] == 'pass')
                 for task, group in matched.items()}
        counts = Counter(delta.values())
        wins, losses = counts[1], counts[-1]
        pairs[peer] = dict(wins=wins, losses=losses, ties=len(delta) - wins - losses,
                           delta_pp=100 * (wins - losses) / len(delta) if delta else None,
                           p=metrics._mcnemar(wins, losses) if delta else None, by_task=delta)
    return dict(matched=len(matched), products=result, pairs=pairs)


def summarize(plan, rows):
    slots = {s['key']: s for s in plan['slots']}
    groups = {s['task']: {} for s in plan['slots']}
    infra = Counter()
    costs = {}
    for product in _PRODUCTS:
        records = [r for r in rows if slots[r['key']]['product'] == product]
        costs[product] = metrics._cost(records)
        costs[product]['unknown_usage'] = sum(paired._usage(plan, r['api'])['unknown'] for r in records)
    for row in rows:
        slot = slots[row['key']]
        if row['status'] == 'infra':
            infra[row['reason']] += 1
        else:
            group = groups[slot['task']]
            if slot['product'] in group:
                raise ValueError('Повтор зачтённого запуска')
            group[slot['product']] = row
    matched = {task: group for task, group in groups.items() if len(group) == len(_PRODUCTS)}
    outcomes = {t: {p: g[p]['status'] if p in g else None for p in _PRODUCTS} for t, g in groups.items()}
    suites = {s: dict(planned=plan['selection']['per_suite'],
                      **_quality({t: g for t, g in matched.items() if t.startswith(s + '-')}))
              for s in ('humaneval', 'mbpp')}
    totals = dict(metrics._cost(rows), unknown_usage=sum(c['unknown_usage'] for c in costs.values()))
    return dict(id=plan['id'], kind=plan['kind'], planned=len(slots), valid=len(rows) - infra.total(),
                complete=len(matched) == len(groups), infra=infra.total(), infra_by_reason=dict(infra),
                outcomes=outcomes, suites=suites, costs=costs, totals=totals, **_quality(matched))


def markdown(plan, summary):
    def number(x):
        return '—' if x is None else f'{x:.2f}'.replace('.', ',')

    total = summary['matched']
    scope = ('Выводы относятся только к этим 16 задачам.' if plan['kind'] in ('replication', 'confirmation')
             else 'На шести задачах нельзя установить общее лидерство.')
    lines = ['# Сравнение двух версий Rivet, FreeHand и OpenCode', '',
             f"План {plan['id']}", '',
             f"Rivet {plan['versions']['baseline']} (baseline) и {plan['versions']['rivet']} (rivet), "
             f"FreeHand {plan['peers']['freehand']['version']}, OpenCode {plan['peers']['opencode']['version']}.",
             f"Hollow {plan['model']}, effort выбирает провайдер. "
             f"На запуск отведено {plan['seconds']} с и {plan['calls']} вызовов по {plan['output']} выходных токенов.", '',
             f"Зачтено {summary['valid']} из {summary['planned']} запусков. "
             f"Полных четвёрок {total} из {len(plan['tasks'])}. Сбоев инфраструктуры {summary['infra']}.",
             metrics._counts(summary['infra_by_reason']), '',
             'В сравнении участвуют только полные четвёрки. Засчитывается первая попытка без сбоя инфраструктуры. '
             f'Успех означает pass у общего судьи. {scope}', '',
             '| Задача | baseline | rivet | freehand | opencode |', '|---|---|---|---|---|']
    for task in summary['outcomes']:
        statuses = [summary['outcomes'][task][p] or '—' for p in _PRODUCTS]
        lines.append('| ' + ' | '.join([task, *statuses]) + ' |')
    lines += ['', '## Результаты в полных четвёрках', '',
              '| Клиент | Успехи | Медиана, с | p95, с | Вызовы | Вход | Выход |', '|---|---:|---:|---:|---:|---:|---:|']
    for p in _PRODUCTS:
        r = summary['products'][p]
        cost = r['cost']
        score = f"{r['passed']}/{total}" if total else '—'
        lines.append(f"| {p} | {score} | {number(r['median'])} | {number(r['p95'])} | "
                     f"{cost['calls']} | {cost['input']} | {cost['output']} |")
    lines += ['', '| Rivet против | Победы | Поражения | Ничьи | Разница, п. п. | Точный p |',
              '|---|---:|---:|---:|---:|---:|']
    for p, pair in summary['pairs'].items():
        lines.append(f"| {p} | {pair['wins']} | {pair['losses']} | {pair['ties']} | "
                     f"{number(pair['delta_pp'])} | {metrics._number(pair['p'], '.4g')} |")
    lines += ['', 'Точный двусторонний тест Мак-Немара без поправки на три сравнения.', '',
              '## Все попытки, включая сбои и неполные четвёрки', '',
              '| Клиент | Попытки | Повторы задач | Вызовы | Повторы HTTP | Вход | Выход | Неполный usage | Время, с |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for p in _PRODUCTS:
        c = summary['costs'][p]
        lines.append(f"| {p} | {c['attempts']} | {c['reruns']} | {c['calls']} | {c['retries']} | "
                     f"{c['input']} | {c['output']} | {c['unknown_usage']} | {number(c['seconds'])} |")
    lines += ['', 'В таблицах указан известный расход. Значения effort в завершённых ответах приведены ниже.',
              '', metrics._counts(summary['totals']['effort'])]
    return '\n'.join(lines) + '\n'


def _publish(root, plan, rows):
    summary = summarize(plan, rows)
    study._write(root / 'summary.json', summary, replace=True)
    study._write(root / 'report.md', markdown(plan, summary), replace=True)
    return summary


def prompt_key():
    """Do not fall back to echoing a key when hidden terminal input is unavailable."""
    with warnings.catch_warnings():
        warnings.simplefilter('error', GetPassWarning)
        return getpass('Ключ Hollow (ввод скрыт) > ')


def _require_default_endpoint():
    base = os.environ.get('HOLLOW_BASE_URL', '').strip() or provider.DEFAULT_BASE_URL
    if provider._endpoint(base) != provider._endpoint(provider.DEFAULT_BASE_URL):
        raise provider.Failure('config', 'non_default_endpoint')


def _token(key_loader):
    if key_loader is None:
        return study.load_key()
    # Check before asking and again in case the callback changed the destination.
    _require_default_endpoint()
    try:
        value = key_loader()
    except (EOFError, GetPassWarning):
        raise provider.Failure('config', 'interactive_terminal_required') from None
    except Exception:
        raise provider.Failure('config', 'key_loader_failed') from None
    _require_default_endpoint()
    return provider._key(value)  # Never fall back to a profile for an empty callback result.


def run(out, limit=None, *, key_loader=None, progress=None):
    """Resume the plan. Call the optional key loader once, only if attempts are pending."""
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError('Нужен положительный лимит новых попыток')
    root = Path(out).resolve(strict=True)
    with study._writer(root):
        plan, tasks = _load(root, live=True)
        study._recover(root)
        rows, done, counts = study._restore(root, plan, tasks)
        todo = _queue(plan, rows, done, counts)
        if not todo:
            return _publish(root, plan, rows)
        token = _token(key_loader)
        (root / 'audit.json').unlink(missing_ok=True)
        failures = 0
        for _ in range(len(plan['slots']) if limit is None else limit):
            if not todo:
                break
            slot = todo.pop(0)
            key, task = slot['key'], tasks[slot['task']]
            counts[key] += 1
            public = {'prompt': task['prompt'], 'files': task['files']}
            row = _capture(root, plan, slot, counts[key], public, token)
            result = study._evaluate(root, row, task['tests'])
            rows.append(result)
            if result['status'] == 'infra':
                failures += 1
                todo.append(slot)
            else:
                failures = 0
                done.add(key)
            _publish(root, plan, rows)
            if progress:
                progress(result, len(done), len(plan['slots']))
            if failures and (failures >= study._MAX_FAILURES or result['api']['failure'] in ('auth', 'config', 'quota')
                             or result['reason'] in ('response_effort', 'response_model', 'certificate')
                             or result['reason'].startswith('native_os_error_')):
                break
        return _publish(root, plan, rows)


def audit(out):
    """Replay every submitted solution with no provider or installed peer required."""
    root = Path(out).resolve(strict=True)
    with study._writer(root):
        plan, tasks = _load(root, live=False)
        (root / 'audit.json').unlink(missing_ok=True)
        if any(any((root / name).glob('*.pending')) for name in ('attempts', 'scores')):
            raise ValueError('Есть незавершённые записи. Сначала выполните run')
        rows, done, counts = study._restore(root, plan, tasks, replay=True)
        _queue(plan, rows, done, counts)
        summary = summarize(plan, rows)
        if study._digest(summary) != study._digest(paired._read(root / 'summary.json', sealed=False)):
            raise ValueError('Итоги не совпадают с повторной проверкой')
        if markdown(plan, summary) != (root / 'report.md').read_text(encoding='utf-8'):
            raise ValueError('Отчёт не совпадает с повторной проверкой')
        study._write(root / 'audit.json', study._seal(dict(plan=plan['id'], summary=study._digest(summary),
                     valid=len(done), attempts=len(rows), matched=summary['matched'],
                     at=datetime.now(timezone.utc).isoformat())), replace=True)
        return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('freeze', 'run', 'audit'):
        command = commands.add_parser(name)
        command.add_argument('--out', type=Path, required=True, help='каталог плана')
        if name == 'freeze':
            command.add_argument('--baseline', type=Path, required=True, help='корень исходной версии Rivet')
            protocol = command.add_mutually_exclusive_group()
            protocol.add_argument('--replication', action='store_true', help='16 независимых задач для 0.9.0 и 0.11.0')
            protocol.add_argument('--confirmation', action='store_true', help='16 новых задач для 0.11.0 и 0.12.0')
        if name == 'run':
            command.add_argument('--limit', '--attempts', type=int,
                                 help='предел новых попыток со сбоями, по умолчанию размер плана (24 или 64)')
            command.add_argument('--ask-key', action='store_true', help='ввести ключ скрыто в интерактивном терминале')
    args = parser.parse_args(argv)
    try:
        if args.command == 'freeze':
            plan = freeze(args.baseline, args.out, replication=args.replication, confirmation=args.confirmation)
            print(f"План {plan['id']} · {len(plan['slots'])} запусков · {args.out / 'plan.json'}")
            return 0
        if args.command == 'run':
            summary = run(args.out, args.limit, key_loader=prompt_key if args.ask_key else None,
                          progress=study._progress)
        else:
            summary = audit(args.out)
        print(f"Зачтено {summary['valid']}/{summary['planned']} · полных четвёрок {summary['matched']}/{len(summary['outcomes'])} "
              f"· сбоев {summary['infra']} · {args.out / 'report.md'}")
        return 3 if args.command == 'run' and not summary['complete'] else 0
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError, SyntaxError, provider.Failure) as exc:
        print(f'Ошибка сравнения — {exc}', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == '__main__':
    sys.exit(main())
