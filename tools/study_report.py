"""Recompute paired comparisons from predeclared, audited public ledgers."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import fmean, median

from . import logic_field, panel_data as data, plan_field, reasoning_field, reasoning_pair, trace_field, transfer_pair
from .panel_docs import _end, _grid, num
from .panel_stats import closed_with_gaps
from .scorecard import require

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'benchmarks/015'
STUDIES = {'paired': reasoning_pair, 'field': reasoning_field, 'transfer': transfer_pair,
           'logic': logic_field, 'trace': trace_field, 'plan': plan_field}
TRIAL_FILES = {'logic': 'logic-plan.json', 'trace': 'trace-field-plan.json', 'plan': 'field-plan.json'}
NEW_STUDIES = tuple(TRIAL_FILES)
FIVE_CLIENTS = ('field', *NEW_STUDIES)
PROTOCOL = 'db7292f3c200440fbc8c376b6e2859d89fb1bc96f5f7b939483708d9dc2d25ec'
TITLES = {'paired': 'BBEH с обязательным вызовом модели', 'field': 'BBEH с правом ответить локально',
          'transfer': 'Rivet и FreeHand на шести наборах', 'logic': 'Пять харнессов на ZebraLogic',
          'trace': 'Пять харнессов на CRUXEval-O и LiveCodeBench Execution v2',
          'plan': 'Пять харнессов на Natural Plan'}


def edition(name):
    return STUDIES[name].trial.DATA.name if name in NEW_STUDIES else DATA.name


def protocols():
    raw = (DATA / 'protocols.json').read_bytes()
    plan = data._record(raw[:-1])
    require(raw.endswith(b'\n') and plan['id'] == PROTOCOL, 'Unexpected protocol list')
    return plan


def read(name, directory, *, partial=False, expected=None):
    panel = STUDIES[name].read_public(directory)
    if name in NEW_STUDIES:
        # read_public has checked the inventory, limits, engine and client order. Require the exact run as well.
        frozen = STUDIES[name].trial.DATA / TRIAL_FILES[name]
        require(frozen.read_bytes() == data.canonical(panel.plan) + b'\n', 'Different predeclared client trial')
    else:
        lock = protocols()
        trial = lock['studies'][name]
        require(panel.plan['id'] == trial['plan'] and panel.plan['engine'] == lock['engine'] and
                panel.plan['model'] == lock['model'] and panel.plan['suites'] == trial['suites'] and
                panel.status['planned'] == trial['slots'] and list(STUDIES[name].CLIENTS) == trial['products'],
                'This ledger does not match the published protocol')
    require(expected is None or panel.manifest == expected, 'Unexpected study manifest')
    require(panel.status['complete'] or partial, 'Incomplete study requires --partial')
    return analyze(name, panel)


def _divide(a, b):
    return a / b if a is not None and b else None


def _metrics(panel, tasks, client):
    keys = [task + '.' + client for task in tasks]
    rows = [panel.accepted[k] for k in keys]
    binary = [k for k in keys if tasks[k.rsplit('.', 1)[0]] != 'aa']
    local = [k for k, r in zip(keys, rows, strict=True) if not r['usage']['calls'] and r['status'] == 'score']
    correct = sum(panel.grades[k]['result']['passed'] for k in binary)
    usage = data._total(rows)
    usd = sum(panel.accepted[k]['usage']['quarter_micro_usd'] for k in binary) / 4e6
    return dict(binary=len(binary), correct=correct, offline=len(local),
                local_correct=sum(panel.grades[k]['result']['passed'] for k in local),
                median_seconds=median(r['seconds'] for r in rows), mean_seconds=fmean(r['seconds'] for r in rows),
                calls=usage['calls'],
                usd=usage['quarter_micro_usd']/4e6, cost_per_correct=_divide(usd, correct),
                missing=usage['missing_usage'], timeouts=sum(r['timeout'] for r in rows),
                no_call_failures=sum(not r['usage']['calls'] and r['status'] != 'score' for r in rows))


def _contrasts(name, stats):
    if name == 'paired':
        rows = [('freehand', stats)]
    elif name in FIVE_CLIENTS:
        rows = stats['contrasts'].items()
    else:
        rows = [(s, r) for s, r in stats['suites'].items() if s != 'aa']
    for key, r in rows:
        yield dict(label=data.SUITES[key] if name == 'transfer' else data.CLIENTS[key],
                   wins=r['wins'], losses=r['losses'], ties=r['ties'], delta=r.get('delta_points', r.get('delta')),
                   p=r.get('exact_p', r.get('exact_two_sided_p')), holm=r.get('holm_p'))


def _drop_category(panel, tasks):
    """Rivet minus FreeHand after omitting each complete BBEH stratum in turn."""
    if not panel.status['complete'] or set(tasks.values()) != {'bbeh'}:
        return None
    groups = {}
    for q in panel.plan['questions']:
        task = q['id']
        require(task in tasks, 'Incomplete stratum')
        a, b = (panel.grades[task + '.' + name]['result']['points'] for name in ('rivet', 'freehand'))
        groups.setdefault(q['stratum'], []).append(a - b)
    if len(groups) < 2:
        return None
    total = sum(map(sum, groups.values()))
    gaps = [100 * (total - sum(group)) / (len(tasks) - len(group)) for group in groups.values()]
    return dict(groups=len(groups), min=min(gaps), max=max(gaps))


def _by_size(panel, tasks, metrics):
    sizes = {}
    for q in panel.plan['questions']:
        s = sizes.setdefault(q['stratum'], dict(planned=0, matched=0, correct=dict.fromkeys(metrics, 0)))
        s['planned'] += 1
        if q['id'] in tasks:
            s['matched'] += 1
            for client in metrics:
                s['correct'][client] += panel.grades[q['id'] + '.' + client]['result']['points']
    require(sum(s['matched'] for s in sizes.values()) == len(tasks) and
            all(sum(s['correct'][c] for s in sizes.values()) == m['correct'] for c, m in metrics.items()),
            'Stratum totals differ from matched scores')
    return dict(sorted(sizes.items()))


def analyze(name, panel):
    module = STUDIES[name]
    stats = module.summary(panel)
    tasks = {t: s for s in panel.plan['suites'] for t in panel.matched(s)}
    require(len(tasks) == stats['matched'] == panel.status['matched_tasks'] > 0, 'No consistent common sample')
    metrics = {k: _metrics(panel, tasks, k) for k in module.CLIENTS}
    for key, result in metrics.items():
        require(result['correct'] == stats['products'][key]['correct'], 'Different numbers of correct answers')
    rv, fh = metrics['rivet'], metrics['freehand']
    primary = 'macro' if name == 'transfer' else 'accuracy'
    scores = {k: r[primary] for k, r in stats['products'].items()}
    ratios = dict(accuracy=_divide(scores['rivet'], scores['freehand']),
                  median_time=_divide(fh['median_seconds'], rv['median_seconds']),
                  calls=_divide(fh['calls'], rv['calls']),
                  cost_per_correct=_divide(fh['cost_per_correct'], rv['cost_per_correct']))
    view = dict(name=name, stats=stats, metrics=metrics, ratios=ratios, contrasts=list(_contrasts(name, stats)),
                drop_category=_drop_category(panel, tasks),
                versions={k: panel.plan['clients'][k]['version'] for k in metrics}, model=panel.plan['model'],
                status=panel.status, end=_end(panel))
    if name in NEW_STUDIES:
        view['sizes'] = _by_size(panel, tasks, metrics)
    return view


def _table(view):
    for name, r in view['metrics'].items():
        n = r['binary']
        fraction = f"{r['correct']}/{n}" if n else '—'
        row = [data.CLIENTS[name], view['versions'][name], fraction]
        if view['name'] in FIVE_CLIENTS:
            row.append(f"{r['local_correct']}/{r['offline']}" if r['offline'] else '—')
        yield [*row, r['calls'], num(r['median_seconds'], 2), num(r['mean_seconds'], 2), num(r['usd'], 4),
               *([num(_divide(r['usd'], n), 5)] if view['name'] in NEW_STUDIES else []), num(r['cost_per_correct'], 5),
               r['timeouts'], r['missing']]


def _six(view):
    stats = view['stats']
    rows = []
    for key, r in stats['suites'].items():
        def cell(name):
            result = r['products'][name]
            if key == 'aa' or not r['matched']:
                return num(result['score'])
            return f"{result['correct']}/{r['matched']} · {num(result['score'])}%"
        label = data.SUITES[key] + (' · индекс' if key == 'aa' else '')
        rows.append([label, f"{r['matched']}/{r['planned']}", cell('rivet'), cell('freehand'), num(r['delta'], delta=True)])
    a, b = (stats['products'][p]['macro'] for p in ('rivet', 'freehand'))
    rows.append(['**Среднее пяти долей, %**', '', num(a), num(b), num(a-b if a is not None else None, delta=True)])
    yield from _grid(['Набор', 'Общих', 'Rivet', 'FreeHand', 'Δ'], rows)
    yield ''
    yield 'По AA считаем разницу долей верных и неверных ответов, умноженную на 100. Пропуски остаются в знаменателе.'
    yield ''
    aa = stats['suites']['aa']['products']
    yield from _grid(['AA-Omniscience', 'Верные', 'Неверные', 'Частичные', 'Пропуски'],
                     ([data.CLIENTS[k], *(r['grades'].get(t, 0) for t in 'ABCD')] for k, r in aa.items()))
    yield ''


def markdown(view):
    name, stats, status = view['name'], view['stats'], view['status']
    folder = edition(name)
    method = {'logic': 'zebralogic.md', 'trace': 'python-output.md', 'plan': 'planning-protocol.md'}.get(name, 'studies.md')
    label = 'Завершено' if stats['complete'] else 'Промежуточно'
    if closed_with_gaps(status):
        label = 'Сбор завершён с пропусками'
    rivet, freehand = (stats['products'][k] for k in ('rivet', 'freehand'))
    n = stats['matched']
    lines = [f'# {TITLES[name]}', '', f"**{label}** · {view['end']} · Общих задач — **{n} из {stats['planned']}**. "
             f"Модель — `{view['model']}`.", '', f'![{TITLES[name]}](images/{folder}/{name}.png)', '']
    if name == 'transfer':
        lines += list(_six(view))
        lines += ['В таблице ниже число решений и цена решения относятся к пяти наборам без AA. '
                  'Число вызовов, общая стоимость и оба показателя времени включают AA.', '']
    else:
        lines += [f"Rivet решил **{rivet['correct']} из {n}** ({num(100*rivet['accuracy'])}%), "
                  f"FreeHand — **{freehand['correct']} из {n}** ({num(100*freehand['accuracy'])}%).", '']
    header = ['Участник', 'Версия', 'Решено']
    if name in FIVE_CLIENTS:
        header.append('Локально, верно / ответов')
        lines += ['Любой участник мог ответить локально. В эту колонку попали только своевременные ответы без '
                  'вызова модели. Сбой до первого запроса остаётся неудачей.', '']
    lines.extend(_grid([*header, 'Вызовы', 'Медиана, с', 'Среднее, с', 'USD',
                        *(['USD за задачу'] if name in NEW_STUDIES else []), 'USD за решение', 'Тайм-ауты', 'Нет данных о токенах'],
                       _table(view)))
    lines += ['', 'Расходы оценены по токенам всех зачётных попыток на общих задачах, включая неудачные. '
              'Цена решения равна этим расходам на задачах с бинарной оценкой, делённым на число решений. '
              'Последняя колонка показывает, для скольких вызовов нет данных о токенах. '
              'Прочерк означает отсутствие данных или нулевой знаменатель.', '']
    if name == 'logic':
        lines += ['## Размер таблицы', '',
                  'Размер указан как число домов × число признаков. В каждой ячейке дано число полностью верных '
                  'таблиц на общих задачах. Одна ошибка в значении, порядке или написании лишает ответа балла. '
                  'Если нет ни одной общей задачи, ставим прочерк.', '']
        lines.extend(_grid(['Размер', 'Общих', *data.CLIENTS.values()],
                           ([size.replace('*', ' × '), f"{r['matched']}/{r['planned']}",
                             *(r['correct'][c] if r['matched'] else '—' for c in data.CLIENTS)]
                            for size, r in view['sizes'].items())))
        lines += ['', 'В этом опыте выделено по две задачи каждого размера. Они не входят в '
                  '[выборку из 750 таблиц](zebralogic.md). Сравнивайте по итогам всей выборки. '
                  'Показатели отдельных размеров приведены для разбора ошибок.', '']
    elif name == 'trace':
        releases = {'crux': 'CRUXEval-O', 'execution': 'LiveCodeBench Execution v2'}
        lines += ['## Результаты по наборам', '',
                  'В каждой ячейке указано число верных ответов на общих задачах. Для зачёта должны совпасть '
                  'и значение, и тип результата. Оценщик различает, например, целое число и логическое значение.', '']
        lines.extend(_grid(['Набор', 'Общих', *data.CLIENTS.values()],
                           ([releases[key], f"{r['matched']}/{r['planned']}",
                             *(r['correct'][c] if r['matched'] else '—' for c in data.CLIENTS)]
                            for key, r in view['sizes'].items())))
        lines += ['', 'По [плану выборки](../benchmarks/016/trace-compare.json) из каждого выпуска отобрали '
                  'по 20 разных условий по хешу текста до получения оценок. Между наборами чередовали задания, '
                  'внутри каждого набора меняли порядок участников. Те же задачи входят в [локальный замер]'
                  '(python-output.md). Суммировать результаты этих двух опытов нельзя.', '']
    elif name == 'plan':
        labels = {'calendar_scheduling': 'Calendar Scheduling', 'meeting_planning': 'Meeting Planning',
                  'trip_planning': 'Trip Planning'}
        require(set(view['sizes']) == set(labels), 'Unexpected Natural Plan categories')
        lines += ['## Результаты по видам задач', '',
                  'В таблице указано число ответов, которые засчитали исходные программы Natural Plan. '
                  'В каждой строке участвуют только задачи с оценкой всех пяти клиентов. '
                  'Главный показатель рассчитан по всем общим задачам вместе.', '']
        lines.extend(_grid(['Задача', 'Общих', *data.CLIENTS.values()],
                           ([labels[key], f"{r['matched']}/{r['planned']}",
                             *(r['correct'][c] if r['matched'] else '—' for c in data.CLIENTS)]
                            for key, r in view['sizes'].items())))
        lines += ['', 'В [резерве](../benchmarks/017/planning-compare.json) отобрали по десять вопросов каждого вида. '
                  'Эти вопросы не входят в [локальную проверку 3 240 задач](natural-plan.md). '
                  'Все участники получили одни и те же требования к формату ответа без примеров. '
                  'Ответы перед оценкой не исправляли. Дополнительная проверка ограничений на результаты '
                  'сравнения не влияет.', '']
    ratios = view['ratios']
    lines += ['## Во сколько раз различаются показатели', '']
    lines.extend(_grid(['Числитель / знаменатель', 'Показатель', 'Отношение'], [
        ['Rivet / FreeHand', 'Среднее пяти долей' if name == 'transfer' else 'Доля решений', num(ratios['accuracy'], 3)],
        *[['FreeHand / Rivet', label, num(ratios[key], 3)] for key, label in [
            ('median_time', 'Медиана времени'), ('calls', 'Вызовы модели'), ('cost_per_correct', 'Цена решения')]]]))
    lines += ['', 'Значение выше единицы в каждой строке говорит в пользу Rivet по этому показателю. '
              'Отношение медиан времени учитывает все общие задачи, включая тайм-ауты.', '', '## Парное сравнение', '',
              'Победа означает, что из пары задачу решил только Rivet. Ничья включает два неверных ответа. '
              'Δ — разница долей в процентных пунктах. Для завершённой выборки приводим точное двустороннее '
              'значение p по критерию Мак-Немара.', '']
    header = ['Набор' if name == 'transfer' else 'Соперник', 'Победы', 'Ничьи', 'Поражения', 'Δ, п. п.', 'p']
    if name != 'paired':
        header.append('p по Холму')
    lines.extend(_grid(header, ([r['label'], r['wins'], r['ties'], r['losses'], num(r['delta'], delta=True),
                                 num(r['p'], 5), *([num(r['holm'], 5)] if name != 'paired' else [])]
                                for r in view['contrasts'])))
    if sensitivity := view['drop_category']:
        lines += ['', f"По очереди исключали каждую из {sensitivity['groups']} категорий BBEH. "
                  f"Разница в доле решений Rivet и FreeHand на оставшихся задачах составила "
                  f"**{num(sensitivity['min'], delta=True)} … {num(sensitivity['max'], delta=True)} п. п.** "
                  'Так можно проверить, насколько итог зависит от одной категории. '
                  'Границы показывают разброс этих пересчётов.']
    if not stats['complete']:
        lines += ['', 'Выборка неполная. Итоговую проверку статистической значимости не проводим.']
    lines += ['', '## Проверка', '',
              f"Всего попыток — {status['attempts']}. Из них инфраструктурных сбоев — {status['infra']}. "
              f"Зачтено запусков — {status['accepted']}, оценено — {status['scored']} из {status['planned']}. "
              f"Лимит повторов исчерпан у {status['exhausted']} запусков. "
              f"Запросов без вердикта судьи — {status['remaining_grader_requests']}. "
              f"Расчётная стоимость всего опыта с повторами и оцениванием — {num(status['estimated_usd'], 4)} USD.", '',
              f'[Методика]({method}) · [Обезличенные данные](../benchmarks/{folder}/{name}/) · '
              f'[Контрольные суммы](images/{folder}/{name}.json)', '', '~~~powershell',
              f"py -3.12 -B -X utf8 -m tools.study_report {name} --expect {stats['manifest']}"
              + ('' if stats['complete'] else ' --partial'), '~~~']
    if name in NEW_STUDIES:
        plan = TRIAL_FILES[name]
        inputs = {'logic': 'два файла Parquet', 'trace': 'файлы JSONL и Parquet',
                  'plan': 'данные и программы Natural Plan'}[name]
        directory = {'logic': 'rivet-logic', 'trace': 'rivet-python', 'plan': 'plan'}[name]
        tag = '0.17.0' if name == 'plan' else '0.16.0'
        anchor = 'как-повторить-без-ключа' if name == 'plan' else 'как-проверить'
        lines += ['', '## Как повторить сравнение', '',
                  f'Для проверки всех пяти клиентов возьмите [версию {tag}](https://github.com/hristoforzxc/rivet/tree/v{tag}) '
                  'и [версии клиентов](reproduce.md#подключить-клиентов). Сверьте их с [планом этого запуска]'
                  f'(../benchmarks/{folder}/{plan}). Подготовьте {inputs} по [инструкции]({method}#{anchor}).', '',
                  *(['Установите `absl-py==2.5.1` в окружение, в котором запускаете сравнение.', ''] if name == 'plan' else []),
                  'По каждой задаче у каждого клиента до пяти обращений к модели и 180 секунд. '
                  'Клиент может дать ответ без обращения к модели. Учитывается первая попытка без инфраструктурного '
                  'сбоя. При таком сбое допускается до шести попыток всего. Неверное решение или тайм-аут остаётся '
                  'в зачёте. Для полной выборки поправка Холма учитывает четыре сравнения с Rivet.', '',
                  'Команда run расходует средства. В примере она выполняет одну попытку. Повторяйте её для продолжения '
                  'того же журнала. Лимит расходов проверяется перед попыткой, поэтому последняя может превысить его. '
                  'Для выгрузки незавершённого опыта добавьте к export параметр --partial.', '', '~~~powershell',
                  f'$data = "../{directory}-data"', f'$run = "../{directory}-run"', '$public = $run + "-public"',
                  f'py -3.12 -B -X utf8 -m tools.{name}_field freeze $run --data $data',
                  f'py -3.12 -B -X utf8 -m tools.{name}_field run $run --data $data --ask-key --limit 1 --ceiling 1',
                  f'py -3.12 -B -X utf8 -m tools.{name}_field status $run --data $data',
                  f'py -3.12 -B -X utf8 -m tools.{name}_field export $run --data $data --dest $public',
                  f'py -3.12 -B -X utf8 -m tools.{name}_field report $public', '~~~']
    return '\n'.join(lines) + '\n'


def main(argv=None):
    from . import study_chart as chart
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=STUDIES)
    parser.add_argument('--repo', type=Path, default=ROOT)
    parser.add_argument('--expect', help='Require an independently recorded manifest ID')
    parser.add_argument('--partial', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--render', action='store_true', help='Render in offline Chrome and refresh the report')
    mode.add_argument('--json', action='store_true', help='Emit metrics without reading the report or image')
    args = parser.parse_args(argv)
    name = args.name
    folder = edition(name)
    view = read(name, args.repo/'benchmarks'/folder/name, expected=args.expect, partial=args.partial)
    if args.json:
        print(data.canonical(view).decode())
        return
    dest = args.repo / 'docs/images' / folder
    page = args.repo / 'docs' / (name + '.md')
    meta = dest / (name + '.json')
    text = markdown(view).encode()
    if args.render:
        chart.capture({name: chart.document(view)}, dest)
        meta.write_bytes(chart.source(view, dest))
        page.write_bytes(text)
    require(meta.read_bytes() == chart.source(view, dest), 'Stale figure or metadata')
    require(page.read_bytes() == text, 'Stale Markdown report')
    print(view['stats']['manifest'])


if __name__ == '__main__':
    main()
