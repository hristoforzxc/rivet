"""Refresh the two Markdown reports from one checked ledger and its PNGs, offline."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .panel_chart import check_figures
from .panel_data import BINARY, CLIENTS, DATA, SUITES, read_panel
from .panel_stats import closed_with_gaps, report
from .scorecard import require


START, END = '<!-- panel:start -->', '<!-- panel:end -->'
MATRIX = '![Результаты пяти харнессов на общих задачах каждого из восьми наборов.](docs/images/benchmark-details.png)'
OVERVIEW = '![Средняя доля решений, оценка стоимости и медианное время по пяти участникам.](docs/images/benchmarks.png)'
PREVIEW = '![Сколько задач решил каждый харнесс, оценка стоимости и медианное время.](docs/images/benchmarks.png)'


def num(n, digits=1, *, delta=False):
    if n is None:
        return '—'
    if 0 < abs(n) < .5 * 10**-digits:
        return ('< ' if n > 0 else '> −') + num(10**-digits, digits)
    prefix = '+' if delta and n > 0 else ''
    return prefix + f'{n:.{digits}f}'.replace('.', ',').replace('-', '−')


def span(limits):
    return ' … '.join(map(num, limits)) if limits else '—'


def _end(panel):
    ends = [datetime.fromisoformat(row[k]) + timedelta(seconds=row['seconds'] or 0)
            for rows, k in ((panel.trials, 'utc'), (panel.calls, 'started')) for row in rows]
    return max(ends).astimezone(timezone.utc).strftime('%d.%m.%Y, %H:%M UTC')


def _scope(panel):
    done = panel.status['matched_tasks']
    n = len(panel.plan['questions'])
    title = 'Замер завершён' if panel.status['complete'] else 'Промежуточный замер'
    if closed_with_gaps(panel.status):
        title = 'Сбор завершён с пропусками'
    return f'**{title}** · {_end(panel)} · Общих задач — **{done} из {n}**.'


def headline(panel, stats):
    products = stats['products']
    r, f, pair = products['rivet'], products['freehand'], stats['paired']['freehand']
    version = panel.plan['clients']['rivet']['version']
    parts = [_scope(panel) + f" Модель у всех одна — `{panel.plan['model']}`."]
    n = r['binary_tasks']
    if r['primary'] is not None:
        parts.append(OVERVIEW)
        parts.append(f"При равном весе семи наборов Rivet {version} получил **{num(r['primary'])}%**, "
                     f"FreeHand — **{num(f['primary'])}%**. Разница в процентных пунктах — "
                     f"**{num(pair['delta_points'], delta=True)}**. Индекс AA-Omniscience считается отдельно.")
    else:
        parts.append(PREVIEW if n else MATRIX)
        missing = ', '.join(SUITES[s] for s in BINARY if not stats['matched'][s])
        parts.append(f'Среднее по семи наборам не рассчитано. Нет общих оценок по {missing}.')
    if n:
        parts.append(f"На общих задачах без AA Rivet {version} решил **{r['binary_passed']} из {n}**, "
                     f"FreeHand — **{f['binary_passed']} из {n}**.")
        parts.append(MATRIX)
    return '\n\n'.join(parts)


def _grid(header, rows):
    yield '| ' + ' | '.join(header) + ' |'
    yield '|---|' + '---:|' * (len(header)-1)
    for values in rows:
        require(len(values) == len(header), 'Invalid number of columns')
        yield '| ' + ' | '.join(map(str, values)) + ' |'


def _results(panel, stats):
    def row(label, fn):
        return [label, *(fn(stats['products'][p]) for p in CLIENTS)]
    yield ['Версия', *(panel.plan['clients'][p]['version'] for p in CLIENTS)]
    for name, title in SUITES.items():
        n = len(stats['matched'][name])
        total = panel.plan['suites'][name]
        if name == 'aa':
            yield row(f'{title} · индекс ({n}/{total})', lambda r: num(r['suites']['aa']['score']))
        else:
            yield row(f'{title} ({n}/{total})', lambda r: f"{r['suites'][name]['passed']}/{n}" if n else '—')
    yield row('**Среднее по семи наборам, %**', lambda r: '**' + num(r['primary']) + '**')
    yield row('Всего решено без AA', lambda r: f"{r['binary_passed']}/{r['binary_tasks']}" if r['binary_tasks'] else '—')
    yield row('Медиана времени, с', lambda r: num(r['matched']['median_seconds']))
    yield row('Оценка за задачу, USD', lambda r: num(r['matched']['mean_usd'], 5))
    yield row('Вызовы без данных о токенах', lambda r: r['matched']['usage'].get('missing_usage', 0))
    yield row('Запуски без вызовов API', lambda r: r['matched']['no_api'])
    yield row('Тайм-ауты клиента', lambda r: r['matched']['timeouts'])


def _pairs(stats):
    for p in tuple(CLIENTS)[1:]:
        c = stats['paired'][p]
        yield [CLIENTS[p], c['wins'], c['ties'], c['losses'], num(c['delta_points'], delta=True),
               span(c['interval95']), num(c['p'], 4), num(c.get('holm_p'), 4)]


def _aa(stats):
    for p in CLIENTS:
        r = stats['products'][p]['suites']['aa']
        yield [CLIENTS[p], *(r['grades'].get(k, 0) for k in 'ABCD'), num(r['score'])]


def _coverage(panel, stats):
    for p in CLIENTS:
        r = stats['products'][p]
        attempts = r['attempted']['runs']
        scored = sum(k.endswith('.'+p) for k in panel.grades)
        yield [CLIENTS[p], attempts, r['infra'], attempts - r['infra'], scored,
               num(r['attempted']['measured_usd'], 4), span(r['bounds']['primary'])]


def _terminal(panel):
    tasks = [q['id'] for q in panel.plan['questions'] if q['suite'] == 'terminal']
    if not any(f'{t}.{p}' in panel.grades for t in tasks for p in CLIENTS):
        return []
    lines = ['', '## Terminal-Bench 4.1 по отдельным заданиям', '',
             'В ячейке указано число пройденных проверок из общего числа. Пропущенные проверки указаны отдельно. '
             'Знак ✓ означает, что исходный оценщик дал награду 1. Частичное прохождение баллов не даёт. '
             'Прочерк означает отсутствие оценки, «0 без тестов» — зачётный запуск без проверяемого решения.', '']

    def cell(task, client):
        item = panel.grades.get(f'{task}.{client}')
        if item is None:
            return '—'
        r = item['result']
        if 'tests' not in r:
            return '0 без тестов'
        skips = f" (пропуски — {r['tests_skipped']})" if r['tests_skipped'] else ''
        return f"{r['tests_passed']}/{r['tests']}" + skips + (' ✓' if r['passed'] else '')

    lines.extend(_grid(['Задание', *CLIENTS.values()],
                       ([f'`{t}`', *(cell(t, p) for p in CLIENTS)] for t in tasks)))
    if not panel.matched('terminal'):
        lines += ['', 'Ни у одного задания нет оценок всех пяти участников. Эти проверки не входят в общий зачёт.']
    return lines


def _with_api(stats):
    data = stats['api_sensitivity']
    if not data['omitted']:
        return []
    n = sum(map(len, data['matched'].values()))
    lines = ['', '## Как повлияли запуски без вызовов API', '',
             'Основной результат учитывает запуск, даже если клиент завершился до обращения к модели. '
             'Для дополнительной проверки мы исключили такую задачу сразу у всех пяти участников. '
             f'Осталось общих задач — **{n}**, из них AA — **{len(data["matched"]["aa"])}**. '
             'Этот пересчёт появился после начала эксперимента. Он показывает чувствительность результата '
             'к сбоям запуска и не устанавливает их причину.', '']
    rows = []
    for name, label in CLIENTS.items():
        p = data['products'][name]
        solved = f"{p['binary_passed']}/{p['binary_tasks']}" if p['binary_tasks'] else '—'
        rows.append([label, solved, num(p['primary']), num(p['suites']['aa']['score']),
                     num(p['matched']['median_seconds']), num(p['matched']['mean_usd'], 5)])
    lines.extend(_grid(['Участник', 'Решено без AA', 'Среднее, %', 'Индекс AA', 'Медиана, с', 'USD за задачу'], rows))
    lines += ['', 'Задачи, исключённые только при пересчёте, и клиенты без вызовов API', '']
    lines.extend(f"- {task} — " + ', '.join(CLIENTS[p] for p in products)
                 for task, products in data['omitted'].items())
    return lines


def full_report(panel, stats):
    s = panel.status
    lines = [_scope(panel), '', MATRIX, '', '## Сопоставимые результаты', '',
             'В скобках указано число общих задач и размер выборки. В ячейках — число решений из числа общих задач. '
             'Прочерк означает, что данных для расчёта нет.', '']
    lines.extend(_grid(['Набор', *CLIENTS.values()], _results(panel, stats)))
    lines += ['', '## Сравнение с Rivet по одним и тем же задачам', '',
              'Победа означает, что задачу решил только Rivet из рассматриваемой пары. Ничья включает и два неудачных '
              'решения. Δ показывает разницу средних в процентных пунктах. Положительное значение в пользу Rivet.', '']
    lines.extend(_grid(['Соперник', 'Победы', 'Ничьи', 'Поражения', 'Δ, п. п.', '95% интервал', 'p', 'p по Холму'],
                       _pairs(stats)))
    f = stats['paired']['freehand']
    if f['quality_ratio'] is not None:
        lines += ['', 'Отношение средних Rivet и FreeHand на этой выборке — '
                  f"**{num(f['quality_ratio'], 3)}×**. Обе доли рассчитаны на одних и тех же задачах."]
    if closed_with_gaps(s):
        lines += ['', '**Сбор окончен.** У части запусков исчерпаны повторы. '
                  'Пропуски могли повлиять на состав общей выборки.']
        if f['delta_points'] is None:
            lines += ['', 'Без общих оценок во всех семи наборах нельзя определить разницу средних, '
                      'интервалы и значения p для основной метрики. Победы, ничьи и поражения относятся '
                      'только к общим задачам с бинарной оценкой.']
    elif not s['complete']:
        lines += ['', '**Промежуточные оценки.** По мере поступления ответов меняется состав задач. '
                  'Значения p при многократном просмотре данных не подтверждают итоговое превосходство.']
    elif f.get('holm_p', 1) >= .05:
        lines += ['', 'После поправки на четыре сравнения различие между Rivet и FreeHand статистически '
                  'не подтверждено при уровне значимости 0,05.']
    lines += ['', '## AA-Omniscience Public v1.1', '',
              'Индекс равен `100 × (верные − неверные) / все вопросы`. Частичные ответы и пропуски '
              'остаются в знаменателе. Шкала идёт от −100 до +100.', '']
    lines.extend(_grid(['Участник', 'Верные', 'Неверные', 'Частичные', 'Пропуски', 'Индекс'], _aa(stats)))
    lines.extend(_terminal(panel))
    lines.extend(_with_api(stats))
    lines += ['', '## Все попытки и расходы', '',
              f"Из **{s['attempts']}** попыток в зачёт вошло **{s['accepted']}**. "
              f"Инфраструктурных сбоев — **{s['infra']}**. Проверено **{s['scored']} из {s['planned']}** "
              f"пар «задача × участник». Исчерпанных лимитов повторов — {s['exhausted']}. "
              f"Запросов без вердикта судьи — {s['remaining_grader_requests']}, "
              f"из них с исчерпанным лимитом — {s['exhausted_grades']}.", '']
    lines.extend(_grid(['Участник', 'Попытки', 'Сбои', 'В зачёте', 'Оценено', 'Всего, USD', 'Границы среднего, %'],
                       _coverage(panel, stats)))
    missing = s['agent_usage']['missing_usage'] + s['judge_usage']['missing_usage']
    lines += ['', f"Все попытки вместе с работой судьи обошлись по расчёту в **{num(s['estimated_usd'], 4)} USD**. "
              f"На судью пришлось {num(stats['judge']['measured_usd'], 4)} USD за {stats['judge']['runs']} "
              f"попыток. Вызовов без данных о расходе токенов — {missing}. "
              'Границы показывают, каким станет среднее на всём плане, если каждое ещё не оценённое решение '
              'получит 0 или каждое получит 1.', '',
              f"План [`{panel.plan['id']}`](benchmarks/013/plan.json)", '',
              f"Манифест [`{panel.manifest}`](benchmarks/013/manifest.json)"]
    return '\n'.join(lines)


def insert(text, section):
    require(text.count(START) == text.count(END) == 1 and text.index(START) < text.index(END),
            'Report needs one ordered pair of panel markers')
    return text.split(START)[0] + START + '\n\n' + section + '\n\n' + END + text.split(END)[1]


def refresh(repo, *, check=False, complete=True, expected=None):
    panel = read_panel(repo/'benchmarks/013', complete=complete, expected=expected)
    require(panel.plan['clients']['rivet']['version'] == '0.13.0' and panel.plan['seed'] == 'rivet-1'
            and panel.plan['coding_count'] == 24, 'Wrong study for these documents')
    stats = report(panel)
    check_figures(panel, stats, repo/'docs/images')
    updates = {}
    for filename, render in [('README.md', headline), ('BENCHMARKS.md', full_report)]:
        path = repo/filename
        source = path.read_text(encoding='utf-8')
        wanted = insert(source, render(panel, stats))
        if source != wanted:
            updates[path] = wanted
    if check:
        require(not updates, 'Stale report in ' + ', '.join(p.name for p in updates))
    else:
        for path, contents in updates.items():
            path.write_bytes(contents.encode('utf-8'))
    return panel.manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=DATA.parents[1])
    parser.add_argument('--check', action='store_true', help='Read only and fail if any generated section is stale')
    parser.add_argument('--expect', help='Require this independently recorded manifest digest')
    parser.add_argument('--partial', action='store_true', help='Accept a clearly labelled incomplete study')
    args = parser.parse_args(argv)
    print(refresh(args.repo, check=args.check, complete=not args.partial, expected=args.expect))


if __name__ == '__main__':
    main()
