"""Recount the 0.17 Natural Plan journal, compare both graders, and publish one offline figure."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import local_report as archive, panel_chart, panel_data, plan_split as split, plan_trial as trial
from .panel_docs import _grid, num
from .render_scorecard import STATIC, embedded, typefaces
from .scorecard import require


ENGINE = '8ee90cb325e8c4697caf5154e23fab9a5f86e3cec515a6236f913c72020cd29a'
COMMIT = '93805a9f015dfb859d2ffd191b76d7adc0aea9f3'
IMAGE = 'natural-plan'
LABELS = dict(zip(split.SETS, ('Календари', 'Встречи', 'Поездки'), strict=True))
NAMES = dict(zip(split.SETS, ('Calendar Scheduling', 'Meeting Planning', 'Trip Planning'), strict=True))
STYLE = """
.plan .line{margin:63px 0 45px;align-items:baseline}.plan .line p{font-size:24px}
.plan h1{font-size:54px}.plan h1 span{color:#3557dd}
.plan .groups{display:grid;grid-template-columns:repeat(3,1fr);gap:50px}
.plan article{min-width:0}.plan h2{font-size:39px;letter-spacing:-1.7px}
.plan .scope{color:#5c5c66;letter-spacing:-.35px;font-size:20px;margin-top:7px}
.plan .score{display:flex;justify-content:space-between;align-items:baseline;margin:30px 0 6px}
.plan .score strong{font-size:65px;letter-spacing:-3.5px;font-weight:735;line-height:1.1}
.plan .score small{font-size:25px;letter-spacing:-.65px;color:#4c4d57}
.plan .band{height:24px;background:#e3e4e9;overflow:hidden;border-radius:5px}
.plan .band i{display:block;height:100%;background:linear-gradient(95deg,#7945f8,#436aff 38%,#fc8946 76%,#fc4880)}
.plan .split{display:flex;justify-content:space-between;margin-top:20px;font-size:22px;color:#52525c}
.plan .split b{font-weight:630;color:#1c1c23}.plan .explain{margin:57px 0 22px}
.plan .explain h2{font-size:36px}.plan .explain p{margin-top:10px;color:#53535f;font-size:22px}
.plan .check{display:grid;grid-template-columns:1.05fr repeat(4,1fr);align-items:center;min-height:70px;
column-gap:12px;text-align:right;border-top:1px solid #d9d9de;font-size:25px;letter-spacing:-.6px}
.plan .check div:first-child{text-align:left;font-weight:620}.plan .check.head{color:#545461;font-size:21px;
min-height:61px;letter-spacing:-.35px}.plan .check.head div:first-child{font-weight:500}
.plan .check div:nth-child(2){font-weight:650}.plan .check.head div:nth-child(2){font-weight:500}
.plan footer{margin-top:5px;font-size:19px}
"""


def overlap(rows):
    """Cross-tabulate passes. Neither grader is a subset of the other."""
    counts = [[0, 0], [0, 0]]
    for row in rows:
        counts[row['outcome'] == 'correct'][row['strict']] += 1
    return dict(both=counts[1][1], original_only=counts[1][0], constraints_only=counts[0][1], neither=counts[0][0])


def read(folder=trial.DATA):
    engine = archive._sealed(folder / 'engine.json')
    require(engine['id'] == ENGINE and engine['version'] == '0.17.0', 'Expected the published planning engine')
    plan = archive._sealed(folder / 'planning.json')
    require(plan['id'] == trial.PLAN, 'Unexpected question split')
    journal = archive._sealed(folder / 'planning-local.json')
    rows = journal['records']
    rebuilt = trial.build(plan, engine, rows)
    require(panel_data.canonical(rebuilt) == panel_data.canonical(journal), 'Different summary or experiment')
    summary, cross = rebuilt['summary'], {}
    for suite in split.SETS:
        counts = summary[suite]['all']
        c = cross[suite] = overlap(row for row in rows if row['suite'] == suite)
        require(sum(c.values()) == counts['total'] and c['both'] + c['original_only'] == counts['outcomes']['correct']
                and c['both'] + c['constraints_only'] == counts['strict'], 'Inconsistent grader totals')
    return dict(id=journal['id'], engine=ENGINE, version=engine['version'], plan=plan['id'],
                summary=summary, cross=cross, total=len(rows))


def sample(counts):
    return f"{counts['outcomes']['correct']}/{counts['total']}"


def document(view):
    icon = embedded(STATIC / 'rivet.svg', 'image/svg+xml')
    groups, rows = [], []
    for suite, name in LABELS.items():
        summary = view['summary'][suite]
        a, b = (summary['groups'][r] for r in trial.ROUNDS)
        counts = summary['all']
        score = 100 * counts['outcomes']['correct'] / counts['total']
        groups.append(f'''<article><h2>{name}</h2><div class="scope">{NAMES[suite]}</div>
            <div class="score"><strong>{num(score)}%</strong><small>{sample(counts)}</small></div>
            <div class="band"><i style="width:{score:.6f}%"></i></div>
            <div class="split"><span>Группа 1</span><b>{sample(a)}</b></div>
            <div class="split"><span>Группа 2</span><b>{sample(b)}</b></div></article>''')
        c = view['cross'][suite]
        cells = [name, c['both'], c['original_only'], c['constraints_only'], c['neither']]
        rows.append('<div class="check">' + ''.join(f'<div>{v}</div>' for v in cells) + '</div>')
    n = f"{view['total']:,}".replace(',', ' ')
    return f'''<!doctype html><html lang="ru"><meta charset="utf-8"><style>{typefaces()}{panel_chart.STYLE}{STYLE}</style>
    <main class="plan"><header><div class="brand"><img src="{icon}" alt="">Rivet <small>v{view['version']}</small></div>
    <div class="lead"><b>Natural Plan</b><span>Без примеров решения</span><div class="stamp">0 вызовов API</div></div></header>
    <div class="line"><h1><span>{n} задач</span> без модели</h1><p>Зачёт по исходным правилам Natural Plan</p></div>
    <section class="groups">{''.join(groups)}</section>
    <section class="explain"><h2>Где оценки совпали</h2><p>Вторая проверка сверяет план с условиями задачи.
    Для календарей и поездок допустимы разные решения.</p></section>
    <div class="check head"><div>Зачёт</div><div>Обе проверки</div><div>Только исходная</div>
    <div>Только вторая</div><div>Ни одна</div></div>{''.join(rows)}
    <footer><span>Группы не пересекаются. Задача без ответа получает ноль по обоим критериям.</span>
    <code>Журнал {view['id'][:12]}</code></footer></main></html>'''


def size_label(suite, key):
    if suite == split.SETS[0]:
        days, people = key[:-1].split('d-')
        return f'{days} × {people}'
    return key[:-1]


def _row(title, counts):
    o = counts['outcomes']
    return [title, counts['total'], o['correct'], num(100*o['correct']/counts['total'], 2) + '%',
            counts['strict'], o['incorrect'], o['needs_model'], o['error']]


def markdown(view):
    summary = view['summary']
    total = view['total']
    passed = sum(v['all']['outcomes']['correct'] for v in summary.values())
    feasible = sum(v['all']['strict'] for v in summary.values())
    alternatives = [view['cross'][s]['constraints_only'] for s in split.SETS]
    cols = ['Задач', 'Зачтено', 'Доля', 'По условиям', 'Не зачтено', 'Нужна модель', 'Сбой']
    lines = ['# Natural Plan без вызовов модели', '',
             f'Исходная программа Natural Plan засчитала **{passed} из {total} ответов Rivet 0.17.0 '
             f'({num(100*passed/total, 2)}%)**. Проверку ограничений прошли {feasible} из {total}. '
             'В общей доле каждый вопрос имеет одинаковый вес. Основные результаты по трём видам задач приведены отдельно.', '',
             'На входе был только текст вопроса без примеров. В таблице «Зачтено» и «Доля» показывают результат '
             'оригинальной программы Natural Plan. Доля рассчитана от всех задач в строке.', '',
             '![Результаты по трём видам задач и двум непересекающимся группам, совпадение оценок двух проверок.]'
             '(images/natural-plan.png)', '']
    lines.extend(_grid(['Набор', *cols], [_row(NAMES[s], summary[s]['all']) for s in split.SETS]))
    lines += ['', '«Не зачтено» означает, что ответ получен, но исходный оценщик его отверг. '
              'Запрос к модели и сбой учитываются отдельно и дают ноль. '
              'Столбец «По условиям» показывает число ответов, которые прошли вторую проверку. '
              'У одного ответа может быть два зачёта, один или ни одного.', '',
              '## Как различаются оценки', '',
              'Для календаря исходная программа сравнивает день и время с эталоном. Для поездки важны порядок '
              'городов и длительность пребывания. Вторая программа принимает и другие расписания, '
              'если они удовлетворяют всем проверяемым условиям. Для встреч обе программы сверяют число встреч '
              'с эталонным. Вторая дополнительно проверяет каждое перемещение, ожидание и встречу до конца ответа.', '']
    lines.extend(_grid(['Набор', 'Обе проверки', 'Только исходная', 'Только по условиям', 'Ни одна'],
                       ([NAMES[s], *(view['cross'][s][k] for k in ('both', 'original_only', 'constraints_only', 'neither'))]
                        for s in split.SETS)))
    if not alternatives[1] and not any(c['original_only'] for c in view['cross'].values()) and sum(alternatives):
        lines += ['', f'Все {sum(alternatives)} расхождения разобрали после подсчёта баллов. '
                  f'В {alternatives[0]} задачах на календари и {alternatives[2]} на поездки ответ Rivet отличался '
                  'от эталонного. В каждом случае проверку ограничений прошли оба варианта. '
                  'Исходные оценки остались без изменений.']
    lines += ['', 'Дополнительная проверка рассчитана на формат ответа Rivet. '
              'В сравнении пяти клиентов используется только исходная программа. '
              'Данные того опыта собираются на других вопросах с общими инструкциями по формату.', '',
              '## Две группы', '',
              'В каждой группе одинаковое число вопросов каждого размера. Вопросы разные, шаблоны общие.', '']
    lines.extend(_grid(['Набор', 'Первая группа', 'Вторая группа', 'Вместе'],
                       ([NAMES[s], *(sample(summary[s]['groups'][g]) for g in trial.ROUNDS), sample(summary[s]['all'])]
                        for s in split.SETS)))
    lines += ['', '## Размер задачи', '']
    for suite, label in zip(split.SETS, ('Дни × участники', 'Человек', 'Городов'), strict=True):
        lines += ['### ' + NAMES[suite], '']
        lines.extend(_grid([label, *cols], (_row(size_label(suite, k), summary[suite]['sizes'][k])
                                            for k in split.STRATA[suite])))
        lines.append('')
    lines += ['## Как проверить', '',
              'Разбиение опубликовано до разработки планировщика. Из 3 600 вопросов 180 выделили для разработки '
              'и ещё 180 оставили в резерве. [Код и оценщики](https://github.com/hristoforzxc/rivet/commit/' + COMMIT + ') '
              'зафиксированы до запуска на двух контрольных группах. '
              'Этот замер показывает работу специализированного планировщика на шаблонах Natural Plan. '
              'На других способах записи ограничений доля решений может отличаться.', '',
              '[Протокол, источник и лицензии](planning-protocol.md) · '
              '[Разбиение](../benchmarks/017/planning.json) · [Журнал](../benchmarks/017/planning-local.json) · '
              '[Контрольные суммы графика](images/natural-plan.json)', '',
              'Для пересчёта сводок и проверки графика достаточно Python 3.12. '
              'Команда ниже не обращается к сети.', '', '~~~powershell',
              f'py -3.12 -B -X utf8 -m tools.plan_report --expect {panel_data.digest(view)}', '~~~', '',
              'Для повторного решения в версии 0.17.0 [подготовьте данные и окружение](planning-protocol.md#как-повторить-без-ключа). '
              'Следующая команда заново решит и оценит задачи, затем сравнит каждый результат с опубликованным.', '',
              '~~~powershell', r'& $py -B -X utf8 -m tools.plan_trial check --data ..\plan-data', '~~~', '',
              'Чтобы перепроверить расхождения, выполните команду ниже. Она заново решает все задачи, '
              'сверяет журнал байт в байт и лишь затем проверяет эталонные варианты двумя способами.', '',
              '~~~powershell', r'& $py -B -X utf8 -m tools.plan_alternatives --data ..\plan-data', '~~~', '',
              'Для отрисовки нужны [Chrome и Playwright](reproduce.md#проверить-опубликованные-числа). '
              'Выполните `py -3.12 -B -X utf8 -m tools.plan_report --render`.']
    return '\n'.join(lines) + '\n'


def publish(view, docs, *, render=False):
    assets = docs / 'images'
    page, meta = docs / (IMAGE + '.md'), assets / (IMAGE + '.json')
    html, body = document(view), markdown(view).encode()
    if render:
        panel_chart.capture({IMAGE: html}, assets)
    expected = archive.source(view, html, (assets / (IMAGE + '.png')).read_bytes())
    if render:
        meta.write_bytes(expected)
        page.write_bytes(body)
    require(meta.read_bytes() == expected, 'Stale Natural Plan figure or metadata')
    require(page.read_bytes() == body, 'Stale Natural Plan report')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, default=trial.DATA.parents[1])
    p.add_argument('--expect', help='Independently recorded SHA-256 of the verified results')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--render', action='store_true')
    mode.add_argument('--json', action='store_true')
    opts = p.parse_args(argv)
    view = read(opts.repo / 'benchmarks/017')
    digest = panel_data.digest(view)
    require(opts.expect is None or digest == opts.expect, 'Unexpected Natural Plan digest')
    if opts.json:
        print(panel_data.canonical(view).decode())
        return
    publish(view, opts.repo / 'docs', render=opts.render)
    print(digest)


if __name__ == '__main__':
    main()
