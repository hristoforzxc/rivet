"""Derive a publication graphic and an accessible report from the two verified Python releases."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import local_report as archive, panel_chart, panel_data, trace_trial as trial
from .panel_docs import _grid, num
from .render_scorecard import STATIC, embedded, typefaces
from .scorecard import require

IMAGE = 'python-output'
TITLES = {'crux': 'CRUXEval-O', 'execution': 'LiveCodeBench Execution v2'}
LABELS = dict(correct='Верно', incorrect='Неверно', needs_model='Нужна модель', error='Сбой')
STYLE = """
.trace .heading{display:flex;align-items:baseline;justify-content:space-between;margin:51px 0 21px}
.trace .heading h1{font-size:52px}.trace .heading p{font-size:25px;color:#55555f}
.trace .legend,.trace .legend span,.trace .counts-row,.trace .counts-row span{display:flex;align-items:center}
.trace .legend{gap:39px;font-size:21px;margin:27px 0 32px}.trace .legend span,.trace .counts-row span{gap:10px}
.trace .legend small{margin-left:auto;color:#565660;font-size:20px}
.trace i{display:block;height:14px;width:14px;border-radius:3px}
.trace .correct{background:#4364eb}.trace .incorrect{background:#ef582f;border-radius:50%}
.trace .needs_model{background:#d5d6de}.trace .error{background:#171720;border-radius:0}
.trace .result{border-top:1px solid #c5c5cd;padding:27px 0 30px}
.trace h2{font-size:38px;letter-spacing:-1.55px}.trace .line{align-items:baseline}
.trace .score{font-size:29px;font-weight:560;letter-spacing:-.9px}
.trace .score strong{font-size:43px;color:#344fd4;letter-spacing:-1.8px;margin-left:28px}
.trace .sequence{margin:21px 0 18px;display:grid;grid-template-columns:repeat(80,14px);gap:3px;
justify-content:space-between}.trace .counts-row{gap:34px;font-size:21px;letter-spacing:-.45px}
.trace .counts-row small{margin-left:auto;color:#4d4d58;font-size:20px}
.trace footer{font-size:19px;margin-top:0}.trace footer code{font-size:17px}
"""


def read(folder=trial.DATA):
    engine = archive._sealed(folder / 'engine.json')
    result = archive._sealed(folder / 'trace-local.json')
    require(engine['version'] == '0.16.0' and engine['split_sha256'] == trial.evaluation.LOCKED_SPLIT,
            'Expected the registered 0.16 engine')
    summary = trial.validate(result, engine)
    marks = {key: [] for key in TITLES}
    for row in result['records']:
        marks[row['stratum']].append(row['outcome'])
    require(all(trial.count(values) == summary['summary'][key]['all'] for key, values in marks.items()),
            'Chart does not reproduce the Python results')
    return dict(**summary, marks=marks)


def ratio(group):
    return f'{group["outcomes"]["correct"]} из {group["total"]}'


def percent(group):
    return num(group['outcomes']['correct'] * 100 / group['total'], 2) + '%'


def document(view):
    logo = embedded(STATIC / 'rivet.svg', 'image/svg+xml')
    legend = ''.join(f'<span><i class="{key}"></i>{name}</span>' for key, name in LABELS.items())
    sections = []
    for key, name in TITLES.items():
        row = view['summary'][key]
        all_rows, distinct = row['all'], row['distinct']
        dots = ''.join(f'<i class="{k}"></i>' for k in view['marks'][key])
        counts = ''.join(f'<span><i class="{k}"></i>{label} · {all_rows["outcomes"][k]}</span>'
                         for k, label in LABELS.items())
        note = 'Все условия уникальны' if all_rows['total'] == distinct['total'] else (
            f'Без повторов · {ratio(distinct)} ({percent(distinct)})')
        sections.append(f'''<section class="result"><div class="line"><h2>{name}</h2>
            <div class="score">{ratio(all_rows)}<strong>{percent(all_rows)}</strong></div></div>
            <div class="sequence">{dots}</div><div class="counts-row">{counts}<small>{note}</small></div></section>''')
    return f'''<!doctype html><html lang="ru"><meta charset="utf-8"><style>{typefaces()}{panel_chart.STYLE}{STYLE}</style>
    <main class="trace"><header><div class="brand"><img src="{logo}" alt="">Rivet <small>v{view['version']}</small></div>
    <div class="lead"><b>Python</b><span>Локальный режим</span><span class="stamp">0 вызовов API</span></div></header>
    <div class="heading"><h1>Что вернёт функция?</h1><p>Проверяем и значение, и тип ответа</p></div>
    <div class="legend">{legend}<small>Одна отметка — один вызов функции</small></div>{''.join(sections)}
    <footer><span>По 80 задач в строке в исходном порядке. В расчёт вошли все 1 279 задач.</span>
    <code>Журнал {view['id'][:12]}</code></footer></main></html>'''


def markdown(view):
    groups = view['summary']
    a, b = (groups[key]['all'] for key in TITLES)
    lines = ['# Что вернёт функция на Python?', '',
             f'Rivet {view["version"]} верно определил результат **{ratio(a)}** вызовов в CRUXEval-O '
             f'и **{ratio(b)}** в LiveCodeBench Execution v2. Модель была отключена. '
             'Если вопрос требовал обращения к ней, он оставался в знаменателе и получал ноль.', '',
             f'![CRUXEval-O — {percent(a)} верных ответов. LiveCodeBench Execution v2 — {percent(b)}.]'
             '(images/python-output.png)', '',
             'Проверка измеряет предсказание результата готовой функции. В задаче на написание кода из '
             '[LiveCodeBench v6](coding-eval.md) требуется создать решение и пройти тесты.', '']
    rows = []
    for key, name in TITLES.items():
        for title, part in (('все', 'all'), ('без повторов', 'distinct')):
            row = groups[key][part]
            rows.append([f'{name}, {title}', row['total'], *(row['outcomes'][k] for k in LABELS), percent(row)])
    lines.extend(_grid(['Набор', 'Задач', *LABELS.values(), 'Доля верных'], rows))
    lines += ['', 'В LiveCodeBench Execution v2 одно условие встречается дважды. Основной результат учитывает '
              'обе записи. В дополнительной строке учтено только первое вхождение. Два выпуска оцениваются отдельно.', '',
              '## Методика', '',
              'До разработки вычислителя мы [зафиксировали](../benchmarks/016/trace-plan.json) все условия, '
              'формат запроса, порядок и критерий зачёта. Использованы полные выпуски '
              '[CRUXEval](https://huggingface.co/datasets/cruxeval-org/cruxeval) и '
              '[LiveCodeBench Execution v2](https://huggingface.co/datasets/livecodebench/execution-v2). '
              'Это собственная проверка Rivet на открытых задачах. В ней нет результатов других клиентов.', '',
              'Вопрос содержит определение функции, один вызов и просьбу вернуть литерал Python. '
              'Режим `--local-first` разбирает синтаксическое дерево и вычисляет результат в пределах лимитов '
              'на шаги, глубину и размер данных. Исходный код из вопроса не передаётся на исполнение интерпретатору. '
              'Для неподдерживаемых операций, неоднозначного порядка элементов и превышения лимитов нужен вызов модели.', '',
              'Оценщик разбирает ответ и эталон как литералы. Он различает `False`, `0` и `0.0` на любой глубине. '
              'Порядок важен в списках и кортежах. Словари и множества сравниваются без учёта порядка. '
              'Ошибки разбора и недопустимые эталоны получают ноль. [Код оценщика](../tools/trace_protocol.py) · '
              '[Исходы по задачам](../benchmarks/016/trace-local.json) · [Состав сборки](../benchmarks/016/engine.json)', '',
              '## Как проверить', '',
              'Первая команда проверит журнал, числа, Markdown и контрольные суммы изображения без сети. '
              'Для повтора на исходных данных потребуется DuckDB. Команда `fetch` загрузит закреплённые ревизии '
              'и проверит их размер и SHA-256. Команда `check` сравнит результат каждой задачи с журналом.', '',
              '~~~powershell', f'py -3.12 -B -X utf8 -m tools.trace_report --expect {panel_data.digest(view)}',
              'py -3.12 -m pip install duckdb==2.0.1', '$data = "../rivet-python-data"',
              'py -3.12 -B -X utf8 -m tools.trace_protocol fetch --data $data',
              'py -3.12 -B -X utf8 -m tools.trace_protocol check --data $data',
              "foreach ($seed in '127', '2903') {", '    $env:PYTHONHASHSEED = $seed',
              '    py -3.12 -B -X utf8 -m tools.trace_trial check --data $data',
              '    if ($LASTEXITCODE) { throw "Replay failed" }', '}', 'Remove-Item Env:PYTHONHASHSEED', '~~~', '',
              'Для отрисовки нужны [Chrome и Playwright](reproduce.md#проверить-опубликованные-числа). '
              'Выполните `py -3.12 -B -X utf8 -m tools.trace_report --render`. '
              '[Контрольные суммы графика](images/python-output.json)']
    return '\n'.join(lines) + '\n'


def publish(view, docs, *, render=False):
    assets = docs / 'images'
    html = document(view)
    page = docs / (IMAGE + '.md')
    meta = assets / (IMAGE + '.json')
    body = markdown(view).encode()
    if render:
        panel_chart.capture({IMAGE: html}, assets)
    expected = archive.source(view, html, (assets / (IMAGE + '.png')).read_bytes())
    if render:
        meta.write_bytes(expected)
        page.write_bytes(body)
    require(meta.read_bytes() == expected, 'Stale graph or metadata')
    require(page.read_bytes() == body, 'Stale Markdown report')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, default=trial.DATA.parents[1])
    p.add_argument('--expect', help='Independently recorded SHA-256 of the verified results')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--render', action='store_true')
    mode.add_argument('--json', action='store_true')
    opts = p.parse_args(argv)
    view = read(opts.repo / 'benchmarks/016')
    digest = panel_data.digest(view)
    require(opts.expect is None or digest == opts.expect, 'Unexpected Python digest')
    if opts.json:
        print(panel_data.canonical(view).decode())
        return
    publish(view, opts.repo / 'docs', render=opts.render)
    print(digest)


if __name__ == '__main__':
    main()
