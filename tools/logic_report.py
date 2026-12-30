"""Plot the entire grid sample from the sealed offline journal."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import local_report as archive, logic_split as split, logic_trial as trial, panel_chart, panel_data
from .panel_docs import _grid, num
from .render_scorecard import STATIC, embedded, typefaces
from .scorecard import require

IMAGE = 'zebralogic'
DIMENSIONS = range(2, 7)
LABELS = dict(correct='Верно', incorrect='Неверно', needs_model='Нужна модель', error='Сбой')
STYLE = """
.grids .line{margin:53px 0 19px;align-items:baseline}
.grids .line p{color:#51515b;font-size:26px;letter-spacing:-.6px}
.grids h1{font-size:52px}.grids h1 em{font-style:normal;color:#3453df}
.key,.key div{display:flex;align-items:center}.key{gap:34px;margin:32px 0 25px;font-size:21px}
.key div{gap:9px}.key span{margin-left:auto;color:#55555f}
.grids i{display:block;width:15px;height:15px;border-radius:3px}
.correct{background:#4063eb}.incorrect{background:#e15c30}.needs_model{background:#cfd0d6}
.error{background:repeating-linear-gradient(135deg,#292835 0 3px,#fff 3px 5px);border:1px solid #292835}
.sizes{display:grid;grid-template-columns:162px repeat(5,1fr);align-items:center;
text-align:center;border-bottom:1px solid #dcdce0;min-height:133px}
.sizes>div:first-child{text-align:left;font-size:25px;font-weight:635;letter-spacing:-.63px}
.sizes.head{min-height:60px;color:#55555f;border-top:1.5px solid #babac0;border-bottom:1px solid #cacacd}
.sizes.head div{font-size:21px;font-weight:550}.sizes:last-child{border-bottom:0}
.cell{display:flex;flex-direction:column;align-items:center;gap:10px;border-left:1px solid #eeeef0}
.cell b{font-size:24px;letter-spacing:-.55px;font-weight:675}.cell small{font-size:20px;font-weight:535;color:#61616a}
.marks{display:grid;grid-template-columns:repeat(10,15px);gap:4px}
.grids footer{margin-top:0;font-size:19px}.grids footer code{font-size:17px}
"""


def read(folder=trial.DATA):
    engine = archive._sealed(folder / 'engine.json')
    result = archive._sealed(folder / 'logic-local.json')
    require(engine['version'] == '0.16.0' and engine['split_sha256'] == trial.evaluation.LOCKED_SPLIT,
            'Expected the registered 0.16 engine')
    view = trial.validate(result, engine)
    marks = {k: [] for k in split.SIZES}
    for row in result['records']:
        marks[row['stratum']].append(row['outcome'])
    require(all(len(values) == 30 and trial.counts(values) == view['sizes'][k]
                for k, values in marks.items()), 'Wrong grid counts')
    return dict(**view, marks=marks)


def _label(n, few, many):
    return f'{n} {few if n < 5 else many}'


def document(view):
    counts = view['summary']['outcomes']
    total = view['summary']['total']
    legend = ''.join(f'<div><i class="{k}"></i>{name} · {counts[k]}</div>' for k, name in LABELS.items())
    cols = ''.join(f'<div>{_label(n, "признака", "признаков")}</div>' for n in DIMENSIONS)
    lines = []
    for n in DIMENSIONS:
        cells = [f'<div>{_label(n, "дома", "домов")}</div>']
        for m in DIMENSIONS:
            size = f'{n}*{m}'
            dots = ''.join(f'<i class="{k}"></i>' for k in view['marks'][size])
            solved = view['sizes'][size]['outcomes']['correct']
            cells.append(f'<div class="cell"><b>{solved}<small> / 30</small></b><div class="marks">{dots}</div></div>')
        lines.append(f'<div class="sizes">{"".join(cells)}</div>')
    logo = embedded(STATIC / 'rivet.svg', 'image/svg+xml')
    return f'''<!doctype html><html lang="ru"><meta charset="utf-8"><style>{typefaces()}{panel_chart.STYLE}{STYLE}</style>
    <main class="grids"><header><div class="brand"><img src="{logo}" alt="">Rivet <small>v{view['version']}</small></div>
    <div class="lead"><b>ZebraLogic</b><span>25 размеров таблиц</span><div class="stamp">offline</div></div></header>
    <div class="line"><h1>Без модели решено <em>{counts['correct']} из {total}</em></h1><p>Зачёт за всю таблицу целиком</p></div>
    <div class="key">{legend}<span>Одна отметка — одна таблица</span></div>
    <section><div class="sizes head"><div>Размер</div>{cols}</div>{''.join(lines)}</section>
    <footer><span>По 30 задач каждого размера. Порядок отметок совпадает с порядком в выборке.</span>
    <code>Журнал {view['id'][:12]}</code></footer></main></html>'''


def markdown(view):
    summary = view['summary']
    counts, total = summary['outcomes'], summary['total']
    lines = ['# ZebraLogic без вызовов модели', '',
             f'Rivet {view["version"]} верно заполнил **{counts["correct"]} из {total} таблиц** '
             f'({num(100 * counts["correct"] / total, 2)}%). Ошибочных таблиц — {counts["incorrect"]}. '
             f'Потребовалась бы модель в {counts["needs_model"]} случаях. Сбоев — {counts["error"]}.', '',
             '![Верные таблицы, ошибки и пропуски по каждому размеру задачи.](images/zebralogic.png)', '',
             'По условию в каждом доме свой набор признаков. Требуется восстановить значения всех признаков '
             'для каждого дома. Проверка сравнивает весь массив строк JSON с эталоном. Порядок строк и столбцов, '
             'регистр и написание значений должны совпасть. Достаточно одной неверной ячейки, чтобы потерять балл.', '',
             '## Результаты по размерам', '',
             'В каждой строке учтены все 30 задач. Число признаков не включает номер дома.', '']
    lines.extend(_grid(['Домов', 'Признаков', *LABELS.values()],
                       [[n, m, *(view['sizes'][f'{n}*{m}']['outcomes'][k] for k in LABELS)]
                        for n in DIMENSIONS for m in DIMENSIONS] + [['Всего', '', *(counts[k] for k in LABELS)]]))
    lines += ['', '## Условия опыта', '',
              'До разработки решателя [план](../benchmarks/016/logic-split.json) разделил 1 000 задач по идентификаторам. '
              'Для разработки выделены 100 вопросов. В этот замер вошли 750 других. Ещё 50 предназначены для '
              'сравнения клиентов, а 100 исключены. Первые 16 примеров из открытого предпросмотра не входят '
              'ни в одну из двух зачётных выборок.', '',
              'Условия и порядок вопросов сверены по двум выпускам одного набора. '
              'Тексты взяты из [ZebraLogicBench](https://huggingface.co/datasets/allenai/ZebraLogicBench), '
              'эталонные строки — из [ZebraLogic](https://huggingface.co/datasets/WildEval/ZebraLogic). '
              'К каждому вопросу добавлено одинаковое требование к формату. Это локальная адаптация режима grid_mode.', '',
              'Режим `--local-first` получает только текст задачи. [Решатель](../rivet/arrangements.py) переводит '
              'подсказки в ограничения, ищет однозначное решение и проверяет его по исходным условиям. '
              'Сеть и запуск внешних программ отключены. Попытка запросить модель даёт ноль баллов. '
              'Результат относится к этому формату логических таблиц. По нему нельзя сравнивать разные харнессы.', '',
              '## Как проверить', '',
              'Для пересчёта таблиц и проверки контрольных сумм достаточно Python 3.12. В каталоге версии 0.16.0 '
              'выполните команду ниже. Она проверяет состав выборки, порядок, разметку графика и файл PNG.', '',
              '```powershell', f'py -3.12 -B -X utf8 -m tools.logic_report --expect {panel_data.digest(view)}', '```', '',
              'Для повторного решения нужен DuckDB. Команда `fetch` загружает два файла Parquet по закреплённым '
              'ревизиям и сверяет длину и SHA-256. Последующие команды работают без сети и ключей API.', '',
              '```powershell', 'py -3.12 -m pip install duckdb==2.0.1', '$data = "../rivet-logic-data"',
              'py -3.12 -B -X utf8 -m tools.logic_split fetch --data $data',
              'py -3.12 -B -X utf8 -m tools.logic_split check --data $data',
              'py -3.12 -B -X utf8 -m tools.logic_trial check --data $data', '```', '',
              'Чтобы пересобрать график, установите [Chrome и Playwright](reproduce.md#проверить-опубликованные-числа) '
              'и выполните `py -3.12 -B -X utf8 -m tools.logic_report --render`.', '',
              '[Исходы всех задач](../benchmarks/016/logic-local.json) · [Сборка](../benchmarks/016/engine.json) · '
              '[Контрольные суммы](images/zebralogic.json) · [Программа проверки](../tools/logic_trial.py)']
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
    require(opts.expect is None or digest == opts.expect, 'Unexpected grid digest')
    if opts.json:
        print(panel_data.canonical(view).decode())
        return
    publish(view, opts.repo / 'docs', render=opts.render)
    print(digest)


if __name__ == '__main__':
    main()
