"""Verify all 284 issue pairs and regenerate the 0.18 file retrieval comparison."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import placement_chart as chart, placement_results as results
from .five_chart import png_size
from .panel_chart import capture
from .panel_data import canonical, digest
from .panel_docs import _grid, num, span
from .placement_data import ROOT, sha
from .scorecard import require

FROZEN = '7ee7b35930e1f4cc6edf7b2609cc05f631d77769'
GITHUB = 'https://github.com/hristoforzxc/rivet/commit/'
VERSIONS = {'base': '0.17.0', 'candidate': '0.18.0'}


def _fraction(count, n):
    return f'{count}/{n} · {num(100 * count / n)}%'


def _metrics(held):
    for key, label in chart.NAMES.items():
        for kind, version in VERSIONS.items():
            r = held[key][kind]
            yield [label, f'[{version}](../benchmarks/018/{key}-{kind}.json)',
                   *[_fraction(r[k], r['total']) for k in ('hit1', 'hit3', 'hit5', 'all5')], num(r['mrr'], 4),
                   r['empty'], r['errors']]


def _pairs(held):
    for key, label in chart.NAMES.items():
        r = held[key]
        yield [label, r['wins'], r['losses'], r['both'], r['neither'], num(r['delta'], 2, delta=True),
               num(r['p'], 6), num(r['holm_p'], 6), 'да' if r['passed'] else 'нет']


def _projects(group):
    for name, r in group['projects'].items():
        yield [name, r['n'], r['base']['hit5'], r['candidate']['hit5'],
               num(r['delta'], 2, delta=True), r['wins'], r['losses']]


def _intro(held):
    for key, label in chart.NAMES.items():
        row = held[key]
        old, new = row['base'], row['candidate']
        yield (f"- **{label}** · Rivet 0.18 нашёл нужный файл в первой пятёрке в {new['hit5']} случаях "
               f"из {row['n']}, версия 0.17 — в {old['hit5']}. Число попаданий на первом месте "
               f"изменилось с {old['hit1']} до {new['hit1']}.")


def markdown(view):
    held = view['held']
    decision = ('Обе группы прошли заранее заданную проверку.' if view['confirmed'] else
                'Условие подтверждения для двух групп не выполнено.')
    lines = [
        '# Поиск файлов в Rivet 0.18', '',
        'Для каждой задачи брали описание проблемы и прежнюю версию проекта. Сравнивали первые пять подсказок '
        'Rivet с файлами, которые разработчик впоследствии изменил. Модель не вызывали. Проверяющая программа '
        'читала патчи после того, как Rivet выдал подсказки для всей группы.', '',
        *_intro(held), '',
        f'**{decision}** По [протоколу](placement-protocol.md) в каждой группе нужны прирост минимум в десять '
        'процентных пунктов по попаданиям в пятёрку и скорректированное p ниже 0,05. '
        'Первое место и тройка — дополнительные показатели.', '',
        '![Доли попаданий на первом месте, в тройке и в пятёрке для двух версий Rivet.](images/placement.png)', '',
        '## Результаты на отложенных задачах', '',
        'Для первых трёх показателей достаточно одного нужного файла. В столбце «Все цели» требуется найти '
        'все исходные файлы исправления. MRR@5 учитывает место первого совпадения. За промах начисляется ноль. '
        'Пустые списки и ошибки входят в число задач.', '',
        *_grid(['Источник', 'Rivet', 'Первое место', 'Тройка', 'Пятёрка', 'Все цели', 'MRR@5', 'Пусто', 'Ошибки'],
               _metrics(held)), '',
        '## Что изменилось на одних и тех же задачах', '',
        'Первые четыре столбца с числами делят задачи по попаданиям в пятёрку. Разница долей равна числу '
        'новых попаданий за вычетом потерянных, делённому на размер группы. Для p использован двусторонний '
        'точный критерий Мак-Немара с поправкой Холма на две проверки.', '',
        *_grid(['Источник', 'Только 0.18', 'Только 0.17', 'Обе', 'Ни одна', 'Δ, п. п.', 'p', 'p по Холму', 'Порог пройден'],
               _pairs(held)), '',
        '## Попадания в пятёрку по проектам', '',
        'Задачи внутри проекта могут быть связаны. Для оценки зависимости от состава проектов дополнительно '
        'показаны среднее изменений по проектам с равными весами и диапазон изменений при исключении по одному '
        'проекту. В основном подсчёте равный вес имеют задачи. Диапазон исключений не является доверительным интервалом.', '',
    ]
    for key, name in chart.NAMES.items():
        group = held[key]
        loo = group['omitting_project'].values()
        lines.extend([f'### {name}', '',
                      *_grid(['Репозиторий', 'Задач', '0.17', '0.18', 'Δ, п. п.', 'Только 0.18', 'Только 0.17'],
                             _projects(group)), '',
                      f"Среднее по проектам — **{num(group['mean_project_delta'], 2, delta=True)} п. п.** "
                      f"При исключении одного проекта — **{span([min(loo), max(loo)])} п. п.**", ''])
    lines.extend([
        '## Ограничения', '',
        'Все проекты написаны преимущественно на Python. Два проекта встречаются в обеих проверочных группах. '
        'Состав групп и 73 отдельные задачи разработки опубликованы [до подбора алгоритма]('
        + GITHUB + 'f480275a4bf247bfd485758dbc7e95c1091cc86e). '
        f'[Код 0.18]({GITHUB}{FROZEN}) опубликован перед проверкой. Обе версии сравнивались только между собой.', '',
        'Разработчик мог исправить проблему и в другом месте. Близость к реальному патчу измеряет только '
        'качество начальных подсказок. Исправления не генерировались и тесты проектов не запускались. '
        'Эти доли не показывают процент решённых задач SWE-bench или Loc-Bench.', '',
        '## Пересчёт', '',
        '[Исходные записи](../benchmarks/018/) · [Сводка по задачам и проектам](../benchmarks/018/summary.json) · '
        '[Контрольные суммы графика и отчёта](images/placement.json)', '',
        'Для пересчёта из корня репозитория достаточно Python 3.12. Сеть, ключ и браузер не нужны.', '',
        '~~~powershell', f'py -3.12 -B -X utf8 -m tools.placement_report --expect {digest(view)}', '~~~', '',
        'Команда проверяет план, двенадцать вариантов на задачах разработки, повтор выбранной версии, '
        'одинаковый состав пар и производные файлы. Добавьте --json для вывода статистики или --render '
        'для перерисовки в Playwright и Chrome. С параметром --cache ../placement-sources программа заново '
        'читает исходные ревизии Git и цели из патчей. Как загрузить данные и повторить поиск с обеими версиями, '
        'описано в [протоколе](placement-protocol.md#повторение).'])
    return ('\n'.join(lines) + '\n').encode('utf8')


def publish(root, view, *, render=False):
    destination = root / 'docs/images'
    html = chart.document(view)
    if render:
        capture({'placement': html}, destination)
    png = (destination / 'placement.png').read_bytes()
    text = markdown(view)
    record = dict(protocol=view['protocol'], results=digest(view), html_sha256=sha(html.encode()),
                  png_sha256=sha(png), dimensions=png_size(png), markdown_sha256=sha(text))
    files = {root / 'benchmarks/018/summary.json': canonical(view) + b'\n',
             root / 'docs/placement.md': text, destination / 'placement.json': canonical(record) + b'\n'}
    for path, raw in files.items():
        if render:
            path.write_bytes(raw)
        require(path.read_bytes() == raw, f'Stale or inconsistent file {path.name}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo', type=Path, default=ROOT)
    ap.add_argument('--cache', type=Path, help='Recheck source revisions, paths and targets against local inputs')
    ap.add_argument('--expect', help='Check an independently recorded digest of the results')
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--json', action='store_true')
    mode.add_argument('--render', action='store_true')
    opts = ap.parse_args(argv)
    view = results.read(opts.repo / 'benchmarks/018', cache=opts.cache, expected=opts.expect)
    if opts.json:
        print(canonical(view).decode())
        return
    publish(opts.repo, view, render=opts.render)
    print(*_intro(view['held']), sep='\n')
    print('Confirmed', view['confirmed'], digest(view))


if __name__ == '__main__':
    main()
