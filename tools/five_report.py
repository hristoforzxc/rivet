"""Reproduce the cross-benchmark report and verify its chart without a network or API key."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from . import five_chart as chart, five_protocol as protocol, five_results as results
from .panel_chart import capture
from .panel_data import CLIENTS, canonical, digest
from .panel_docs import _grid, num, span
from .scorecard import require


def _fraction(row):
    return f"{row['correct']}/{row['matched']}" if row['matched'] else '—'


def _rates(view):
    for key, group in view['suites'].items():
        yield [protocol.NAMES[key], group['version'], f"{group['matched']}/{group['planned']}",
               *(_fraction(group['clients'][name]) for name in CLIENTS)]
    yield ['Всего', '', f"{view['matched']}/{view['planned']}", *(_fraction(view['results'][c]['pooled']) for c in CLIENTS)]


def _averages(view):
    for name, label in CLIENTS.items():
        r = view['results'][name]
        mean, full = r['macro'], r['pooled']
        yield [label, num(mean['accuracy'], 2), num(mean['mean_usd'], 5), num(mean['mean_seconds'], 2),
               num(full['median_seconds'], 2), num(full['per_solution'], 5)]


def _attempts(view):
    for name, label in CLIENTS.items():
        r = view['results'][name]['pooled']
        yield [label, r['local'], r['local_correct'], r['calls'], r['missing_usage'], r['timeouts'], num(r['usd'], 5)]


def _pairs(view):
    for name, r in view['contrasts'].items():
        yield [CLIENTS[name], r['wins'], r['ties'], r['losses'], num(r['delta'], 2, delta=True),
               span(r['interval95']), num(r['exact_p'], 6), num(r['holm_p'], 6)]


def _comparisons(view):
    for name, r in view['contrasts'].items():
        yield [CLIENTS[name], *(num(r['ratio'][metric], 3) for metric in
                                ('accuracy', 'mean_usd', 'mean_seconds', 'per_solution'))]


def _sensitivity(view):
    for suite, label in protocol.NAMES.items():
        yield [label, *(num(r['omitting'][suite], 2, delta=True) for r in view['contrasts'].values())]


def _runs(view):
    labels = dict(field='BBEH', logic='ZebraLogic', trace='Два набора Python', plan='Natural Plan')
    for name, r in view['studies'].items():
        label = labels[name]
        if r['manifest']:
            version = protocol.TRIALS[name][0].split('/')[0]
            label = f'[{label}](../benchmarks/{version}/{name}/)'
        yield [label, r['attempts'], r['infra'], f"{r['scored']}/{r['planned']}",
               num(r['cost_units']/4e6, 5) if r['manifest'] else '—', r['manifest'] or '—']


def _coverage(view):
    if view['complete']:
        return []
    rows = []
    for c, label in CLIENTS.items():
        r = view['results'][c]
        row = r['pooled']
        rows.append([label, f"{row['observed']}/{view['planned']}", row['observed_correct'], span(r['macro']['bounds'])])
    return ['', '## Как могут повлиять пропуски', '',
            'Для каждого участника взяли все его оценки, даже если у другого участника результат отсутствует. '
            'Левая граница соответствует нулю за каждый пропущенный вопрос, правая — единице. '
            'Это границы среднего на полной выборке, без предположений о причинах пропуска.', '',
            *_grid(['Харнесс', 'Оценок', 'Решений', 'Возможное среднее, %'], rows), '',
            'До получения всех оценок не приводим статистические тесты и доверительные интервалы.']


def _lede(view):
    scores = {c: r['macro']['accuracy'] for c, r in view['results'].items()}
    if any(v is None for v in scores.values()):
        return 'В части наборов ещё нет общих вопросов. Среднее по пяти наборам пока рассчитать нельзя.'
    leader = max(scores.values())
    best = ', '.join(CLIENTS[c] for c, v in scores.items() if v == leader)
    scope = 'На полных данных' if view['complete'] else 'По доступным общим вопросам'
    return (f"{scope} наибольшая средняя доля решений у {best} — **{num(leader, 2)}%**. "
            f"Разница между Rivet и FreeHand составила **{num(view['contrasts']['freehand']['delta'], 2, delta=True)} п. п.**")


def markdown(view):
    end = datetime.fromisoformat(view['end']).strftime('%d.%m.%Y, %H:%M UTC')
    versions = ', '.join(f'{CLIENTS[c]} {view["versions"][c]}' for c in list(CLIENTS)[1:])
    mode = '' if view['complete'] else ' --partial'
    study_total = sum(s['scored'] for s in view['studies'].values())
    lines = ['# Пять харнессов на пяти наборах', '',
             f"**{chart.scope(view)}** · {study_total} оценок из {view['planned'] * len(CLIENTS)} · {end}", '',
             _lede(view), '',
             '![Доля решений, средние расходы и время на задачу у пяти харнессов. Ниже приведены результаты '
             'каждого набора и версии клиентов.](images/five.png)', '',
             f"У каждого участника было до пяти обращений к `{view['model']}` и 180 секунд на вопрос. "
             'Все могли ответить без модели. Версии Rivet указаны в таблице. Остальные участники использовали '
             f'одни и те же версии во всех опытах — {versions}.', '',
             '## Сколько задач решено', '',
             'В столбце «Общих» указано, сколько из запланированных вопросов получили оценку всех пяти харнессов. '
             'В столбцах участников — число решений среди общих вопросов.', '',
             *_grid(['Набор', 'Rivet, версия', 'Общих', *CLIENTS.values()], _rates(view)), '',
             '## Доля решений, стоимость и время', '',
             'Три первых показателя рассчитываем сначала по вопросам внутри набора, затем усредняем по наборам '
             'с одинаковым весом в 20%. Медиану берём по всем общим вопросам. Для цены решения делим расходы '
             'на все общие задачи, включая ошибки, на число верных ответов. Прочерк означает отсутствие данных '
             'или нулевой знаменатель.', '',
             *_grid(['Харнесс', 'Решено, %', 'USD за задачу', 'Среднее, с', 'Медиана, с', 'USD за решение'],
                    _averages(view)), '',
             'В таблице ниже учтены только зачётные попытки на общих вопросах. «Локально» означает, что клиент '
             'вернул ответ без вызова модели. Сбои до получения ответа в этот столбец не входят.', '',
             *_grid(['Харнесс', 'Локально', 'Из них верно', 'Вызовы', 'Без данных о токенах', 'Тайм-ауты', 'Всего, USD'],
                    _attempts(view)), '',
             'Оценка по известным токенам может занижать расходы. Она не включает стоимость работы компьютера '
             'и может отличаться от списаний провайдера.', '',
             '## Rivet в паре с каждым участником', '',
             'Rivet побеждает, когда решает задачу, с которой соперник не справился. В обратном случае он проигрывает. '
             'В ничьи входят и две ошибки. Разница средних выражена в процентных пунктах.', '',
             *_grid(['Соперник', 'Победы', 'Ничьи', 'Поражения', 'Разница', 'Интервал 95%', 'p', 'p по Холму'],
                    _pairs(view)), '']
    if view['complete']:
        lines += ['Интервал построен по 10 000 повторных выборок пар внутри наборов. Он показывает чувствительность '
                  'к составу вопросов. Каждую пару оценивали один раз. Для четырёх двусторонних перестановочных '
                  'тестов приводим исходные значения p и значения после поправки Холма.', '']
    lines += ['В первом столбце с отношениями делим долю решений Rivet на долю соперника. В остальных делим показатель '
              'соперника на показатель Rivet. Значения выше единицы говорят в пользу Rivet. Все отношения рассчитаны '
              'до округления.', '',
              *_grid(['Соперник', 'Доля решений', 'Цена задачи', 'Среднее время', 'Цена решения'], _comparisons(view)), '',
              '## Если убрать один набор', '',
              'Каждая строка показывает разницу между Rivet и соперником на четырёх оставшихся наборах, в процентных '
              'пунктах. Первая строка исключает BBEH, результат которого был известен при составлении сводки.', '',
              *_grid(['Без набора', *list(CLIENTS.values())[1:]], _sensitivity(view)), *_coverage(view), '',
              '## Что можно заключить', '',
              'Сравнение охватывает логику, вычисление результатов Python и планирование. Наборы подобрали после '
              'первого сравнения на BBEH и локальных замеров Rivet. Выборки Python пересекаются с локальным опытом. '
              'Проверка носит исследовательский характер. По ней нельзя судить о месте в рейтинге Terminal-Bench '
              'или качестве работы с произвольным репозиторием. [Отдельное сравнение на восьми наборах](../BENCHMARKS.md).', '',
              '## Источники и пересчёт', '',
              f"В журнале учтены повторы после инфраструктурных сбоев. Общие расчётные расходы — **{num(view['cost_usd'], 5)} USD**.", '',
              *_grid(['Журнал', 'Попытки', 'Сбои', 'Оценок', 'USD', 'SHA-256 манифеста'], _runs(view)), '',
              '[Правила сравнения](five-protocol.md) · [Контрольные суммы графика и отчёта](images/five.json) · '
              '[Сводные данные](../benchmarks/five.json)', '',
              'Из корня репозитория выполните команду с Python 3.12. Проверка не обращается к сети. '
              'Для вывода полных данных передайте --json. Для новой отрисовки нужны Playwright и Chrome.', '',
              '~~~powershell', f'py -3.12 -B -X utf8 -m tools.five_report{mode} --expect {digest(view)}', '~~~']
    return '\n'.join(lines) + '\n'


def publish(root, view, *, render=False):
    raw = canonical(view) + b'\n'
    text = markdown(view).encode()
    html = chart.document(view)
    dest = root / 'docs/images'
    data = root / 'benchmarks/five.json'
    report = root / 'docs/five.md'
    meta = dest / 'five.json'
    if render:
        capture({'five': html}, dest)
    record = chart.provenance(view, html, text, (dest / 'five.png').read_bytes())
    if render:
        data.write_bytes(raw)
        report.write_bytes(text)
        meta.write_bytes(record)
    require(data.read_bytes() == raw, 'Stale metrics')
    require(report.read_bytes() == text, 'Stale Markdown report')
    require(meta.read_bytes() == record, 'Stale figure or metadata')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=protocol.ROOT)
    parser.add_argument('--expect', help='Require this independent SHA-256 of the results')
    parser.add_argument('--partial', action='store_true', help='Allow incomplete, visibly marked input')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--json', action='store_true', help='Recompute results without consulting derived files')
    mode.add_argument('--render', action='store_true', help='Refresh figure, metrics, text and checksums')
    args = parser.parse_args(argv)
    view = results.read(args.repo, partial=args.partial, expected=args.expect)
    if args.json:
        print(canonical(view).decode())
        return
    publish(args.repo, view, render=args.render)
    print(chart.scope(view), digest(view))


if __name__ == '__main__':
    main()
