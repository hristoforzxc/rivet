"""Verify the two predeclared local runs and show the transition for each question."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from . import local_report as archive, local_trial as trial, panel_chart, panel_data
from .panel_docs import _grid, num
from .render_scorecard import STATIC, embedded, typefaces
from .scorecard import require


PLAN = '0d2b9ce049b9e7859540f27cf9cb619589cc27976c2edc435ac9cafe9a1989a2'
SIDES = ('baseline', 'candidate')
VERSIONS = ('0.15.0', '0.16.0')
TRANSITIONS = {(True, True): 'both', (False, True): 'gain', (True, False): 'loss', (False, False): 'neither'}
LABELS = dict(both='Обе версии', gain='Только 0.16', loss='Только 0.15', neither='Ни одна')
IMAGE = 'bbeh-changes'


def totals(counts):
    n = sum(counts.values())
    correct, incorrect = counts['correct'], counts['incorrect']
    attempted = correct + incorrect
    return dict(total=n, correct=correct, incorrect=incorrect, needs_model=counts['needs_model'],
                error=counts['error'], answered=attempted, solved_pct=100*correct/n,
                accuracy_pct=100*correct/attempted if attempted else None)


def summarize(plan, baseline, candidate):
    """Retain every pair in trial order, including requests for the model and internal errors."""
    study = trial.compare(plan, baseline, candidate)
    strata = {k: [] for k in plan['strata']}
    by_round = {}
    counts = {k: Counter() for k in SIDES}
    flows = Counter(dict.fromkeys(LABELS, 0))
    outcomes = {a: dict.fromkeys(trial.OUTCOMES, 0) for a in trial.OUTCOMES}
    for name in trial.ROUNDS:
        left, right = (run['runs'][name]['records'] for run in (baseline, candidate))
        for a, b in zip(left, right, strict=True):
            before, after = a['outcome'], b['outcome']
            event = TRANSITIONS[before == 'correct', after == 'correct']
            strata[a['stratum']].append(event)
            flows[event] += 1
            outcomes[before][after] += 1
        by_round[name] = {}
        for side, rows in zip(SIDES, (left, right), strict=True):
            c = Counter(r['outcome'] for r in rows)
            by_round[name][side] = totals(c)
            counts[side].update(c)
    require((flows['gain'], flows['loss'], flows['both'] + flows['neither']) ==
            (study['wins'], study['losses'], study['ties']), 'Transition totals disagree with the paired test')
    return dict(plan=plan['id'], total=study['total'], rounds=by_round, flows=dict(flows), outcomes=outcomes,
                delta_points=study['delta_points'], two_sided_p=study['two_sided_p'], strata=strata,
                metrics={k: totals(v) for k, v in counts.items()},
                logs={k: v['id'] for k, v in zip(SIDES, (baseline, candidate), strict=True)})


def read(data=trial.DATA):
    plan = archive._sealed(data/'protocol.json')
    require(plan['id'] == PLAN and plan['program'] == trial.evaluation._sha(Path(trial.__file__)),
            'Unexpected sample or trial program')
    engines = [archive._sealed(data.parent / folder / 'engine.json') for folder in ('015', '016')]
    runs = [archive._sealed(data/(side+'.json')) for side in SIDES]
    for run, lock, version in zip(runs, engines, VERSIONS, strict=True):
        require(run['engine'] == lock['id'] and run['version'] == lock['version'] == version and
                lock['kind'] == 'rivet-reasoning-engine' and lock['split_sha256'] == trial.evaluation.LOCKED_SPLIT,
                'Mismatched Rivet engine or version')
        require(set(run) == {'schema', 'kind', 'plan', 'engine', 'version', 'runs', 'id'} and
                all(set(g) == {'records', 'summary'} for g in run['runs'].values()), 'Unexpected run fields')
    return summarize(plan, *runs)


def _signed(value):
    return ('+' if value > 0 else '') + str(value).replace('-', '−')


def ordered(view):
    rows = []
    for key, events in view['strata'].items():
        n = events.count('both')
        before, after = n + events.count('loss'), n + events.count('gain')
        rows.append((key, before, after, after-before, events))
    return sorted(rows, key=lambda r: (-r[3], -r[2], r[0]))


STYLE = """
.changes h1{margin:48px 0 36px;font-size:53px;letter-spacing:-2.4px}
.overall{display:grid;grid-template-columns:200px 1fr 140px 160px;gap:22px;align-items:center;height:64px}
.overall b{font-size:26px;font-weight:630;letter-spacing:-.6px}.overall .bar{height:31px;background:#f0f0ee}
.overall .bar i{display:block;height:100%;background:#a6a7b0}.overall.now .bar i{background:linear-gradient(95deg,#7848fa,#436aff 40%,#fc8946 79%,#fc4880)}
.overall strong{text-align:right;font-size:36px;letter-spacing:-1.7px}.overall span{text-align:right;color:#55545f;font-size:24px}
.notes{display:flex;align-items:center;gap:32px;margin:33px 0 18px;font-size:21px}.notes div{display:flex;gap:9px;align-items:center}
.notes p{margin-left:auto;color:#595962;font-size:20px}.changes i{display:block;border-radius:2px}
.dots{display:flex;gap:4px;align-items:center}.dots i{flex:1;height:15px}.notes i{height:17px;width:17px}
.dots i:nth-child(17){margin-left:12px}.both{background:#929aa9}.gain{background:#3f62ed}.loss{background:#f05332}.neither{background:#e9e9e6}
.pairrow{display:grid;grid-template-columns:290px 1fr 88px 88px 88px;gap:22px;align-items:center;
height:38px;border-top:1px solid #ededef;font-size:20px;letter-spacing:-.35px}
.pairrow span{text-align:right}.pairrow strong{text-align:right;font-size:21px;font-weight:650}
.pairrow .win{color:#304fd2}.pairrow .lost{color:#c43818}.pairrow .unchanged{color:#868691;font-weight:465}
.pairrow.heading{height:52px;border-top:1.5px solid #cccdd2;font-size:19px;font-weight:600;color:#545461}
.pairrow .sets{display:grid;grid-template-columns:1fr 1fr;gap:16px;text-align:center}.changes footer{margin-top:14px}
"""


def document(view):
    logo = embedded(STATIC/'rivet.svg', 'image/svg+xml')
    summary = []
    for side, version in zip(SIDES, VERSIONS, strict=True):
        r = view['metrics'][side]
        cls = 'overall now' if side == 'candidate' else 'overall'
        summary.append(f'''<div class="{cls}"><b>Rivet {version}</b>
            <div class="bar"><i style="width:{r['solved_pct']:.6f}%"></i></div>
            <strong>{num(r['solved_pct'])}%</strong><span>{r['correct']} / {r['total']}</span></div>''')
    legend = ''.join(f'<div><i class="{k}"></i>{label} · {view["flows"][k]}</div>' for k, label in LABELS.items())
    rows = []
    for name, a, b, delta, events in ordered(view):
        marks = ''.join(f'<i class="{e}"></i>' for e in events)
        cls = 'win' if delta > 0 else 'lost' if delta < 0 else 'unchanged'
        rows.append(f'''<div class="pairrow"><div>{archive._name(name)}</div><div class="dots">{marks}</div>
                        <span>{a}</span><span>{b}</span><strong class="{cls}">{_signed(delta)}</strong></div>''')
    return f'''<!doctype html><html lang="ru"><meta charset="utf-8"><style>{typefaces()}{panel_chart.STYLE}{STYLE}</style>
    <main class="changes"><header><div class="brand"><img src="{logo}" alt="">Rivet</div>
    <div class="lead"><b>BBEH</b><span>{view['total']} задач в двух выборках</span><div class="stamp">offline</div></div></header>
    <h1>Сколько задач решено без модели</h1>{''.join(summary)}
    <div class="notes">{legend}<p>Одна отметка — одна задача</p></div>
    <div class="pairrow heading"><div>Категория</div><div class="sets"><div>Первая выборка</div><div>Вторая выборка</div></div>
    <span>0.15</span><span>0.16</span><span>Δ</span></div>{''.join(rows)}
    <footer><span>Учитываются все вопросы. Ошибки и обращения к отключённой модели не дают баллов.</span>
    <code>План {view['plan'][:12]}</code></footer></main></html>'''


OUTCOME_NAMES = dict(correct='Верно', incorrect='Неверно', needs_model='Нужна модель', error='Сбой')


def _percentage(value):
    return num(value, 2) + '%' if value is not None else '—'


def _probability(value):
    if 0 < value < .0001:
        mantissa, power = f'{value:.3e}'.split('e')
        return mantissa.replace('.', ',') + ' × 10^(' + str(int(power)).replace('-', '−') + ')'
    return num(value, 5)


def markdown(view):
    a, b = (view['metrics'][side] for side in SIDES)
    n, flows = view['total'], view['flows']
    parts = ['# Сколько задач Rivet решает без вызова модели', '',
             f'На одних и тех же {n} задачах BBEH версия 0.15.0 решила **{a["correct"]}** '
             f'({_percentage(a["solved_pct"])}), а версия 0.16.0 — **{b["correct"]}** '
             f'({_percentage(b["solved_pct"])}). Разница — **{num(view["delta_points"], 2, delta=True)} п. п.**', '',
             'Обе версии получили только текст вопроса. При попытке вызвать модель проверка останавливает запрос. '
             'В знаменателе остаются все задачи, включая те, где потребовалась модель или произошёл сбой.', '',
             '![Решения двух версий по каждой категории и каждому вопросу.](images/bbeh-changes.png)', '',
             '## Результаты двух выборок', '']
    rows = []
    blocks = [view['rounds'][k] for k in trial.ROUNDS] + [view['metrics']]
    for label, block in zip(('Первая', 'Вторая', 'Обе'), blocks, strict=True):
        for side, version in zip(SIDES, VERSIONS, strict=True):
            r = block[side]
            rows.append([label, version, r['total'], *(r[k] for k in OUTCOME_NAMES),
                         _percentage(r['solved_pct']), _percentage(r['accuracy_pct'])])
    parts.extend(_grid(['Выборка', 'Rivet', 'Задач', *OUTCOME_NAMES.values(), 'Решено от всех', 'Точность ответов'], rows))
    parts += ['', 'Точность ответов учитывает только вопросы, на которые Rivet дал ответ локально. '
              'Прочерк означает, что ответов не было.', '', '## Что изменилось на одних и тех же вопросах', '',
              f'Обе версии решили {flows["both"]} задач. Только 0.16.0 справилась с {flows["gain"]}, '
              f'только 0.15.0 — с {flows["loss"]}. Ни одна версия не решила {flows["neither"]}. '
              f'Для доли решений по обеим выборкам точный двусторонний критерий Мак-Немара даёт '
              f'**p = {_probability(view["two_sided_p"])}**.', '',
              'В строках показан исход у 0.15.0, в столбцах — у 0.16.0. Ячейка на пересечении строки '
              '«Нужна модель» и столбца «Верно» показывает, сколько запросов к модели удалось заменить верным ответом.', '']
    parts.extend(_grid(['0.15 → 0.16', *OUTCOME_NAMES.values()],
                       ([label, *(view['outcomes'][key][k] for k in OUTCOME_NAMES)] for key, label in OUTCOME_NAMES.items())))
    parts += ['', '## Результаты по категориям', '',
              'Категории отсортированы по изменению числа решений. В последних двух столбцах видны и приобретённые, '
              'и потерянные решения, даже если общее число не изменилось.', '']
    parts.extend(_grid(['Категория', 'Задач', '0.15', '0.16', 'Δ', 'Только 0.16', 'Только 0.15'],
                       ([archive._name(k), len(events), x, y, _signed(diff), events.count('gain'), events.count('loss')]
                        for k, x, y, diff, events in ordered(view))))
    parts += ['', '## Как проверить', '',
              'В [плане](../benchmarks/016/protocol.json) заранее закреплены две выборки по 16 вопросов из каждой '
              'из 23 категорий. В них нет вопросов из BBEH mini, примеров прежних опытов или дубликатов по тексту. '
              'Для разработки отбирали примеры вне этих двух выборок. Набор публичный, типы задач знакомы движку. '
              'Этот опыт сравнивает локальные ответы двух версий Rivet. Он не измеряет качество ответов с моделью '
              'и не устанавливает превосходство над другими харнессами.', '',
              'Для пересчёта таблиц, проверки порядка всех пар и контрольных сумм изображения достаточно Python 3.12. '
              'График можно заново собрать с помощью [Chrome и Playwright](reproduce.md#проверить-опубликованные-числа) '
              'и параметра `--render`.', '', '~~~powershell',
              f'py -3.12 -B -X utf8 -m tools.local_comparison --expect {panel_data.digest(view)}', '~~~', '',
              'Чтобы повторно решить задачи, подготовьте файлы `bbeh.json` и `bbeh-evaluate.py.txt` '
              'по [инструкции](reproduce.md#восстановить-входные-данные). Выполняйте команды в версии 0.16.0. '
              'В соседнем каталоге создаётся отдельная копия старого движка с тем же оценщиком. '
              'Эталон ответа получает только оценщик после завершения расчёта.', '', '~~~powershell',
              '$data = (Resolve-Path ../rivet-data/public-sources).Path',
              '$before = (Resolve-Path benchmarks/016/baseline.json).Path',
              'git clone --no-checkout . ../rivet-trial-015',
              'git -C ../rivet-trial-015 checkout --detach e6ccb6984275077ed7f7c57f16c1b234438a0c6e',
              'Push-Location ../rivet-trial-015', 'try {',
              '    py -3.12 -B -X utf8 -m tools.local_trial run --data $data --engine benchmarks/015/engine.json --check $before',
              '} finally { Pop-Location }',
              'py -3.12 -B -X utf8 -m tools.local_trial run --data $data --check benchmarks/016/candidate.json',
              'py -3.12 -B -X utf8 -m tools.local_trial compare', '~~~', '',
              '[Журнал 0.15](../benchmarks/016/baseline.json) · [Журнал 0.16](../benchmarks/016/candidate.json) · '
              '[Метаданные графика](images/bbeh-changes.json) · [Первый локальный опыт](bbeh.md) · '
              '[Сравнение с другими харнессами](studies.md)']
    return '\n'.join(parts) + '\n'


def publish(view, docs, *, render=False):
    assets = docs / 'images'
    report = docs / (IMAGE + '.md')
    meta = assets / (IMAGE + '.json')
    html = document(view)
    text = markdown(view).encode()
    if render:
        panel_chart.capture({IMAGE: html}, assets)
    expected = archive.source(view, html, (assets / (IMAGE + '.png')).read_bytes())
    if render:
        meta.write_bytes(expected)
        report.write_bytes(text)
    require(meta.read_bytes() == expected, 'Stale graph or metadata, rebuild with --render')
    require(report.read_bytes() == text, 'Stale Markdown report, rebuild with --render')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=trial.DATA.parents[1])
    parser.add_argument('--expect', help='Verify an independently recorded SHA-256 of the paired outcomes')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--render', action='store_true', help='Render the offline image and update the report')
    mode.add_argument('--json', action='store_true', help='Emit the complete paired metrics without reading images')
    opts = parser.parse_args(argv)
    view = read(opts.repo / 'benchmarks/016')
    actual = panel_data.digest(view)
    require(opts.expect is None or opts.expect == actual, 'Unexpected comparison digest')
    if opts.json:
        print(panel_data.canonical(view).decode())
        return
    publish(view, opts.repo / 'docs', render=opts.render)
    print(actual)


if __name__ == '__main__':
    main()
