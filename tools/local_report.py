"""Validate both offline runs and plot one mark per question, in sampling order."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from bench import questions

from . import panel_chart as charts
from . import panel_data
from . import reasoning_eval as evaluation
from . import reasoning_route as routing
from .render_scorecard import ASSETS, STATIC, embedded, typefaces
from .scorecard import require

GROUPS = ('offline', 'replication')
# Canonical digest of the five content-addressed record IDs in the published v0.15.0 tree.
ARCHIVE = '6591d02f1c827a9c87b3ea02c529ace95295200140d2693263f197384e88ec1d'
TITLES = ('Первая выборка', 'Повторная выборка')
OUTCOMES = ('correct', 'incorrect', 'needs_model', 'error')
STYLE = """
.lab .intro{margin:48px 0 26px}
.lab .intro p{color:#52525c;margin-top:12px;font-size:25px}
.keyline,.keyline div,.tickline{display:flex;align-items:center}
.keyline{gap:34px;margin:31px 0 28px;font-size:22px}
.keyline div{gap:10px}.keyline span{margin-left:auto;font-size:20px;color:#62626b}
.swatch{display:block;flex:1;height:18px;border-radius:3px;background:#e7e7e3}
.keyline i{flex:none;width:18px}.swatch.correct{background:#4764ef}
.swatch.incorrect{background:#f04b2c;border-radius:50%}
.swatch.error{background:#19191d;border-radius:0}
.tickline{gap:4px}.tickline i:nth-child(5n+1):not(:first-child){margin-left:7px}
.testrow{display:grid;grid-template-columns:310px 1fr 1fr 120px;column-gap:38px;
align-items:center;height:39px;border-top:1px solid #ededeb}
.testrow .label{font-size:21px;letter-spacing:-.35px}
.testrow .totalnum{text-align:right;font-size:21px;letter-spacing:-.5px;font-weight:650}
.testrow.coltitles{border-top:1.5px solid #cacacb;color:#53535d;height:55px;font-size:21px;font-weight:615}
.testrow.coltitles div:last-child{text-align:right}.testrow.coltitles small{font:500 18px Mono;float:right}
.lab footer{margin-top:9px}.lab h1{font-size:52px}.intro em{color:#3756e5;font-style:normal}
"""


def _sealed(path):
    raw = path.read_bytes()
    require(raw.endswith(b'\n'), 'Truncated file')
    return panel_data._record(raw[:-1])


def _check_run(data, group, engine, plan):
    calculated = _sealed(data / (group + '.json'))
    routed = _sealed(data / ('routing-' + group + '.json'))
    expected = [(f'bbeh-{idx}', plan['strata'][i % len(plan['strata'])])
                for i, idx in enumerate(plan['groups'][group])]
    for record, kind in ((calculated, 'local-calculation-diagnostic'), (routed, 'local-first-routing-diagnostic')):
        require(record['kind'] == kind and record['engine'] == engine['id'] and record['group'] == group
                and record['schema'] == 1 and record['split_sha256'] == evaluation.LOCKED_SPLIT,
                'Different experiment, engine or sample')
        require([(r['task'], r['stratum']) for r in record['records']] == expected,
                'Incomplete or reordered offline run')
    require(evaluation.summarize(calculated['records']) == calculated['summary'], 'Invalid calculation totals')
    counts = Counter(dict.fromkeys(OUTCOMES, 0))
    by_category = defaultdict(list)
    for row, check in zip(routed['records'], calculated['records'], strict=True):
        outcome = row['outcome']
        require(outcome in OUTCOMES and row.keys() == {'task', 'stratum', 'outcome'}, 'Unexpected routing record')
        if outcome in ('correct', 'incorrect'):
            require(check['outcome'] == outcome, 'Local grade disagrees with calculation')
        by_category[row['stratum']].append(outcome)
        counts[outcome] += 1
    summary = {'total': len(expected), 'local': counts['correct'] + counts['incorrect'], 'outcomes': dict(counts)}
    require(panel_data.canonical(summary) == panel_data.canonical(routed['summary']), 'Invalid routing totals')
    return dict(**summary, strata=dict(by_category), calculation=calculated['id'], routing=routed['id'])


def read(data=evaluation.STUDY):
    """Check the published files independently of which Rivet version is installed."""
    engine = _sealed(data / 'engine.json')
    path = data / 'reasoning-split.json'
    require(evaluation._sha(path) == evaluation.LOCKED_SPLIT, 'Sampling plan changed')
    plan = json.loads(path.read_bytes())
    ids = [i for group in plan['groups'].values() for i in group]
    require(len(set(ids)) == len(ids), 'Samples overlap')
    runs = [_check_run(data, g, engine, plan) for g in GROUPS]
    ids = {'engine': engine['id']}
    for group, run in zip(GROUPS, runs, strict=True):
        ids[group] = run['calculation']
        ids['routing-' + group] = run['routing']
    require(panel_data.digest(ids) == ARCHIVE, 'The archived records differ from the v0.15.0 archive')
    totals = Counter()
    for run in runs:
        totals.update(run['outcomes'])
    return {'engine': engine['id'], 'version': engine['version'], 'groups': runs, 'outcomes': dict(totals),
                'total': sum(totals.values()), 'local': sum(run['local'] for run in runs)}


def _name(key):
    names = {'boardgame qa': 'Boardgame QA', 'disambiguation qa': 'Disambiguation QA',
             'sarc triples': 'SARC triples', 'sportqa': 'SportQA', 'nycc': 'NYCC'}
    return escape(names.get(key, key.capitalize()))


def document(stats):
    runs, counts = stats['groups'], stats['outcomes']
    local, total = stats['local'], stats['total']
    require(len(runs) == len(TITLES) and total and local, 'Need two populated diagnostics')
    header = ''.join(f'<div>{title}<small>{run["outcomes"]["correct"]} / {run["total"]}</small></div>'
                     for title, run in zip(TITLES, runs, strict=True))
    labels = ('Верно', 'Ошибка ответа', 'Нужна модель', 'Сбой')
    key = ''.join(f'<div><i class="swatch {k}"></i>{v} · {counts[k]}</div>'
                  for k, v in zip(OUTCOMES, labels, strict=True) if counts[k])
    categories = runs[0]['strata']
    correct = {name: sum(run['strata'][name].count('correct') for run in runs) for name in categories}
    lines = []
    for name in sorted(categories, key=lambda k: (-correct[k], k)):
        bars = []
        width = 0
        for run in runs:
            cells = run['strata'][name]
            width += len(cells)
            squares = ''.join(f'<i class="swatch {x}"></i>' for x in cells)
            bars.append(f'<div class="tickline">{squares}</div>')
        lines.append(f'<div class="testrow"><div class="label">{_name(name)}</div>{"".join(bars)}'
                     f'<div class="totalnum">{correct[name]} / {width}</div></div>')
    icon = embedded(STATIC / 'rivet.svg', 'image/svg+xml')
    return f'''<!doctype html><html lang="ru"><meta charset="utf-8"><style>{typefaces()}{charts.STYLE}{STYLE}</style>
    <main class="lab"><header><div class="brand"><img src="{icon}" alt="">Rivet <small>v{stats['version']}</small></div>
    <div class="lead"><b>BBEH</b><span>Две выборки из {len(categories)} категорий</span><div class="stamp">offline</div></div></header>
    <div class="intro"><h1><em>{counts['correct']} из {total}</em> задач решено без модели</h1>
    <p>Rivet дал {local} ответов локально. Для остальных вопросов потребовалась бы модель.</p></div>
    <div class="keyline">{key}<span>Одна отметка — одна задача</span></div>
    <div class="testrow coltitles"><div>Категория</div>{header}<div>Верно</div></div>{''.join(lines)}
    <footer><span>Задачи BBEH mini и примеры для разработки исключены. В строках сохранён порядок выборки.</span>
    <code>Движок {stats['engine'][:12]}</code></footer></main></html>'''


def source(stats, html, png):
    require(png.startswith(b'\x89PNG\r\n\x1a\n') and png.endswith(b'IEND\xaeB\x60\x82'), 'Invalid PNG')
    record = {'results': panel_data.digest(stats), 'html_sha256': sha256(html.encode()).hexdigest(),
              'png_sha256': sha256(png).hexdigest()}
    return panel_data.canonical(record) + b'\n'


def _download(folder):
    for name in ('bbeh.json', 'bbeh-evaluate.py.txt'):
        spec = questions.SOURCES[name]
        with urlopen(spec['url'], timeout=120) as response:
            raw = questions._check(name, response.read(spec['size'] + 1))
        with (folder / name).open('xb') as f:
            f.write(raw)


def replay(folder, stats):
    lock = evaluation.STUDY / 'engine.json'
    for group, expected in zip(GROUPS, stats['groups'], strict=True):
        computed = evaluation.report(folder, group, lock)
        require(computed['id'] == expected['calculation'], f'Calculation replay failed for {group}')
        routed = routing.report(folder, group, lock, [])
        require(routed['id'] == expected['routing'], f'Routing replay failed for {group}')
        print(group, 'verified', routed['id'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dest', type=Path, default=ASSETS)
    parser.add_argument('--render', action='store_true', help='Regenerate the figure in offline Chrome')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--replay', type=Path, metavar='DIR', help='Re-run from two pinned BBEH files on disk')
    mode.add_argument('--fetch-and-replay', action='store_true', help='Download only BBEH to temporary storage and replay')
    args = parser.parse_args(argv)
    stats = read()
    if args.fetch_and_replay or args.replay is not None:
        try:
            evaluation.check_lock(evaluation.STUDY / 'engine.json')
        except ValueError as exc:
            raise ValueError('Run the archived BBEH replay from a clean checkout of v0.15.0') from exc
    if args.fetch_and_replay:
        with TemporaryDirectory() as directory:
            _download(Path(directory))
            replay(Path(directory), stats)
    elif args.replay is not None:
        replay(args.replay, stats)
    html = document(stats)
    record = args.dest / 'local-source.json'
    if args.render:
        charts.capture({'bbeh-local': html}, args.dest)
    expected = source(stats, html, (args.dest / 'bbeh-local.png').read_bytes())
    if args.render:
        record.write_bytes(expected)
    require(record.read_bytes() == expected, 'Stale image, rebuild with --render')
    print(json.dumps({k: v for k, v in stats.items() if k != 'groups'}, sort_keys=True))


if __name__ == '__main__':
    main()
