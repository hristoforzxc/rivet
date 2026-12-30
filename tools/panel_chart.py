"""Render Rivet's two benchmark figures from the verified public ledger."""

from __future__ import annotations

import argparse
from hashlib import sha256
from html import escape
import math
from pathlib import Path

from .panel_data import BINARY, CLIENTS, DATA, SUITES, canonical, read_panel
from .panel_stats import closed_with_gaps, report
from .render_scorecard import ASSETS, STATIC, embedded, typefaces
from .scorecard import require


WIDTH = 1500
SHORT = dict(CLIENTS, deepseek='DeepSeek')
NOTES = {'lcb': 'Программирование', 'terminal': 'Файлы и инструменты', 'bbeh': 'Логика',
         'mmlu': 'Знания', 'aime': 'Математика', 'charxiv': 'Чтение графиков',
         'ifeval': 'Следование инструкциям', 'aa': 'Точность ответов'}
FILL = ('radial-gradient(ellipse 125% 28% at 78% 31%, #ff9937e8 0, #ff87310a 98%, transparent),'
        'radial-gradient(ellipse 95% 17% at 12% 49%, #ff8938e0 5%, #fb8b3c00 100%),'
        'linear-gradient(177deg,#ff4086 0%,#ff6756 25%,#f98349 44%,#4270ff 67%,#4066ff 80%,#8245fd)')
STYLE = """
*{box-sizing:border-box}body{margin:0;background:white;color:#131316;font:500 23px/1.25 Inter,sans-serif;
font-variant-numeric:tabular-nums;letter-spacing:-.52px;-webkit-font-smoothing:antialiased}
main{width:1500px;background:#fff;padding:55px 64px 45px}
header,.brand,.lead,footer,.measure,.metric,.rail,.line,.stamp{display:flex;align-items:center}
header,footer,.line,.lead{justify-content:space-between}
.brand{font-size:46px;font-weight:760;letter-spacing:-2.4px;gap:13px;line-height:1}
.brand img{height:44px;width:44px}.brand small{font:500 22px Mono;color:#62626b;letter-spacing:-.5px;margin:5px 0 0 3px}
.lead{gap:26px;font-size:23px;letter-spacing:-.45px}.lead b{font-weight:670}.lead span{color:#53535e}
.stamp{gap:10px;font:520 19px Mono;letter-spacing:-.55px;color:#575760}
.stamp:before{content:'';display:block;width:1px;height:23px;background:#ceced3;margin-right:14px}
.plots{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:41px;margin:61px 0 32px}
h2,h1,p{margin:0}h2{font-weight:735;font-size:45px;line-height:1.09;letter-spacing:-2.15px}
h1{font-weight:735;font-size:54px;line-height:1.1;letter-spacing:-2.6px}
.caption{font-size:21px;font-weight:480;letter-spacing:-.36px;color:#50505a;margin-top:10px}
.plot{display:flex;align-items:flex-end;gap:9px;position:relative;height:380px;margin:18px 0 0;
border-bottom:1.5px solid #c9c9cb}
.column{height:100%;flex:1;min-width:0;display:flex;justify-content:end;flex-direction:column;position:relative}
.column i{display:block;width:100%;background:#e7e7e3;border-radius:8px 8px 0 0}
.column strong{font-size:21px;font-weight:650;text-align:center;letter-spacing:-.92px;line-height:1.25;
white-space:nowrap;color:#54545d;margin:0 0 10px}
.column.our strong{font-size:24px;font-weight:755;color:#111115;letter-spacing:-1.05px}
.column.our i{background:VARFILL}.labels{display:flex;align-items:start;gap:9px;padding:15px 0 3px}
.labels span{flex:1;min-width:0;text-align:center;font-size:16.4px;color:#494951;line-height:1.19;letter-spacing:-.68px}
.labels span:first-child{color:#111115;font-weight:720}
.footprint{border-top:1.5px solid #dedee1;padding:25px 0 0;display:grid;grid-template-columns:1fr 1fr 1fr 1fr;
row-gap:25px;column-gap:27px}
.footprint b{font-size:22px;letter-spacing:-.72px;font-weight:665;white-space:nowrap}
.footprint small{display:block;color:#5d5d66;margin-top:3px;font-size:18px;letter-spacing:-.23px}
footer{font-size:18px;color:#606069;letter-spacing:-.22px;border-top:1.5px solid #dedee1;padding-top:19px;margin-top:27px}
footer code{font:490 16px Mono;color:#606069}
.line{margin:52px 0 36px;align-items:end}.line p{font-size:21px;color:#5a5963}
.row{display:grid;grid-template-columns:315px 90px repeat(5,1fr);column-gap:22px;align-items:center;
border-bottom:1px solid #dedee1;min-height:93px}
.row.labels-grid{min-height:72px;color:#53535b;font-size:21px;border-color:#bababd;letter-spacing:-.45px}
.row.labels-grid b{font-weight:620}.row.labels-grid small{font:460 16px Mono;letter-spacing:-.45px}
.row.labels-grid>div,.counts{text-align:right}.row.labels-grid div:first-child{text-align:left}
.row.labels-grid .our{font-weight:740;color:#131316}.row.labels-grid .our b{font-weight:730}
.suite{font-size:24px;font-weight:640;letter-spacing:-.78px}
.suite small,.row.labels-grid small{display:block;margin-top:3px;color:#65656e}
.suite small,.counts{font-size:18.5px;letter-spacing:-.16px;font-weight:485;color:#555561}
.result{text-align:right;font-size:27px;font-weight:560;letter-spacing:-.85px}
.result.our{font-weight:730}.result.best{color:#141419}
.rail{position:relative;background:#f1f1ef;height:8px;margin-top:7px;border-radius:1px}
.rail i{display:block;height:100%;background:#a9a9af;border-radius:1px}
.our .rail i{background:linear-gradient(95deg,#7945f8 0,#436aff 36%,#fc8946 74%,#fc4880 100%)}
.signed .rail:after{content:'';position:absolute;left:calc(50% - .7px);height:14px;width:1.4px;background:#56565e}
.total{border:0;min-height:92px}.total .result{font-weight:670}.total .our{font-weight:765}
.matrix footer{margin:9px 0 0}.row span,.column strong,.labels span,.lead>*{white-space:nowrap}
""".replace('VARFILL', FILL)


def _num(value, digits=1):
    return f'{value:.{digits}f}'.replace('.', ',')


def _count(n):
    if n % 10 == 1 and n % 100 != 11:
        return f'{n} задача'
    if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14):
        return f'{n} задачи'
    return f'{n} задач'


def _page(panel, body, foot, *, matrix=False):
    icon = embedded(STATIC / 'rivet.svg', 'image/svg+xml')
    version = escape(panel.plan['clients']['rivet']['version'])
    model = escape(panel.plan['model'])
    matched, total = panel.status['matched_tasks'], len(panel.plan['questions'])
    sample = sample_label(panel.status, matched, total)
    return f'''<!doctype html><html lang="ru"><meta charset="utf-8"><style>{typefaces()}{STYLE}</style>
    <main class="{'matrix' if matrix else 'overview'}"><header>
    <div class="brand"><img src="{icon}" alt="">Rivet <small>v{version}</small></div>
    <div class="lead"><b>{sample}</b><span>5 харнессов</span><div class="stamp">{model}</div></div></header>
    {body}<footer><span>{foot}</span><code>Снимок {panel.manifest[:12]}</code></footer></main></html>'''


def sample_label(status, matched, total):
    if status['complete']:
        return f'Выборка · {_count(total)}'
    phase = 'Сбор завершён с пропусками' if closed_with_gaps(status) else 'Промежуточно'
    return f'{phase} · {matched} из {total} задач'


def _plot(title, caption, values, labels, *, cap=None, digits=1):
    if cap is None:
        cap = max(values) or 1
    require(all(math.isfinite(v) and 0 <= v <= cap for v in values), 'Invalid bar domain')
    bars = []
    for i, value in enumerate(values):
        cls = 'column our' if not i else 'column'
        bars.append(f'<div class="{cls}"><strong>{_num(value, digits)}</strong>'
                    f'<i style="height:{86 * value / cap:.6f}%"></i></div>')
    return f'''<section><h2>{title}</h2><p class="caption">{caption}</p>
        <div class="plot">{''.join(bars)}</div><div class="labels">{labels}</div></section>'''


def overview(panel, stats, *, counts=False):
    results = [stats['products'][name] for name in CLIENTS]
    labels = ''.join('<span>' + name.replace(' Harness', '<br>Harness') + '</span>' for name in CLIENTS.values())
    if counts:
        n = sum(len(stats['matched'][s]) for s in BINARY)
        require(not panel.status['complete'] and n > 0 and
                all(r['primary'] is None and r['binary_tasks'] == n for r in results), 'Invalid preview coverage')
        quality = _plot('Решено задач', f'Общих задач без AA — {n}',
                        [r['binary_passed'] for r in results], labels, cap=n, digits=0)
    else:
        require(all(r['primary'] is not None for r in results), 'Need matched tasks in all seven binary suites')
        quality = _plot('Качество', 'Среднее по 7 наборам, % решённых',
                        [r['primary'] for r in results], labels, cap=100)
    plots = [quality,
             _plot('Стоимость', 'Оценка в центах США за задачу', [100 * r['matched']['mean_usd'] for r in results],
                   labels, digits=2),
             _plot('Время', 'Медиана на задачу, секунды', [r['matched']['median_seconds'] for r in results], labels)]
    bottom = []
    for key, label in SUITES.items():
        n = len(stats['matched'][key])
        if panel.status['complete']:
            count = _count(n)
        else:
            count = f"{n} из {panel.plan['suites'][key]}"
        if key == 'aa':
            count += ' · отдельный индекс'
        elif key == 'terminal':
            count += ' · адаптация'
        bottom.append(f'<div><b>{label}</b><small>{count}</small></div>')
    body = '<div class="plots">' + ''.join(plots) + '</div><div class="footprint">' + ''.join(bottom) + '</div>'
    missed = sum(r['matched']['usage'].get('missing_usage', 0) for r in results)
    foot = 'Время и стоимость рассчитаны по зачётным попыткам на всех общих задачах, включая AA.'
    if missed:
        foot = f'Время и стоимость по зачётным попыткам, включая AA. Вызовов без данных о токенах — {missed}.'
    return _page(panel, body, foot)


def _cell(name, value, *, signed=False):
    cls = 'result our' if name == 'rivet' else 'result'
    if value is None:
        return f'<div class="{cls}">—</div>'
    require(math.isfinite(value) and (-100 if signed else 0) <= value <= 100, 'Invalid score')
    markup = _num(abs(value))
    if signed:
        markup = ('−' if value < 0 else '+' if value else '') + markup
    else:
        markup += '%'
    width = abs(value)/2 if signed else value
    offset = 50 + min(value/2, 0) if signed else 0
    return f'''<div class="{cls}"><span>{markup}</span>
        <div class="rail"><i style="width:{width:.6f}%;margin-left:{offset:.6f}%"></i></div></div>'''


def details(panel, stats):
    rows = ['<div class="line"><h1>Результаты по наборам</h1><p>Задачи с оценками всех участников</p></div>']
    headings = ['<div>Набор</div><div>Задач</div>']
    for name in CLIENTS:
        version = escape(panel.plan['clients'][name]['version'])
        cls = 'our' if name == 'rivet' else ''
        headings.append(f'<div class="{cls}"><b>{SHORT[name]}</b><small>{version}</small></div>')
    rows.append('<div class="row labels-grid">' + ''.join(headings) + '</div>')
    for suite in SUITES:
        n = len(stats['matched'][suite])
        total = panel.plan['suites'][suite]
        note = NOTES[suite]
        if suite == 'terminal':
            note = 'Локальная адаптация'
        elif suite == 'aa':
            note = 'Индекс от −100 до +100'
        cls = 'row signed' if suite == 'aa' else 'row'
        cells = [f'<div class="suite">{SUITES[suite]}<small>{note}</small></div>',
                 f'<div class="counts">{n} / {total}</div>']
        for name in CLIENTS:
            r = stats['products'][name]['suites'][suite]
            cells.append(_cell(name, r['score'], signed=suite == 'aa'))
        rows.append(f'<div class="{cls}">' + ''.join(cells) + '</div>')
    n = sum(len(stats['matched'][s]) for s in BINARY)
    total = sum(panel.plan['suites'][s] for s in BINARY)
    cells = ['<div class="suite">Среднее<small>7 наборов с равным весом</small></div>',
             f'<div class="counts">{n} / {total}</div>']
    cells.extend(_cell(name, stats['products'][name]['primary']) for name in CLIENTS)
    rows.append('<div class="row total">' + ''.join(cells) + '</div>')
    foot = 'AA учитывает разницу между долями верных и неверных ответов. В остальных строках указана доля решений.'
    return _page(panel, ''.join(rows), foot, matrix=True)


def capture(documents, destination, *, channel='chrome'):
    from playwright.sync_api import sync_playwright
    destination.mkdir(exist_ok=True, parents=True)
    images = {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=channel, headless=True)
        try:
            page = browser.new_page(viewport={'width': WIDTH, 'height': 1350}, device_scale_factor=2,
                                    offline=True, java_script_enabled=False)
            for name, content in documents.items():
                page.set_content(content, wait_until='load')
                page.evaluate('document.fonts.ready')
                require(page.evaluate('''[...document.fonts].filter(f => f.status === 'loaded').length >= 3
                                       && [...document.images].every(img => img.naturalWidth)'''), 'Missing assets')
                overflow = page.evaluate('''[...document.querySelectorAll('main *')]
                    .filter(e => e.clientWidth && e.scrollWidth > e.clientWidth+1)
                    .map(e => [e.className, e.textContent.slice(0,30), e.scrollWidth-e.clientWidth])''')
                require(not overflow, f'Layout overflow {overflow}')
                images[name] = page.locator('main').screenshot(animations='disabled')
        finally:
            browser.close()
    for name, data in images.items():
        (destination/(name+'.png')).write_bytes(data)
        print(name, len(data))


def documents(panel, stats):
    require(panel.status['matched_tasks'] > 0, 'No matched tasks')
    docs = {'benchmark-details': details(panel, stats)}
    if all(stats['matched'][s] for s in BINARY):
        docs['benchmarks'] = overview(panel, stats)
    elif any(stats['matched'][s] for s in BINARY):
        docs['benchmarks'] = overview(panel, stats, counts=True)
    return docs


def provenance(panel, docs, destination):
    """Link each PNG to its ledger, layout and font files without running a browser."""
    require('benchmarks' in docs or not (destination/'benchmarks.png').exists(), 'Stale overview image')
    images = {}
    for name, html in docs.items():
        raw = (destination/(name+'.png')).read_bytes()
        require(raw.startswith(b'\x89PNG\r\n\x1a\n') and raw.endswith(b'IEND\xaeB\x60\x82'),
                'Invalid or truncated PNG')
        images[name] = dict(png_sha256=sha256(raw).hexdigest(), html_sha256=sha256(html.encode()).hexdigest())
    return dict(plan=panel.plan['id'], manifest=panel.manifest, images=images)


def check_figures(panel, stats, destination):
    record = provenance(panel, documents(panel, stats), destination)
    require((destination/'benchmark-source.json').read_bytes() == canonical(record) + b'\n',
            'Figures are stale. Run tools.panel_chart on this export first.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', nargs='?', type=Path, default=DATA)
    parser.add_argument('--dest', type=Path, default=ASSETS)
    parser.add_argument('--channel', default='chrome')
    parser.add_argument('--partial', action='store_true', help='Render a visibly labeled incomplete comparison')
    args = parser.parse_args(argv)
    panel = read_panel(args.root, complete=not args.partial)
    stats = report(panel, uncertainty=False)
    docs = documents(panel, stats)
    if 'benchmarks' not in docs:
        require(not (args.dest / 'benchmarks.png').exists(), 'Remove stale overview from the destination first')
    capture(docs, args.dest, channel=args.channel)
    record = provenance(panel, docs, args.dest)
    (args.dest / 'benchmark-source.json').write_bytes(canonical(record) + b'\n')


if __name__ == '__main__':
    main()
