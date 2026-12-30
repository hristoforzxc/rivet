"""Draw head-to-head and five-client studies using the same axes, fonts and mark as the panel."""

from __future__ import annotations

from hashlib import sha256
from html import escape

from . import panel_chart as plots, panel_data as data
from .panel_chart import capture
from .panel_docs import num
from .render_scorecard import ASSETS, STATIC, embedded, typefaces
from .scorecard import require

STYLE = """
.experiment .plots{margin:47px 0 30px}.experiment .plot{height:318px}
.experiment h2{font-size:43px}.experiment .column strong{font-size:20px}
.experiment .our strong{font-size:22px}.experiment .caption{font-size:20px}
.experiment .two .plot,.experiment .two .labels{padding-inline:65px;gap:22px}
.experiment .two .labels span{font-size:19px}
.experiment .two .column strong{font-size:27px}
.experiment .line{margin:44px 0 28px}.experiment .line p{font-size:22px}
.experiment .line h1{font-size:47px}.experiment .line b{color:#141417;font-weight:640}
.by-client{display:grid;grid-template-columns:286px repeat(5,1fr);gap:18px;align-items:center;
min-height:56px;border-bottom:1px solid #dedee1;font-size:23px;text-align:right}
.by-client div:first-child{text-align:left}.by-client:last-child{border:0}
.by-client.head{border-top:1.5px solid #bdbdc3;font-size:19.5px;color:#57575e;min-height:57px}
.by-client.first{font-weight:715}
.twins .row{grid-template-columns:350px 110px 300px 300px 164px;column-gap:34px;min-height:91px}
.twins .row.labels-grid{min-height:67px}.twins .total{min-height:99px}
.twins .row .result{font-size:28px}.twins .row.labels-grid div{font-size:21px}
.twins footer{margin-top:0}.twins .suite{font-size:25px}.twins .counts{font-size:21px}
.twins .row .difference{font-size:25px;text-align:right}
.experiment footer{font-size:18px}.experiment .quiet{color:#65656f;font-size:20px;margin-top:19px}
"""


def _reasoning(view):
    logic = view['name'] == 'logic'
    field = view['name'] in ('field', 'logic', 'trace', 'plan')
    metrics = view['metrics']
    n = view['stats']['matched']
    labels = ''.join('<span>' + data.CLIENTS[key].replace(' Harness', '<br>Harness') + '</span>' for key in metrics)
    title = 'Можно ответить без модели' if field else 'Вызов модели обязателен'
    if logic:
        title = 'Таблицы без единой ошибки'
    elif view['name'] == 'trace':
        title = 'Что вернёт функция на Python?'
    elif view['name'] == 'plan':
        title = 'Календари, встречи и поездки'
    header = f'<div class="line"><h1>{title}</h1><p>До 5 вызовов и 180 секунд на задачу</p></div>'
    # A client with zero successes has no measurable cost per solution.
    # In that case switch the entire axis to a shared denominator.
    per_success = all(r['cost_per_correct'] is not None for r in metrics.values())
    prices = [100 * (r['cost_per_correct'] if per_success else r['usd'] / n) for r in metrics.values()]
    charts = [plots._plot('Решено', 'Доля верных ответов, %',
                          [100 * r['correct'] / n for r in metrics.values()], labels, cap=100),
              plots._plot('Цена решения' if per_success else 'Цена задачи', 'Оценка в центах США',
                          prices, labels, digits=2),
              plots._plot('Время', 'Медиана на задачу, секунды',
                          [r['median_seconds'] for r in metrics.values()], labels, digits=2)]
    layout = 'plots' if field else 'plots two'
    headings = ['Харнесс', 'Верно', 'Без модели' if field else 'Тайм-ауты', 'Вызовы модели', 'Всего, USD', 'Сбои']
    rows = ['<div class="by-client head">' + ''.join(f'<div>{text}</div>' for text in headings) + '</div>']
    for key, r in metrics.items():
        attr = 'by-client first' if key == 'rivet' else 'by-client'
        extra = r['offline'] if field else r['timeouts']
        infra = view['stats']['products'][key]['infrastructure']
        cells = [data.CLIENTS[key], f"{r['correct']} / {n}", extra, r['calls'], num(r['usd'], 4), infra]
        rows.append(f'<div class="{attr}">' + ''.join(f'<div>{escape(str(x))}</div>' for x in cells) + '</div>')
    missing = sum(r['missing'] for r in metrics.values())
    note = 'Учтены токены всех зачётных попыток, включая ошибочные ответы.'
    if missing:
        note += f' Вызовов без данных о токенах — {missing}.'
    if field:
        r = metrics['rivet']
        detail = f"Локальные ответы Rivet — {r['offline']} из {n}. Из них верных — {r['local_correct']}."
    else:
        c = view['contrasts'][0]
        detail = f"В паре с FreeHand у Rivet побед — {c['wins']}, ничьих — {c['ties']}, поражений — {c['losses']}."
    body = header + f'<div class="{layout}">{"".join(charts)}</div><section>{"".join(rows)}</section>'
    return body + f'<p class="quiet">{detail} Сбои включают все попытки.</p>', note


def _transfer(view):
    stats = view['stats']
    rows = ['<div class="line"><h1>Rivet и FreeHand</h1><p>По одному зачётному запуску на задачу</p></div>',
            '<div class="row labels-grid"><div>Набор</div><div>Общих</div><div class="our"><b>Rivet</b></div>'
            '<div>FreeHand</div><div>Разница</div></div>']
    for key, r in stats['suites'].items():
        signed = key == 'aa'
        kind = 'row signed' if signed else 'row'
        note = 'Индекс от −100 до +100' if signed else plots.NOTES[key]
        first = f'<div class="suite">{data.SUITES[key]}<small>{note}</small></div>'
        count = f'''<div class="counts">{r['matched']} / {r['planned']}</div>'''
        cells = ''.join(plots._cell(p, d['score'], signed=signed) for p, d in r['products'].items())
        delta = num(r['delta'], delta=True)
        rows.append(f'<div class="{kind}">{first}{count}{cells}<div class="difference">{escape(delta)}</div></div>')
    a, b = (stats['products'][k]['macro'] for k in ('rivet', 'freehand'))
    delta = num(a-b if a is not None else None, delta=True)
    rows.append('<div class="row total"><div class="suite">Среднее<small>5 наборов без AA</small></div><div></div>'
                + plots._cell('rivet', a) + plots._cell('freehand', b) + f'<div class="difference">{escape(delta)}</div></div>')
    return ''.join(rows), 'Разница в процентных пунктах, для AA — в баллах индекса. Положительное значение в пользу Rivet.'


def document(view):
    stats = view['stats']
    transfer = view['name'] == 'transfer'
    body, note = _transfer(view) if transfer else _reasoning(view)
    matched, total = stats['matched'], stats['planned']
    tag = {'transfer': 'Шесть наборов', 'logic': 'ZebraLogic', 'plan': 'Natural Plan',
           'trace': 'CRUXEval-O и LiveCodeBench Execution v2'}.get(view['name'], 'BBEH')
    scope = plots._count(total) if stats['complete'] else plots.sample_label(view['status'], matched, total)
    brand = embedded(STATIC / 'rivet.svg', 'image/svg+xml')
    cls = 'experiment twins' if transfer else 'experiment'
    version, model = escape(view['versions']['rivet']), escape(view['model'])
    return f'''<!doctype html><html lang="ru"><meta charset="utf-8"><style>{typefaces()}{plots.STYLE}{STYLE}</style>
    <main class="{cls}"><header><div class="brand"><img src="{brand}" alt="">Rivet <small>v{version}</small></div>
    <div class="lead"><b>{tag}</b><span>{scope}</span><div class="stamp">{model}</div></div></header>{body}
    <footer><span>{note}</span><code>Снимок {stats['manifest'][:12]}</code></footer></main></html>'''


def source(view, directory):
    png = (directory / (view['name'] + '.png')).read_bytes()
    require(png.startswith(b'\x89PNG\r\n\x1a\n') and png.endswith(b'IEND\xaeB`\x82'), 'Invalid PNG')
    meta = dict(plan=view['stats']['plan'], manifest=view['stats']['manifest'],
                html_sha256=sha256(document(view).encode()).hexdigest(), png_sha256=sha256(png).hexdigest())
    return data.canonical(meta) + b'\n'
