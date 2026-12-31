"""Two matched, zero-based panels, both at the same scale."""

from __future__ import annotations

from . import panel_chart as chart
from .panel_data import digest
from .panel_docs import num
from .render_scorecard import STATIC, embedded, typefaces
from .scorecard import require

NAMES = {'science': 'SWE-bench Verified', 'data': 'Loc-Bench V1'}
STYLE = """
main.paths{padding:52px 62px 38px}
.paths h1{margin-top:53px;letter-spacing:-2.9px;font-size:59px}
.paths .lead{gap:35px;font-size:22px}.paths .lead span{display:flex;align-items:center;gap:11px}
.paths .lead i{display:block;width:22px;height:22px;border-radius:5px;background:#dededb}
.paths .lead .new{background:linear-gradient(145deg,#ff486b,#ff9043 35%,#4265ff 66%,#8548f6)}
.paths p{color:#565663;margin-top:11px;font-size:24px;line-height:1.35}
.paths .sides{display:grid;grid-template-columns:1fr 1fr;gap:72px;margin:53px 0 30px}
.paths h2{font-size:35px;letter-spacing:-1.5px;white-space:nowrap}
.paths .sub{display:flex;justify-content:space-between;align-items:baseline;border-bottom:1.5px solid #dedee1;padding-bottom:22px}
.paths .sub span{color:#545461;font-size:21px;letter-spacing:-.35px}
.paths .ranking{display:flex;height:316px;gap:32px;margin-top:27px;border-bottom:1.5px solid #babad0}
.paths .pair{flex:1;display:flex;align-items:end;gap:9px;padding:0 13px}
.paths .pair i{display:block;background:#dededb;flex:1;position:relative;border-radius:8px 8px 0 0}
.paths .pair i:last-child{background:VARFILL}
.paths .pair b{font-size:24px;color:#494954;position:absolute;bottom:calc(100% + 10px);font-style:normal;
 left:50%;transform:translateX(-50%);font-weight:580;letter-spacing:-1px;white-space:nowrap}
.paths .pair i:last-child b{font-weight:740;color:#131316}
.paths .scale{display:grid;grid-template-columns:repeat(3,1fr);gap:32px;margin:15px 0 28px;text-align:center;
 color:#41414b;font-size:21px;font-weight:570}
.paths .note{display:flex;align-items:baseline;gap:14px;line-height:1.25;border-top:1.5px solid #dedee1;padding-top:20px}
.paths .note strong{font-size:34px;font-weight:740;letter-spacing:-1.3px}
.paths .note span{color:#55555e;font-size:20px}
.paths .balance{margin-top:9px;font-size:19px;letter-spacing:-.2px;color:#55555e}
.paths footer{font-size:19px;margin:0;padding-top:21px}
""".replace('VARFILL', chart.FILL)


def _side(name, result):
    columns = []
    n = result['n']
    for k in ('hit1', 'hit3', 'hit5'):
        pair = []
        for key in ('base', 'candidate'):
            value = result[key][k] * 100 / n
            require(0 <= value <= 100, 'Out of scale')
            pair.append(f'<i style="height:{value * .80:.6f}%"><b>{num(value)}%</b></i>')
        columns.append('<div class="pair">' + ''.join(pair) + '</div>')
    return f'''<section><div class="sub"><h2>{name}</h2><span>{n} задач</span></div>
    <div class="ranking">{''.join(columns)}</div>
    <div class="scale"><span>Первый файл</span><span>В тройке</span><span>В пятёрке</span></div>
    <div class="note"><strong>{num(result['delta'], 1, delta=True)} п. п.</strong>
    <span>Попадания в пятёрку · {result['base']['hit5']} → {result['candidate']['hit5']}</span></div>
    <div class="balance">Только у 0.18 — {result['wins']} · только у 0.17 — {result['losses']} · у обеих — {result['both']}</div></section>'''


def document(view):
    total = sum(v['n'] for v in view['held'].values())
    panels = ''.join(_side(name, view['held'][key]) for key, name in NAMES.items())
    logo = embedded(STATIC / 'rivet.svg', 'image/svg+xml')
    return f'''<!doctype html><html lang="ru"><meta charset="utf-8"><style>{typefaces()}{chart.STYLE}{STYLE}</style>
    <main class="paths"><header><div class="brand"><img src="{logo}" alt="">Rivet</div>
    <div class="lead"><span><i></i>Rivet 0.17</span><span><i class="new"></i>Rivet 0.18</span></div></header>
    <h1>Поиск файлов по описанию ошибки</h1>
    <p>Как часто в подсказках есть хотя бы один файл из исходного исправления</p>
    <div class="sides">{panels}</div>
    <footer><span>Поиск без модели на {total} отложенных задачах. Качество исправлений не оценивалось.</span>
    <code>Сводка {digest(view)[:12]}</code></footer></main></html>'''
