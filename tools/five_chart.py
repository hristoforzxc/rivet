"""A single figure for the five matched benchmarks. Inputs come from five_results."""

from __future__ import annotations

from hashlib import sha256
from html import escape
from struct import unpack
from zlib import crc32

from . import five_protocol as protocol, panel_chart as chart
from .panel_data import CLIENTS, canonical, digest
from .render_scorecard import STATIC, embedded, typefaces
from .scorecard import require

STYLE = """
main.five{padding:50px 64px 37px}
.five .lead{gap:24px}.five .brand small{font-size:20px}
.five .plots{margin:57px 0 34px}.five .plot{height:335px}
.five .labels span{font-size:16px}.five .labels{padding-top:14px}
.five .row{grid-template-columns:315px 100px repeat(5,1fr);column-gap:22px;min-height:76px}
.five .row.labels-grid{border-top:1.5px solid #bababd;min-height:69px;font-size:20px}
.five .row.labels-grid small{font-size:15.5px;margin-top:4px}.five .row.labels-grid{padding:10px 0}
.five .suite{font-size:22px}.five .suite small{font-size:17px}
.five .result{font-size:25px}.five .rail{height:6px;margin-top:5px}
.five .counts{font-size:20px}.five .row:last-of-type{border:0}
.five footer{margin-top:14px;gap:20px;line-height:1.4}.five footer code{white-space:nowrap}
.five .pending{margin:60px 0 36px}.pending p{margin-top:14px;font-size:22px;color:#56565e}
"""


def scope(view):
    count = f"{view['matched']} из {view['planned']}"
    if view['complete']:
        return f"{view['matched']} общих задач"
    return ('С пропусками' if view['closed'] else 'Промежуточно') + ' · ' + count


def _plots(view):
    values = [view['results'][name]['macro'] for name in CLIENTS]
    if any(s['matched'] == 0 for s in view['suites'].values()):
        require(all(r['accuracy'] is None for r in values), 'Unmatched headline')
        return ('<div class="pending"><h1>Результаты по наборам</h1>'
                '<p>Для среднего нужны общие результаты во всех пяти наборах. Прочерк означает, что данных пока нет.</p></div>')
    labels = ''.join('<span>' + name.replace(' Harness', '<br>Harness') + '</span>' for name in CLIENTS.values())
    bars = [chart._plot('Решено', 'Средняя доля верных ответов, %',
                        [v['accuracy'] for v in values], labels, cap=100),
            chart._plot('Стоимость', 'За задачу, центы США по токенам',
                        [100 * v['mean_usd'] for v in values], labels, digits=2),
            chart._plot('Время', 'В среднем на задачу, секунды',
                        [v['mean_seconds'] for v in values], labels, digits=2)]
    return '<div class="plots">' + ''.join(bars) + '</div>'


def _matrix(view):
    labels = ['<div>Набор</div>', '<div>Общих</div>', '<div class="our"><b>Rivet</b><small>v0.15–0.17</small></div>']
    for k in list(CLIENTS)[1:]:
        labels.append(f'<div>{CLIENTS[k]}<small>v{escape(view["versions"][k])}</small></div>')
    rows = ['<div class="row labels-grid">' + ''.join(labels) + '</div>']
    for key, name in protocol.NAMES.items():
        suite = view['suites'][key]
        cells = [f'<div class="suite">{name}<small>Rivet {escape(suite["version"])}</small></div>',
                 f'<div class="counts">{suite["matched"]} / {suite["planned"]}</div>']
        cells.extend(chart._cell(c, suite['clients'][c]['accuracy']) for c in CLIENTS)
        rows.append('<div class="row">' + ''.join(cells) + '</div>')
    return ''.join(rows)


def document(view):
    require(view['matched'] > 0 and list(view['suites']) == list(protocol.NAMES), 'Missing data for figure')
    missing = sum(v['pooled']['missing_usage'] for v in view['results'].values())
    detail = f'Вызовов без данных о токенах — {missing}.' if missing else 'Учтены все вызовы модели.'
    caption = 'Каждый набор даёт 20% среднего. Засчитаны и ответы без модели. ' + detail
    if any(not s['matched'] for s in view['suites'].values()):
        caption = 'В каждой строке учтены вопросы с оценками всех пяти харнессов.'
    logo = embedded(STATIC / 'rivet.svg', 'image/svg+xml')
    return f'''<!doctype html><html lang="ru"><meta charset="utf-8"><style>{typefaces()}{chart.STYLE}{STYLE}</style>
    <main class="five"><header><div class="brand"><img src="{logo}" alt="">Rivet</div>
    <div class="lead"><b>Пять наборов</b><span>{scope(view)}</span><div class="stamp">{escape(view['model'])}</div></div></header>
    {_plots(view)}{_matrix(view)}
    <footer><span>{caption}</span><code>Сводка {digest(view)[:12]}</code></footer></main></html>'''


def png_size(raw):
    """Check the complete PNG envelope, including each chunk's checksum, without Pillow."""
    require(raw.startswith(b'\x89PNG\r\n\x1a\n'), 'Invalid PNG signature')
    cursor, size, pixels = 8, None, 0
    while cursor + 12 <= len(raw):
        length, kind = unpack('>I4s', raw[cursor:cursor+8])
        end = cursor + 8 + length
        require(end + 4 <= len(raw) and crc32(raw[cursor+4:end]) == int.from_bytes(raw[end:end+4], 'big'),
                'Invalid PNG chunk')
        if kind == b'IHDR':
            require(cursor == 8 and length == 13, 'Invalid PNG header')
            size = unpack('>II', raw[cursor+8:cursor+16])
        elif kind == b'IDAT':
            pixels += length
        elif kind == b'IEND':
            require(size and size[0] == 2 * chart.WIDTH and size[1] > 0 and pixels > 0 and
                    not length and end + 4 == len(raw), 'Invalid PNG dimensions or ending')
            return size
        cursor = end + 4
    raise ValueError('Truncated PNG')


def provenance(view, html, markdown, png):
    def sha(data):
        return sha256(data).hexdigest()
    return canonical(dict(results=digest(view), protocol=view['protocol'],
                          manifests={name: row['manifest'] for name, row in view['studies'].items()},
                          html_sha256=sha(html.encode()), markdown_sha256=sha(markdown),
                          png_sha256=sha(png), dimensions=png_size(png))) + b'\n'
