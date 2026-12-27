"""Render the measured results to PNG with the bundled fonts and local Chrome."""
from base64 import b64encode
from html import escape
import json
from pathlib import Path

from .scorecard import DATA, ROOT, calculate, require

ASSETS = ROOT / 'docs' / 'images'
STATIC = ROOT / 'rivet' / 'static'


def embedded(path, mime):
    return 'data:' + mime + ';base64,' + b64encode(path.read_bytes()).decode('ascii')


def typefaces():
    css = ''
    for family, stem in (('Inter','inter'), ('Mono','jetbrains-mono')):
        for lang in ('latin','cyrillic'):
            url = embedded(STATIC / f'{stem}-{lang}.woff2', 'font/woff2')
            scope = 'unicode-range:U+0400-045F,U+0490-0491,U+04B0-04B1,U+2116;' if lang == 'cyrillic' else ''
            css += f'@font-face{{font-family:{family};src:url({url});font-weight:100 800;{scope}}}'
    return css


CSS = """
*{box-sizing:border-box}body{margin:0;background:#101317;color:#edf0f3;font:500 18px Inter,sans-serif;
 font-variant-numeric:tabular-nums;-webkit-font-smoothing:antialiased}
main{width:1280px;padding:46px 54px 38px;background:radial-gradient(ellipse at 7% -46%,#40301f 0,transparent 50%)}
header,footer,.group,.keys,.name,.brand,.key{display:flex;align-items:center}
header,footer,.group{justify-content:space-between}
.brand{gap:11px;font-weight:710;font-size:26px;letter-spacing:-1.2px}.brand img{width:33px;height:33px}
.version{font:500 16px Mono;color:#acb5c0;margin-left:2px;letter-spacing:0}
.code{font:500 16px Mono;color:#bdc5cd;letter-spacing:.025em}
h1{font-size:50px;font-weight:665;letter-spacing:-2.1px;line-height:1.13;margin:39px 0 12px}
h1 b{color:#ffbe72;font-weight:680}
p{margin:0;color:#b9c1cb;font-size:19px;line-height:1.45;letter-spacing:-.3px}
.board{margin:37px 0 28px}.matrix{display:grid;align-items:center;grid-template-columns:213px 1fr 1fr 107px;column-gap:24px}
.labels{color:#bcc4ce;font-size:17px}.labels .group{font-size:19px;color:#edf0f3}.group span{font-size:16px;color:#a6afbc}
.cells{display:grid;grid-template-columns:repeat(8,1fr);gap:5px}.ids .cells{font:500 15px Mono;text-align:center;color:#9da6b3}
.ids{padding:14px 0 10px}.record{border-top:1px solid #30353e;min-height:74px}
.name{font-weight:630;gap:10px;font-size:21px;letter-spacing:-.55px}.name span{font:450 15px Mono;color:#aab4bf;letter-spacing:-.4px}
.cells i{display:grid;place-content:center;height:36px;border-radius:4px;background:#222831;border:1px solid #323943;color:#84909e;font:550 19px Inter}
.cells .hit{background:#b2becd;border-color:transparent;color:#11181e}.current .hit{background:#ffbd70;color:#352513}
.score{text-align:right;white-space:nowrap}.record .score{font:540 21px Mono;color:#aab4bf;letter-spacing:-1px}
.score strong{color:#eef2f6;font:680 30px Inter;letter-spacing:-1px}.current .name,.current strong{color:#ffc47d}
.record:last-child{border-bottom:1px solid #30353e}.keys{gap:22px;font-size:16px;color:#bbc3ce}
.key{gap:9px}.key b{color:#ffbe72;font-size:18px}.key i{color:#abb4c1;font-style:normal}
footer{margin-top:24px;font:470 15px Mono;color:#99a5b3;border-top:1px solid #30353e;padding-top:20px}
.scope{color:#abb6c4;font-size:16px;line-height:1.5}
.suites{display:grid;align-items:center;grid-template-columns:350px repeat(3,1fr);column-gap:20px}
.suites .name{justify-content:flex-end}.suites .score{display:flex;gap:12px;align-items:center;justify-content:flex-end}
.suites .score strong{font-size:26px}.rail{width:106px;background:#29303a;height:9px;display:inline-block;border-radius:2px;overflow:hidden}
.rail i{height:100%;background:#b2becd;display:block}.current .rail i{background:#ffbd70}
.suites.record{min-height:79px}.suites.labels{padding-bottom:18px}.caption{font:500 16px Mono;color:#9eabb9}
.suites .score span{width:88px;text-align:right}.suites.record>div:first-child{font-size:20px;font-weight:570;letter-spacing:-.5px}
"""


def identify(label):
    name, version = label.rsplit(' ',1)
    return f'<div class="name">{escape(name)} <span>{escape(version)}</span></div>'


def document(schedule, title, subtitle, board, legend, foot):
    icon = embedded(STATIC / 'rivet.svg', 'image/svg+xml')
    limits = schedule['budget']
    return f'''<!DOCTYPE html><html lang="ru"><meta charset="utf-8"><style>{typefaces()}{CSS}</style>
    <main><header><div class="brand"><img src="{icon}">Rivet <span class="version">0.12.0</span></div>
    <span class="code">Hollow &nbsp;/&nbsp; {escape(schedule['model'])}</span></header>
    <h1>{title}</h1><p>{subtitle}</p><div class="board">{board}</div>{legend}
    <footer><span>{limits['seconds']} с · до {limits['calls']} вызовов · {limits['output_per_call']} токенов на ответ</span>
    <span>{foot}</span></footer></main></html>'''


def python_board(schedule, results):
    plan = schedule['plans']['python']
    records = [json.loads(line) for line in (DATA/'python.jsonl').read_bytes().splitlines()]
    hits = {(r['task'],r['product']): r['status']=='pass' for r in records if r['status']!='infra'}
    sections = []
    for suite, label in [('humaneval','HumanEval'),('mbpp','MBPP')]:
        names = [task['task'] for task in plan['tasks'] if task['suite']==suite]
        sections.append((names, label))
    labels = ''.join(f'<div class="group">{label}<span>{len(ids)} задач</span></div>' for ids,label in sections)
    board = f'<div class="matrix labels"><div>Участник</div>{labels}<div class="score">Решено</div></div>'
    numbers = ''
    for names, _ in sections:
        numbers += '<div class="cells">' + ''.join(f'<span>{int(n.split("-")[-1])}</span>' for n in names) + '</div>'
    board += f'<div class="matrix ids"><div></div>{numbers}</div>'
    for name, stat in results['products'].items():
        kind = 'current' if name == 'rivet' else ''
        board += f'<div class="matrix record {kind}">' + identify(schedule['clients'][name])
        for names, _ in sections:
            cells = ['<i class="hit">✓</i>' if hits[t,name] else '<i>–</i>' for t in names]
            board += '<div class="cells">' + ''.join(cells) + '</div>'
        board += f'<div class="score"><strong>{stat["passed"]}</strong> / {stat["matched"]}</div></div>'
    rivet = results['products']['rivet']
    title = f'Rivet решил <b>{rivet["passed"]} из {rivet["matched"]}</b> задач Python'
    subtitle = 'Лучший результат в этой выборке по числу решений.' if results['strict_lead'] else 'Парное сравнение на одной выборке.'
    subtitle += ' Одна модель, одинаковые лимиты и общий судья.'
    legend = '''<div class="group"><div class="keys"><span class="key"><b>✓</b> Все тесты пройдены</span>
       <span class="key"><i>–</i> Не решено</span></div><span class="scope">Столбцы подписаны номерами задач</span></div>'''
    return document(schedule, title, subtitle, board, legend, 'План ' + plan['id'][:12])


def comparisons(schedule, studies):
    clients = ['rivet', 'freehand', 'opencode']
    board = '<div class="suites labels"><div>Выборка</div>'
    for name in clients:
        board += '<div class="current">' + identify(schedule['clients'][name]) + '</div>' if name=='rivet' else identify(schedule['clients'][name])
    board += '</div>'
    rows = [('HumanEval',studies['python']['suites']['humaneval']), ('MBPP',studies['python']['suites']['mbpp'])]
    rows += [(schedule['plans'][k]['title'], studies[k]) for k in ('evaluation', 'reserve', 'projects')]
    for label, measure in rows:
        board += f'<div class="suites record"><div>{escape(label)}</div>'
        for name in clients:
            stat = measure['products'][name]
            wins, total = stat['passed'],stat['matched']
            width = 100 * wins / total
            cls = 'current' if name=='rivet' else ''
            board += f'''<div class="score {cls}"><div class="rail"><i style="width:{width}%"></i></div>
              <span><strong>{wins}</strong>/{total}</span></div>'''
        board += '</div>'
    lead = sum(row['strict_lead'] for _,row in rows)
    ties = sum(row['products']['rivet']['passed'] == max(row['products'][n]['passed'] for n in clients)
               and not row['strict_lead'] for _,row in rows)
    title = 'Сколько задач решил каждый агент'
    subtitle = f'Rivet опередил обоих соперников в {lead} из {len(rows)} выборок. Первое место с равным счётом — {ties}.'
    note = '<div class="scope">Каждая строка — отдельная выборка. Учитывается первая попытка без инфраструктурного сбоя.</div>'
    return document(schedule, title, subtitle, board, note, 'Один клиент за раз')


def render():
    from playwright.sync_api import sync_playwright
    schedule, results = calculate()
    pages = {'python-results': python_board(schedule, results['python'])}
    if len(results) == len(schedule['plans']):
        pages['benchmark-results'] = comparisons(schedule,results)
    ASSETS.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel='chrome', headless=True)
        try:
            page = browser.new_page(viewport={'width':1280,'height':1050}, device_scale_factor=1.5, offline=True)
            for name, content in pages.items():
                page.set_content(content)
                page.evaluate('document.fonts.ready')
                overflow = page.evaluate('''[...document.querySelectorAll('main *')]
                    .filter(el => el.clientWidth && el.scrollWidth > el.clientWidth + 1)
                    .map(el => [el.className, el.scrollWidth - el.clientWidth])''')
                require(not overflow, f'Text exceeds layout: {overflow}')
                page.locator('main').screenshot(path=ASSETS / (name+'.png'))
                print(name)
        finally:
            browser.close()


if __name__ == '__main__':
    render()
