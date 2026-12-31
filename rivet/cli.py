"""Rivet's terminal, one-shot and local IDE entry points."""

import argparse
import json
import os
import re
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path
from textwrap import indent
from time import monotonic


_HELP = """◈  Rivet  ·  Работа с кодом

  python -m rivet [-C ПАПКА] [--check] [--suite] [--apply] [--json] [ЗАДАЧА]
  python -m rivet [-C ПАПКА] --save-draft ФАЙЛ [--check] [--json] ЗАДАЧА
  python -m rivet [-C ПАПКА] --restore ФАЙЛ [--apply] [--json]
  python -m rivet [-C ПАПКА] --repair ФАЙЛ.py --examples ПРИМЕРЫ.py [--apply] [--json]
  python -m rivet --answer [--image ФАЙЛ] [--skill ИМЯ] [--check] [--json] ВОПРОС
  python -m rivet --local [--json] ВОПРОС
  python -m rivet --local-first [--check] [--json] ВОПРОС
  python -m rivet [-C ПАПКА] --test [--json]
  python -m rivet [-C ПАПКА] --ide [--no-open] [--port ПОРТ]

  Без задачи откроется диалог. Если ввод перенаправлен, Rivet прочитает
  его целиком как одну задачу. В диалоге: /multi — несколько строк,
  /send — отправить, /run путь.py — запустить файл черновика в копии,
  /mode — режим проверок, /trace — ход задачи, /checks — результаты.
  Ctrl+C — прервать задачу. /help — все команды.

  -C ПАПКА    Корень проекта. По умолчанию — текущая папка.
  --answer    Отдельный ответ без просмотра проекта. С --check доступен Python.
  --local     Вычислить по тексту без модели и запуска кода из вопроса.
              Если ответа нет, код выхода 1. С --json видны промежуточные данные.
  --local-first  Сначала решить локально. Если данных мало, отправить вопрос модели.
  --image     Передать модели указанный PNG, JPEG или WebP до 12 МиБ.
  --skill     Выбор для --answer. Доступны auto, calculate, choose, plan, recall,
              read-chart, repair-python, trace-python, trace-state, constrained-writing,
              infer-examples.
  --check     Разрешить агенту запускать проверки Python в копии проекта.
  --suite     Включить --check и запустить тесты проекта (unittest) в копии.
              При сбое проверки код выхода 1, правки остаются в выводе.
  --test      Запустить тесты unittest в копии проекта без обращения к модели.
  --apply     Записать правки после ответа. Без флага — только просмотр.
              С --suite запись требует успешной проверки и пройденных тестов.
  --save-draft ФАЙЛ   Сохранять черновик после каждой правки. Новый файл вне проекта.
  --restore ФАЙЛ      Показать сохранённый черновик без вызова модели или запуска кода.
                      Для записи в проект нужен --apply. Проверьте содержимое файла.
  --repair ФАЙЛ.py    Подобрать одну правку по примерам без вызова модели.
  --examples ФАЙЛ.py  Проверки assert для --repair. Оба пути задаются от корня проекта.
                      Доступны --save-draft и --apply. По умолчанию показывается разница.
  --json      Один объект JSON: ответ, правки, ход задачи (trace), проверки, error.
  --ide       Открыть задачи агента и редактор в браузере.
  --no-open   Запустить сервер без открытия браузера.
  --port      Порт сервера, от 0 до 65535. 0 — выбрать свободный.
  -h, --help  Показать эту справку.

Примеры
  python -m rivet -C . --suite "Исправь разбор пустой строки"
  Get-Content -Raw -Encoding UTF8 task.txt | python -m rivet --json
  python -m rivet --ide --port 8080"""

_COMMANDS = """  /mode          Режим следующей задачи: off, check или suite.
  /multi    /m   Ввести несколько строк до /send. Отменить — /cancel.
  /history       Показать задачи. Повторить по номеру — /1, /2, …
  /clear         Начать диалог заново.
  /diff          Ещё раз показать правки.
  /trace         Показать шаги последней задачи и время от её начала.
  /checks        Показать проверки агента и тесты проекта без повторного запуска.
  /test          Запустить тесты проекта с учётом черновика. Без запроса к модели.
  /run путь.py   Запустить черновик в копии. Если изменён один .py, путь не нужен.
  /apply    /a   Записать правки на диск.
  /discard  /d   Отбросить черновик.
  /undo     /u   Отменить последнюю запись на диск.
  /exit     /q   Выйти без записи черновика."""

_MODES = {
    'off': 'агент не запускает Python',
    'check': 'проверки агента в копии проекта',
    'suite': 'проверки агента и unittest в копии проекта',
}

_EVENT_LABELS = {
    'status': 'Агент', 'read': 'Чтение', 'edit': 'Правка', 'missing_file': 'Поиск',
    'search': 'Поиск', 'files': 'Файлы',
    'observe': 'Запуск', 'check': 'Проверка', 'check_passed': 'Проверка', 'check_failed': 'Проверка',
    'suite': 'unittest', 'suite_passed': 'unittest', 'suite_failed': 'unittest',
    'review': 'Сверка', 'direct_review': 'Сверка', 'consumer': 'Пример', 'challenge': 'Проверка',
    'regression_review': 'Сверка', 'probe_skipped': 'Пример',
    'replay': 'Повтор', 'regression': 'Регрессия', 'error': 'Ошибка',
}

_FAILURES = {
    'config': 'Проверьте настройки подключения и зависимости клиента.',
    'auth': 'Нет доступа к модели. Проверьте настройки подключения и совместимость клиента.',
    'transport': 'Не удалось связаться с сервером. Проверьте соединение.',
    'rate': 'Превышена частота запросов. Повторите чуть позже.',
    'quota': 'Квота исчерпана. Проверьте баланс и лимиты аккаунта.',
    'timeout': 'Время ожидания истекло. Попробуйте сократить задачу.',
    'budget': 'Лимит запросов исчерпан. Разделите задачу на части.',
    'protocol': 'Сервер вернул неполный или некорректный ответ.',
    'cancelled': 'Запрос отменён.',
}


def _model_label():
    from .provider import EFFORT, MODEL

    effort = 'по умолчанию' if EFFORT is None else EFFORT
    return f'Hollow · {MODEL} · усилие: {effort}'


def provider_error(exc):
    """Use the same public diagnostics in the terminal and browser, including on reload."""
    if exc.reason == 'http_403':
        message = 'Доступ запрещён (HTTP 403). Проверьте права доступа и совместимость клиента.'
    elif exc.kind == 'config' and exc.reason == 'missing_key':
        message = 'Не задан ключ для прямого подключения (missing_key).'
    else:
        message = _FAILURES.get(exc.kind, 'Не удалось получить ответ от модели.')
    return f'{_model_label()} — {message}'


class _Problem(Exception):
    def __init__(self, message, code=2, kind='usage'):
        super().__init__(message)
        self.code = code
        self.kind = kind


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse includes arbitrary argument values in its default diagnostics.
        if message.startswith('argument -C:'):
            raise _Problem('Укажите папку после -C.')
        if message.startswith('argument --port:'):
            raise _Problem('После --port нужно целое число от 0 до 65535.')
        raise _Problem('Неизвестный параметр. Перед задачей, начинающейся с дефиса, поставьте --.')


def _parse(argv):
    parser = _Parser(add_help=False, allow_abbrev=False)
    parser.add_argument('-h', '--help', action='store_true')
    parser.add_argument('-C', dest='root', default='.')
    parser.add_argument('--port', type=int)
    parser.add_argument('--skill')
    parser.add_argument('--image')
    parser.add_argument('--save-draft')
    parser.add_argument('--restore')
    parser.add_argument('--repair')
    parser.add_argument('--examples')
    for name in ('answer', 'local', 'local-first', 'check', 'suite', 'test', 'apply', 'json', 'ide', 'no-open'):
        parser.add_argument('--' + name, action='store_true')
    parser.add_argument('task', nargs='*')
    args = parser.parse_args(argv)
    if args.local and (args.image is not None or args.skill is not None or args.check):
        raise _Problem('Для --local передайте текст вопроса без --image, --skill и --check.')
    if args.local_first and (args.local or args.image is not None or args.skill not in (None, 'auto')):
        raise _Problem('Для --local-first передайте текст вопроса без --local, --image и явного выбора навыка.')
    if args.image is not None or args.skill is not None or args.local or args.local_first:
        args.answer = True
    if args.repair is not None or args.examples is not None:
        if (args.answer or args.restore is not None or args.task or args.check or args.suite or args.test or args.ide
                or not args.repair or not args.examples or not args.repair.lower().endswith('.py') or
                not args.examples.lower().endswith('.py') or
                args.repair.replace('\\', '/').casefold() == args.examples.replace('\\', '/').casefold()):
            raise _Problem('Для --repair и --examples нужны два разных файла .py. Допустимы -C, --save-draft, --apply и --json.')
    if args.restore is not None and (not args.restore or args.task or args.answer or args.check or args.suite
                                     or args.test or args.ide or args.save_draft is not None):
        raise _Problem('Для --restore укажите файл. Допустимы только -C, --json и --apply.')
    if args.save_draft is not None and (not args.save_draft or args.answer or args.test or args.ide):
        raise _Problem('Для --save-draft укажите новый файл и разовую задачу для проекта.')
    if args.answer and (args.suite or args.test or args.apply or args.ide):
        raise _Problem('Для --answer недоступны --apply, --suite, --test и --ide.')
    if args.skill is not None:
        from .answer import SKILLS
        if args.skill not in ('auto', *SKILLS):
            raise _Problem('Неизвестный навык. Доступные варианты перечислены в --help.')
    args.check = args.check or args.suite
    if args.port is not None and not 0 <= args.port <= 65535:
        raise _Problem('Порт должен быть в диапазоне от 0 до 65535.')
    if not args.ide and (args.port is not None or args.no_open):
        raise _Problem('Параметры --no-open и --port работают только с --ide.')
    if args.test and (args.ide or args.check or args.apply or args.task):
        raise _Problem('Для --test доступны только -C и --json.')
    if args.ide and (args.task or args.check or args.apply or args.json):
        raise _Problem('Для --ide доступны только -C, --port и --no-open.')
    return args


def _project(path):
    if not path.strip():
        raise _Problem('Укажите папку после -C.')
    try:
        root = Path(path).expanduser().resolve(strict=True)
        if not root.is_dir():
            raise _Problem('После -C укажите папку проекта, а не файл.')
        return root
    except (ValueError, RuntimeError, OSError) as exc:
        raise _Problem('Папка проекта недоступна. Проверьте путь после -C.') from exc


def _pipe():
    try:
        if hasattr(sys.stdin, 'buffer'):
            # Windows pipes may report the system code page even for UTF-8 data.
            data = sys.stdin.buffer.read()
            if data.startswith((b'\xff\xfe', b'\xfe\xff')):
                text = data.decode('utf-16')
            else:
                try:
                    text = data.decode('utf-8-sig')
                except UnicodeDecodeError:
                    text = data.decode(sys.stdin.encoding or 'utf-8')
        else:
            text = sys.stdin.read()
    except (OSError, UnicodeError) as exc:
        raise _Problem('Не удалось прочитать задачу. Передайте текст в кодировке UTF-8.') from exc
    if '\0' in text:
        raise _Problem('На входе двоичные данные. Передайте задачу как текст в кодировке UTF-8.')
    return text.removeprefix('\ufeff').replace('\r\n', '\n').rstrip('\r\n')


@contextmanager
def _colors(tty):
    if not tty or os.getenv('NO_COLOR') is not None or os.getenv('TERM') == 'dumb':
        yield False
    elif os.name == 'nt' and sys.stdout is sys.__stdout__:
        import ctypes
        import msvcrt

        console = ctypes.windll.kernel32
        handle = ctypes.c_void_p(msvcrt.get_osfhandle(sys.stdout.fileno()))
        mode = ctypes.c_ulong()
        if not console.GetConsoleMode(handle, ctypes.byref(mode)):
            yield False
            return
        vt_processing = 0x0004
        enabled = console.SetConsoleMode(handle, mode.value | vt_processing)
        try:
            yield bool(enabled)
        finally:
            if enabled and not mode.value & vt_processing:
                console.SetConsoleMode(handle, mode.value)
    else:
        yield True


_AMBER = '1;38;2;255;185;100'
_COPPER = '38;2;223;148;96'
_MUTED = '38;2;165;157;148'
_ADD = '38;2;134;210;166'
_REMOVE = '38;2;255;143;125'
_HUNK = re.compile(r'^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@')
_CONTROL = re.compile(r'[\x00-\x08\x0b-\x1f\x7f-\x9f]')
_CSI = re.compile(r'(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]')
# Logs can contain a printed header or environment assignment. Redact the
# rest of that line, including quoted values with spaces. Never rewrite edits.
_SECRET = re.compile(r'\b(?:bearer[ \t]+|(?:[\w-]{1,64}[_-])?(?:authorization|api[_-]?key|token|password|secret)'
                     r'''['"]?[ \t]*[:=][ \t]*).+''', re.I)


def _clean(text):
    """Render control characters from files or model output as literal text."""
    return _CONTROL.sub(lambda m: f'\\x{ord(m[0]):02x}', text.replace('\r\n', '\n'))


def _redact(text):
    # Color can split a key anywhere, including between its name and '='.
    # Keep unmasked diagnostics intact for JSON and escape controls on display.
    masked, count = _SECRET.subn('[скрыто]', _CSI.sub('', text))
    return masked if count else text


def _diagnostic(result):
    """Copy a test, probe or script result before displaying or saving it."""
    return {key: _redact(value) if key in ('code', 'output') and isinstance(value, str) else value
            for key, value in result.items()}


def _suite_problem(reply):
    suite = reply.get('suite')
    if not suite:
        return 'Нет результата unittest. Проверьте, что в проекте есть тесты test*.py.'
    if suite.get('ok') is not True:
        return 'Тесты проекта (unittest) не пройдены. Проверьте вывод тестов.'
    if reply.get('verified') is not True:
        return 'Тесты unittest прошли, но проверка последней версии черновика не подтверждена.'
    return None


class _Display:
    def __init__(self, tty, color, mode='off'):
        self.tty = tty
        self.color = color
        self.mode = mode
        self.trace = []

    def paint(self, text, shade=_MUTED):
        return f'\033[{shade}m{text}\033[0m' if self.color and text else text

    def banner(self, root, dialog, apply):
        mode = f'{self.mode}  ·  {_MODES[self.mode]}'
        if apply:
            mode += '  ·  запись после проверки' if self.mode == 'suite' else '  ·  запись на диск'
        print('\n  ' + self.paint('◈  Rivet', _AMBER) + self.paint(f'   {_model_label()}'))
        print('     ' + _clean(str(root)))
        print(self.paint('     ' + mode, _COPPER))
        if dialog:
            print(self.paint('     /mode  проверки    /trace  ход задачи    /m  несколько строк'))
            print(self.paint('     /?  команды        /q  выход             Ctrl+C  прервать задачу'))
        else:
            print(self.paint('     Ctrl+C  прервать задачу'))
        print()

    def start(self):
        self.trace.clear()
        self.started = monotonic()

    def event(self, event):
        # Only retain the public progress fields. Ignore any provider metadata or clocks.
        if not event.get('text'):
            return
        item = dict(kind=_clean(event.get('kind', 'status')),
                    text=_clean(_redact(event['text'])),
                    elapsed=round(monotonic() - self.started, 3))
        self.trace.append(item)
        if self.tty:
            self._step(item, compact=True)

    def _step(self, item, *, compact=False):
        kind = item['kind']
        label = _EVENT_LABELS.get(kind, 'Шаг')
        shade = _COPPER
        if kind in ('error', 'regression') or kind.endswith('_failed'):
            shade = _REMOVE
        elif kind.endswith('_passed'):
            shade = _ADD
        prefix = f"  {item['elapsed']:6.2f} с  "
        text = ' '.join(item['text'].split())
        if compact:
            width = max(16, shutil.get_terminal_size().columns - len(prefix) - 12)
            if len(text) > width:
                text = text[:width - 1] + '…'
        print(self.paint(prefix) + self.paint(f'{label:<10}  ', shade) + text, flush=True)

    def show_trace(self):
        if not self.trace:
            print('  Пока нет шагов. Введите задачу.')
            return
        print(self.paint('  Ход последней задачи  ·  время от начала', _AMBER))
        for item in self.trace:
            self._step(item)

    def answer(self, reply, *, dialog=False):
        text = _clean(reply['answer'])
        if self.tty:
            print('\n  ' + self.paint('◈  Ответ', _AMBER))
            print(indent(text, '  '))
            incoming = reply['input'] if reply['input'] is not None else 'неизвестно'
            outgoing = reply['output'] if reply['output'] is not None else 'неизвестно'
            summary = (f"{reply['elapsed']:.1f} с  ·  Вызовы: {reply['calls']}  ·  "
                       f"Токены: ↑ {incoming}  ↓ {outgoing}  ·  Файлов с правками: {len(reply['changes'])}")
            print(self.paint('  ' + summary))
            if self.mode == 'check' and reply['verified']:
                print(self.paint('  Проверки пройдены', _ADD))
            elif self.mode == 'check':
                checks = {'stale': 'После правки проверку не повторяли', 'failed': 'Проверки не пройдены',
                          'not_run': 'Проверки не запускались'}
                print(self.paint('  ' + checks.get(reply.get('verification'), 'Нет успешной проверки'),
                                 _REMOVE if reply.get('verification') == 'failed' else _COPPER))
        elif text:
            print(text)
        if reply.get('checks') and (self.tty or self.mode == 'suite'):
            self.show_checks(reply['checks'], details='hint' if dialog else 'failed')
        if self.mode == 'suite':
            if suite := reply.get('suite'):
                self.show_tests(suite, 'Тесты проекта', details=False)
            if dialog and (problem := _suite_problem(reply)):
                print(self.paint('  ' + problem, _REMOVE))
                print(self.paint('  /checks  результаты    /test  повторить тесты', _COPPER))
        self.diff(reply['changes'])

    def show_tests(self, result, source, *, details=True):
        status = 'пройдены' if result['ok'] else 'не пройдены'
        label = f'  {source}  ·  unittest  ·  {status}'
        if counts := result.get('summary'):
            label += f"  ·  тестов: {counts['run']}"
            for key, title in (('failures', 'провалов'), ('errors', 'ошибок'), ('skipped', 'пропусков'),
                               ('expected_failures', 'ожидаемых сбоев'), ('unexpected_successes', 'неожиданных успехов')):
                if counts.get(key):
                    label += f"  ·  {title}: {counts[key]}"
        print(self.paint(label, _ADD if result['ok'] else _REMOVE))
        if location := result.get('location'):
            print(self.paint(f"  ↳  {_clean(location['path'])}:{location['line']}", _AMBER))
        if result['output'] and (details or not result['ok'] or not counts):
            print(indent(_clean(result['output']).rstrip('\n'), '  '))

    def show_checks(self, checks, *, details='all'):
        if not checks:
            print('  Нет данных о проверках последней задачи.')
            return
        total = checks['passed'] + checks['failed'] + checks['stale']
        summary = f"  Проверки агента  ·  пройдено: {checks['passed']}  ·  ошибок: {checks['failed']}"
        if checks['regressions']:
            summary += f" (регрессий: {checks['regressions']})"
        summary += f"  ·  устарело: {checks['stale']}"
        print(self.paint(summary, _REMOVE if checks['failed'] else _COPPER if checks['stale'] else _ADD))

        items = checks['items'][:6]
        if details == 'hint':
            hint = '    /checks  код и диагностика'
            if len(items) < total:
                hint += f'  ·  доступно {len(items)} из {total}'
            print(self.paint(hint, _COPPER))
            return
        if details == 'failed':
            if not checks['failed']:
                return
            items = [item for item in items if item['status'] == 'failed']
        if len(items) < total:
            suffix = '  ·  только ошибки' if details == 'failed' else ''
            print(self.paint(f'    Показано {len(items)} из {total}' + suffix))
        for index, item in enumerate(items, 1):
            if item['status'] == 'failed':
                label, shade = 'Регрессия' if item['regression'] else 'Ошибка', _REMOVE
                if item['regression'] and isinstance(item.get('passed_before_edits'), bool):
                    when = 'до правок' if item['passed_before_edits'] else 'только в более раннем черновике'
                    label += f': проверка проходила {when}'
            elif item['status'] == 'stale':
                label, shade = 'Устарела после правок', _COPPER
            else:
                label, shade = 'Пройдена', _ADD
            print(self.paint(f'    {index:02}  {label}', shade))
            print(indent(_clean(item['code']).rstrip('\n'), '        '))
            if item['status'] == 'failed' and item['output']:
                print(indent(_clean(item['output']).rstrip('\n'), '        │ '))

    def diff(self, changes):
        for index, change in enumerate(changes, 1):
            patch = _clean(change['diff'])
            if not self.tty:
                if patch:
                    print(patch.rstrip('\n'))
                continue
            path = _clean(change['path'])
            label = '  ·  новый файл' if change['before'] is None else ''
            print('\n  ' + self.paint(f'{index:02}  {path}', _AMBER) + self.paint(label))
            old = new = None
            for line in patch.split('\n'):
                if match := _HUNK.match(line):
                    old, new = map(int, match.groups())
                    print(self.paint('      ' + line, _COPPER))
                elif old is not None and line and line[0] in '+- ':
                    sign = line[0]
                    left = '' if sign == '+' else str(old)
                    right = '' if sign == '-' else str(new)
                    gutter = self.paint(f'  {left:>4} {right:>4} │ ')
                    if sign != ' ':
                        line = self.paint(line, _ADD if sign == '+' else _REMOVE)
                    print(gutter + line)
                    old += sign != '+'
                    new += sign != '-'
                elif line and not line.startswith(('--- ', '+++ ')):
                    print(self.paint('      ' + line))


def _ask(root, task, display, history=(), *, save_draft=None):
    from .agent import solve
    from .drafts import DraftError, Recorder
    from .provider import Failure
    from .workspace import Workspace

    display.start()
    try:
        work = Workspace(root)
        options = {'suite': True} if display.mode == 'suite' else {}
        emit = display.event
        if save_draft is not None:
            try:
                recorder = Recorder(work, save_draft)
            except (ValueError, OSError, RuntimeError) as exc:
                raise _Problem('Укажите новый файл в существующей папке вне проекта.', 2, 'draft') from exc
            emit = recorder.wrap(emit)
        result = solve(work, task, execute=display.mode != 'off', emit=emit, history=list(history), **options)
        if save_draft is not None:
            recorder.save()
        reply = {**result, 'answer': _redact(result['answer']), 'changes': work.changes(),
                 'elapsed': round(monotonic() - display.started, 3)}
        if checks := reply.get('checks'):
            reply['checks'] = {**checks, 'items': [_diagnostic(item) for item in checks['items']]}
        if suite := reply.get('suite'):
            reply['suite'] = _diagnostic(suite)
        return work, reply
    except DraftError as exc:
        raise _Problem('Не удалось обновить черновик. Изменения не применены.', 1, 'draft') from exc
    except Failure as exc:
        kind = exc.kind if exc.kind in _FAILURES else 'provider'
        raise _Problem(provider_error(exc), 130 if kind == 'cancelled' else 1, kind) from exc
    except (ValueError, OSError) as exc:
        raise _Problem('Проверьте задачу и доступ к файлам проекта.', 1, 'workspace') from exc


def _save(work, *, undo=False):
    try:
        if undo:
            work.undo()
        else:
            work.apply()
    except (ValueError, OSError) as exc:
        action = 'отменить запись' if undo else 'применить правки'
        raise _Problem(f'Не удалось {action}. Проверьте, не изменились ли файлы и права доступа.',
                       1, 'workspace') from exc


def _multiline():
    print('  /send на отдельной строке — отправить, /cancel — отменить.')
    lines = []
    while True:
        line = input('  │ ')
        if line == '/send':
            return '\n'.join(lines)
        if line == '/cancel':
            return ''
        lines.append(line)


def _preview(work, scripts, path, display):
    if not scripts:
        print('  В черновике нет изменённых файлов .py.')
        return
    if not path:
        if len(scripts) > 1:
            print('  Выберите файл черновика:')
            for name in scripts:
                print('    /run ' + _clean(name))
            return
        path = scripts[0]
    elif path not in scripts:
        print('  Укажите точный путь к изменённому файлу .py из черновика.')
        return

    from .preview import run_python

    try:
        result = _diagnostic(run_python(work, path))
    except (ValueError, OSError) as exc:
        raise _Problem('Не удалось запустить файл черновика.', 1, 'workspace') from exc
    status = 'выполнено' if result['ok'] else 'ошибка'
    print(display.paint(f'  Черновик  ·  {_clean(path)}  ·  {status}', _ADD if result['ok'] else _REMOVE))
    if result['output']:
        print(indent(_clean(result['output']).rstrip('\n'), '  '))


def _project_tests(root, display, draft=None):
    from .preview import run_tests
    from .workspace import Workspace

    try:
        result = _diagnostic(run_tests(draft if draft is not None else Workspace(root)))
    except (ValueError, OSError) as exc:
        raise _Problem('Не удалось запустить тесты. Проверьте доступ к проекту и размер файлов.', 1, 'workspace') from exc
    if display:
        source = 'Черновик' if draft is not None else 'Сохранённые файлы'
        display.show_tests(result, source)
    return result


def _dialog(root, display):
    try:
        import readline  # noqa: F401 — optional arrow-key editing outside Windows
    except ImportError:
        pass  # Windows provides its own console line editor.

    history = []
    last_checks = last_suite = None
    # Each turn owns an overlay. Dropping a draft must not drop the previous undo.
    pending = last_write = None
    while True:
        try:
            if pending:
                scripts = [c['path'] for c in pending[1] if Path(c['path']).suffix.lower() == '.py']
                prompt = '\n  /diff  посмотреть    /test  тесты'
                if scripts:
                    prompt += '    /run  запуск' if len(scripts) == 1 else '    /run путь.py  запуск'
                prompt += '\n  /a  применить        /d  отбросить'
                print(display.paint(prompt, _COPPER))
            line = input('  › ')
            cmd = line.strip().lower()
            if not cmd:
                continue
            if cmd in ('/exit', '/q', '/quit'):
                break
            if cmd in ('/help', '/?'):
                print(_COMMANDS)
                continue
            if cmd.split(maxsplit=1)[0] == '/mode':
                mode = cmd[len('/mode'):].strip()
                if mode in _MODES:
                    display.mode = mode
                else:
                    for name, description in _MODES.items():
                        print(f'  /mode {name:<5}  {description}')
                print(f'  Следующая задача: {display.mode}  ·  {_MODES[display.mode]}')
                continue
            if cmd == '/trace':
                display.show_trace()
                continue
            if cmd == '/history':
                for i, turn in enumerate(history[::2], 1):
                    print(f"  /{i}  " + ' '.join(_clean(turn['content']).split()))
                if not history:
                    print('  История пуста.')
                continue
            if cmd == '/checks':
                if last_checks or not last_suite:
                    display.show_checks(last_checks)
                if last_suite:
                    display.show_tests(last_suite, 'Тесты проекта')
                continue
            if cmd == '/test':
                _project_tests(root, display, pending[0] if pending else None)
                continue
            run = re.fullmatch(r'/run(?:\s(.*))?', line.lstrip(), re.I)
            if run or cmd in ('/apply', '/a', '/discard', '/d', '/diff'):
                if not pending:
                    print('  Нет правок для просмотра.')
                elif run:
                    _preview(pending[0], scripts, run[1], display)
                elif cmd == '/diff':
                    display.diff(pending[1])
                elif cmd in ('/discard', '/d'):
                    pending = None
                    print('  Черновик отброшен.')
                else:
                    _save(pending[0])
                    last_write, pending = pending[0], None
                    print('  Правки записаны. Отменить — /undo.')
                continue
            if pending:
                print('  Сначала примените или отбросьте правки.')
                continue
            if cmd in ('/undo', '/u'):
                if last_write is None:
                    print('  Пока нечего отменять.')
                else:
                    _save(last_write, undo=True)
                    last_write = None
                    print('  Последняя запись отменена.')
                continue
            if cmd == '/clear':
                history.clear()
                display.trace.clear()
                last_checks = last_suite = None
                print('  Новый диалог.')
                continue
            if cmd in ('/multi', '/m'):
                line = _multiline()
                if not line.strip():
                    continue
            elif re.fullmatch(r'/[1-9][0-9]{0,6}', cmd):
                index = (int(cmd[1:]) - 1) * 2
                if index >= len(history):
                    print('  Такого номера нет. Список задач — /history.')
                    continue
                line = history[index]['content']
                print(display.paint(indent(_clean(line), '  │ ')))
            elif cmd.startswith('/'):
                print('  Неизвестная команда. Справка — /help.')
                continue

            # The new trace starts even if this attempt fails or is cancelled.
            last_checks = last_suite = None
            work, reply = _ask(root, line, display, history)
            last_checks = reply.get('checks')
            last_suite = reply.get('suite')
            history.extend([{'role': 'user', 'content': line},
                            {'role': 'assistant', 'content': reply['answer']}])
            if reply['changes']:
                pending = work, reply['changes']
            display.answer(reply, dialog=True)
            print()
        except EOFError:
            print()
            break
        except KeyboardInterrupt:
            # A deferred SIGINT can arrive after the transaction but before the
            # dialog has consumed its result. Each turn owns a fresh workspace.
            if pending and pending[0].can_undo:
                last_write, pending = pending[0], None
                print('\n  Правки уже записаны. Отменить — /undo.')
            elif last_write is not None and not last_write.can_undo:
                last_write = None
                print('\n  Последняя запись отменена.')
            else:
                print('\n  Отменено. Для выхода — /q.')
        except _Problem as exc:
            print(display.paint('  ' + str(exc), _REMOVE))
    if pending:
        print('  Черновик отброшен.')


def _local(question, machine, report):
    from . import calculation

    if len(question) > 48_000:
        raise _Problem('Для --local укажите вопрос длиной до 48 000 символов.')
    item = calculation.for_prompt(question)
    report.update(model=None, usage={'calls': 0, 'input_tokens': 0, 'output_tokens': 0, 'computations': 0},
                  answer=None if item is None else item.value,
                  calculation=None if item is None else {'method': item.method, 'facts': item.facts})
    if item is None:
        raise _Problem('Для этого вопроса нет подходящего локального вычисления.', 1, 'unavailable')
    if item.value is None:
        raise _Problem('Есть промежуточные данные. Для однозначного ответа их недостаточно.', 1, 'partial')
    if not machine:
        print(_clean(item.value))


def _direct(args, report):

    if not args.task and sys.stdin.isatty():
        raise _Problem('Укажите вопрос или передайте его через stdin.')
    question = ' '.join(args.task) if args.task else _pipe()
    if not question.strip() or len(question) > 500_000 or '\0' in question:
        raise _Problem('Укажите непустой вопрос длиной до 500 000 символов.')
    if args.local:
        return _local(question, args.json, report)
    from .answer import MAX_IMAGE, answer
    from .provider import Failure, MODEL

    image = None
    if args.image is not None:
        try:
            path = _project(args.root) / args.image
            if not path.is_file():
                raise ValueError
            with path.open('rb') as file:
                image = file.read(MAX_IMAGE + 1)
        except (OSError, ValueError) as exc:
            raise _Problem('Не удалось прочитать изображение.') from exc
    report.update(trace=[], model=MODEL, requested_effort=None)
    try:
        result = answer(question, image=image, compute=args.check, local_first=args.local_first,
                        skill=args.skill or 'auto', emit=report['trace'].append)
    except Failure as exc:
        raise _Problem(provider_error(exc), 1, exc.kind) from exc
    except (OSError, ValueError) as exc:
        raise _Problem('Проверьте навык и формат изображения (PNG, JPEG или WebP до 12 МиБ).') from exc
    report.update(result)
    if not args.json:
        print(_clean(result['answer']))


def _repair(root, args, report):
    from .drafts import Recorder
    from .repair import suggest
    from .workspace import Workspace

    try:
        work = Workspace(root)
        original = work.read(args.repair)
        examples = work.read(args.examples)
    except (OSError, ValueError) as exc:
        raise _Problem('Проверьте пути к функции и примерам в папке проекта.', 1, 'workspace') from exc
    prefix = '\ufeff' if original.startswith('\ufeff') else ''
    started = monotonic()
    result = suggest(original.removeprefix(prefix), examples.removeprefix('\ufeff'))
    report.update(model=None, usage={'calls': 0, 'input_tokens': 0, 'output_tokens': 0},
                  elapsed=round(monotonic() - started, 3), verified=False, verification='examples_only',
                  repair={k: v for k, v in vars(result).items() if k != 'source'})
    if result.status == 'passing':
        report['answer'] = f'Все примеры уже проходят ({result.checked}). Правки не нужны.'
        if not args.json:
            print(report['answer'])
        return
    if result.source is None:
        messages = {
            'unsupported': 'Функция или примеры выходят за пределы возможностей локального интерпретатора.',
            'no_examples': 'Добавьте проверки assert с явным вызовом функции.',
            'no_match': 'Среди проверенных вариантов нет правки, которая проходит все примеры.',
            'timeout': 'Время поиска истекло. Правка не выбрана.',
        }
        raise _Problem(messages[result.status], 1, 'repair')
    try:
        if work.read(args.examples) != examples or not work.write(args.repair, prefix + result.source):
            raise ValueError('Changed inputs')
    except (OSError, ValueError) as exc:
        raise _Problem('Во время поиска изменились файлы. Повторите команду.', 1, 'workspace') from exc
    report.update(changes=work.changes(), answer=(f'Строка {result.line}. До правки не прошли '
                  f'{len(result.failed)} из {result.checked} проверок. После правки все примеры прошли. '
                  'Тесты проекта не запускались.'))
    if args.save_draft is not None:
        try:
            Recorder(work, args.save_draft)
        except (OSError, ValueError, RuntimeError) as exc:
            raise _Problem('Укажите новый файл черновика вне проекта.', 1, 'draft') from exc
    if args.apply:
        try:
            if work.read(args.examples) != examples:
                raise ValueError('Changed examples')
        except (OSError, ValueError) as exc:
            raise _Problem('Файл примеров изменился. Повторите команду.', 1, 'workspace') from exc
        _save(work)
        report['applied'] = True
    if not args.json:
        print(report['answer'])
        for change in report['changes']:
            print(_clean(change['diff']))
        print('Правка записана.' if report['applied'] else 'Предпросмотр. Для записи добавьте --apply.')


def _run(args, report):
    if args.help:
        if args.json:
            report['answer'] = _HELP
        else:
            print(_HELP)
        return

    if args.answer:
        return _direct(args, report)
    root = _project(args.root)
    if args.repair is not None:
        return _repair(root, args, report)
    if args.restore is not None:
        from .drafts import restore
        try:
            work = restore(root, args.restore)
        except (ValueError, OSError, RuntimeError) as exc:
            raise _Problem('Проверьте файл черновика и исходные версии файлов проекта.', 1, 'draft') from exc
        report.update(changes=work.changes(), verified=False, verification='not_run')
        if args.apply and report['changes']:
            _save(work)
            report['applied'] = True
        if not args.json:
            for change in report['changes']:
                print(_clean(change['diff']))
            print('Правки записаны.' if report['applied'] else 'Просмотр черновика. Записи в проект не было.')
        return
    if args.test:
        tty = not args.json and sys.stdout.isatty()
        with _colors(tty) as color:
            display = None if args.json else _Display(tty, color)
            report['tests'] = _project_tests(root, display)
        if not report['tests']['ok']:
            raise _Problem('Тесты проекта не пройдены.', 1, 'tests')
        return
    if args.ide:
        from .ide import serve

        try:
            serve(root, port=args.port or 0, launch=not args.no_open)
        except (OSError, ValueError) as exc:
            raise _Problem('Не удалось открыть IDE. Проверьте порт или запустите с --no-open.',
                           1, 'ide') from exc
        return

    dialog = not args.task and sys.stdin.isatty()
    if dialog and (args.json or args.apply or args.save_draft is not None):
        raise _Problem('Для --json, --save-draft или --apply укажите задачу или передайте её через stdin.')
    if not dialog:
        task = ' '.join(args.task) if args.task else _pipe()
        if not task.strip():
            raise _Problem('Задача пуста. Опишите, что нужно сделать в проекте.')

    tty = not args.json and sys.stdout.isatty()
    with _colors(tty) as color:
        display = _Display(tty, color, 'suite' if args.suite else 'check' if args.check else 'off')
        if tty:
            display.banner(root, dialog, args.apply)
        if dialog:
            _dialog(root, display)
            return
        if args.json:
            from .provider import EFFORT, MODEL

            report.update(model=MODEL, requested_effort=EFFORT)
        # Publish completed events even if the solver is interrupted before returning.
        report['trace'] = display.trace
        work, reply = _ask(root, task, display, save_draft=args.save_draft)
        report.update(reply, trace=display.trace)
        if not args.json:
            display.answer(reply)
        if args.suite and (problem := _suite_problem(reply)):
            if args.apply:
                problem += ' --apply: правки не записаны.'
            raise _Problem(problem, 1, 'suite')
        if reply['changes']:
            if args.apply:
                try:
                    _save(work)
                    report['applied'] = True
                except KeyboardInterrupt:
                    report['applied'] = work.can_undo
                    raise
            if tty:
                print('\n  Правки записаны.' if args.apply else '\n  Только просмотр. Для записи нужен --apply.')


def main(argv=None) -> int:
    if os.name == 'nt':
        for stream in (sys.stdout, sys.stderr):
            if stream in (sys.__stdout__, sys.__stderr__) and not stream.isatty():
                stream.reconfigure(encoding='utf-8', errors='backslashreplace')
    argv = list(sys.argv[1:] if argv is None else argv)
    machine = '--json' in argv[:argv.index('--')] if '--' in argv else '--json' in argv
    report = {'changes': [], 'applied': False, 'error': None}
    code = 0
    try:
        _run(_parse(argv), report)
    except _Problem as exc:
        code = exc.code
        report.update(error=str(exc), kind=exc.kind)
    except KeyboardInterrupt:
        code = 130
        message = 'Операция прервана. Правки уже записаны.' if report['applied'] else 'Операция отменена.'
        report.update(error=message, kind='cancelled')
    except BrokenPipeError:
        return 1
    if machine:
        # JSON already escapes C0; escape DEL and C1 without changing the decoded text.
        data = json.dumps(report, ensure_ascii=False)
        print(_CONTROL.sub(lambda m: f'\\u{ord(m[0]):04x}', data))
    elif code:
        print('Rivet · ' + report['error'], file=sys.stderr)
        if code == 2:
            print('Справка: python -m rivet --help', file=sys.stderr)
    return code
