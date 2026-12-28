"""Run the Windows study clients in disposable, credential-free profiles."""

from contextlib import contextmanager, suppress
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

from rivet.provider import MODEL


def _installation(variable: str, default: Path) -> Path:
    """Resolve a controller setting without inheriting it into a client profile."""
    value = os.environ.get(variable, '').strip()
    location = Path(value).expanduser() if value else default
    if not location.is_absolute():
        raise ValueError(f'{variable} requires an absolute path')
    return location


# Audits run with no user profile and never start a peer. Keep imports usable
# there without searching the task directory for either code or executables.
try:
    _HOME = Path.home()
except RuntimeError:
    _HOME = Path(sys.base_prefix)
_TOOLS = _HOME / 'Tools'
_OPENCODE = _installation('RIVET_OPENCODE_EXE', _TOOLS / 'node/node_modules/@opencode/cli/bin/opencode.exe')
_FREEHAND = _installation('RIVET_FREEHAND_ROOT', _TOOLS / 'FreeHand')
_PYTHON = _FREEHAND / '.venv/Scripts/python.exe'
_GIT = _installation('RIVET_GIT_ROOT', _TOOLS / 'git')
_RG = _installation('RIVET_RG_EXE', _HOME / '.pi/agent/bin/rg.exe')
_COMMANDS = {
    'opencode': [str(_OPENCODE)],
    'freehand': [str(_PYTHON), '-I', '-B', '-X', 'utf8', '-m', 'freehand'],
}
_VERSIONS = {'opencode': '2.4.5', 'freehand': '0.1.5'}


def missing_installations() -> list[str]:
    paths = {'RIVET_OPENCODE_EXE': _OPENCODE, 'RIVET_FREEHAND_ROOT': _PYTHON,
             'RIVET_GIT_ROOT': _GIT / 'usr/bin/sh.exe', 'RIVET_RG_EXE': _RG}
    return [setting for setting, path in paths.items() if not path.is_file()]


_TIMED_OUT = (124, True, b'')
_DRIVER_FAILURES = {'transport', 'rate', 'auth', 'config', 'protocol', 'budget', 'timeout',
                    'cancelled', 'deadline', 'missing_final', 'draft_error'}
_BOOTSTRAP = (
    'import sys; sys.path.insert(0, sys.argv[1]); from bench.driver import main; '
    'main(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]))'
)


def _environment(home: Path) -> dict[str, str]:
    # Start from an allowlist. In particular, never inherit a service address,
    # credentials, proxy, virtualenv, agent session or tool search path.
    env = {k: os.environ[k] for k in (
        'SYSTEMROOT', 'WINDIR', 'SYSTEMDRIVE', 'COMSPEC', 'PATHEXT', 'OS',
        'PROCESSOR_ARCHITECTURE', 'NUMBER_OF_PROCESSORS', 'PROGRAMFILES', 'PROGRAMFILES(X86)',
    ) if k in os.environ}
    windows = Path(env['SYSTEMROOT'])
    system = windows / 'System32'
    tools = home / 'bin'
    for directory in ('bin', 'tmp', 'app', 'local', 'data', 'state', 'cache', 'config', 'freehand'):
        (home / directory).mkdir()
    # The installed rg directory also contains a coding-agent launcher. Expose
    # only rg, and give both POSIX and Windows shells the same python3 alias.
    # The live comparison preflight requires rg. An isolated offline driver
    # or replay may have no external installations at all.
    if _RG.is_file():
        shutil.copyfile(_RG, tools / 'rg.exe')
    (tools / 'python3.cmd').write_text('@python %*\n', encoding='ascii')
    (tools / 'python3').write_bytes(b'#!/usr/bin/sh\nexec python "$@"\n')
    paths = [tools, Path(sys.base_prefix), _GIT / 'cmd', _GIT / 'usr/bin',
             system, windows, system / 'WindowsPowerShell/v1.0']
    env.update(
        PATH=os.pathsep.join(map(str, paths)), HOME=str(home), USERPROFILE=str(home),
        HOMEDRIVE=home.drive, HOMEPATH=str(home)[len(home.drive):], USERNAME='rivet',
        APPDATA=str(home / 'app'), LOCALAPPDATA=str(home / 'local'),
        TEMP=str(home / 'tmp'), TMP=str(home / 'tmp'), TMPDIR=str(home / 'tmp'),
        XDG_CONFIG_HOME=str(home / 'config'), XDG_DATA_HOME=str(home / 'data'),
        XDG_CACHE_HOME=str(home / 'cache'), XDG_STATE_HOME=str(home / 'state'),
        FREEHAND_HOME=str(home / 'freehand'), FREEHAND_BASH=str(_GIT / 'usr/bin/sh.exe'),
        OPENCODE_DISABLE_AUTOUPDATE='1', OPENCODE_DISABLE_MODELS_FETCH='1',
        OPENCODE_DISABLE_DEFAULT_PLUGINS='1', OPENCODE_DISABLE_CLAUDE_CODE='1',
        OPENCODE_DISABLE_EXTERNAL_SKILLS='1', OPENCODE_DISABLE_PROJECT_CONFIG='1',
        PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1', PYTHONUTF8='1', PY_PYTHON='3.12',
        LANG='C.UTF-8', CHERE_INVOKING='1', NO_COLOR='1', GIT_CONFIG_NOSYSTEM='1',
        GIT_CONFIG_GLOBAL=str(home / '.gitconfig'), GIT_TERMINAL_PROMPT='0',
        HTTP_PROXY='http://127.0.0.1:1', HTTPS_PROXY='http://127.0.0.1:1',
        NO_PROXY='127.0.0.1,localhost',
    )
    return env


def _directories(work: Path, home: Path) -> tuple[Path, Path]:
    work, home = Path(work).resolve(), Path(home).resolve()
    if home.is_relative_to(work) or work.is_relative_to(home) or not work.is_dir():
        raise ValueError('expected separate work and home directories')
    return work, home


@contextmanager
def profile(work: Path, home: Path):
    """Prepare the same environment for each client before starting its clock."""
    work, home = _directories(work, home)
    home.mkdir(parents=True, exist_ok=True)
    directory = tempfile.TemporaryDirectory(dir=home, ignore_cleanup_errors=True)
    try:
        env = _environment(Path(directory.name))
        env['GIT_CEILING_DIRECTORIES'] = str(work.parent)
        yield env
    finally:
        # The outer slot also owns home. A locked file on shutdown must not
        # replace a client result or mask an exception from the trial itself.
        with suppress(OSError):
            directory.cleanup()


def _sha(path: Path) -> str:
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def _source_sha(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob('*')):
        if '__pycache__' in path.parts or not path.is_file() or path.is_symlink():
            continue
        if path.suffix not in {'.py', '.sh', '.md', '.js', '.css', '.html', '.svg'} and path.name not in {
            'model-icons.json', 'model-metadata.json',
        }:
            continue
        digest.update(path.relative_to(root).as_posix().encode('utf-8') + b'\0')
        digest.update(bytes.fromhex(_sha(path)))
    return digest.hexdigest()


def identity(*, freehand_only=False) -> dict:
    """Fingerprint installed code, not package metadata, timestamps or session state."""
    missing = [setting for setting in missing_installations()
               if not freehand_only or setting != 'RIVET_OPENCODE_EXE']
    if missing:
        raise RuntimeError('Missing benchmark tools. Check ' + ', '.join(missing))
    result = {}
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
        home = Path(directory)
        env = _environment(home)
        for name, command in _COMMANDS.items():
            if freehand_only and name != 'freehand':
                continue
            check = subprocess.run([*command, '--version'], cwd=home, env=env, timeout=15,
                                   stdin=subprocess.DEVNULL, capture_output=True)
            version = _VERSIONS[name]
            if check.returncode or check.stdout.strip().decode('utf-8') not in (
                f'{name} {version}', f'{name} v{version}',
            ):
                raise RuntimeError(f'{name}: unexpected installation version')
            result[name] = {'version': version, 'path': command[0], 'sha256': _sha(Path(command[0]))}
        # This is an editable installation. Fingerprint the actual import tree.
        check = subprocess.run([str(_PYTHON), '-I', '-B', '-X', 'utf8', '-c',
                                'import freehand; print(freehand.__file__)'], cwd=home, env=env,
                               timeout=15, stdin=subprocess.DEVNULL, capture_output=True)
        source = _FREEHAND / 'src/freehand'
        if check.returncode or Path(check.stdout.decode('utf-8').strip()).resolve() != source / '__init__.py':
            raise RuntimeError('freehand: unexpected source location')
        result['freehand']['source_sha256'] = _source_sha(source)
    return result


def _configure(product: str, home: Path, base: str) -> list[str]:
    command = _COMMANDS[product]
    if product == 'freehand':
        root = home / 'freehand'
        config = {
            'provider': 'openai-responses', 'api_base': base, 'model': MODEL, 'auth': 'none',
            'compaction': {'enabled': False}, 'next_question': False,
            'request_max_retries': 0, 'stream_max_retries': 0, 'unbounded_connection_retries': False,
        }
        (root / 'config.json').write_text(json.dumps(config), encoding='utf-8')
        # The gateway strips the client's default effort before forwarding.
        return [*command, '--provider', 'openai-responses', '--model', MODEL, '--api-base', base,
                '--json', '-p', '-']

    root = home / 'config/opencode'
    root.mkdir()
    model = 'rivet/' + MODEL
    config = {
        'model': model, 'update': 'disable', 'share': 'disabled', 'warming': False,
        'automations': False, 'snapshots': False, 'lsp': False, 'formatter': False,
        'compaction': {'auto': False, 'background': False},
        'agents': {name: {'disabled': True} for name in ('general', 'explore', 'compaction', 'title', 'summary')},
        'experimental': {'subagent_depth': 0, 'codemode_agents': False, 'image_generate': False,
                         'video_generate': False, 'opencode_api': False},
        'permissions': [{'action': action, 'resource': '*', 'effect': 'deny'} for action in (
            'task', 'subagent', 'execute', 'webfetch', 'websearch', 'external_directory',
            'skill', 'question', 'automation_*', 'generate_*', 'opencode_*',
        )],
        'providers': {'rivet': {
            'package': '@ai-sdk/openai',
            'settings': {'baseURL': base, 'transport': 'http', 'encoding': 'none'},
            'models': {MODEL: {'capabilities': {'tools': True},
                               'limit': {'context': 128000, 'output': 32768}}},
        }},
    }
    (root / 'opencode.json').write_text(json.dumps(config), encoding='utf-8')
    return [*command, '--standalone', 'run', '--format', 'json', '--auto', '--title', 'Trial', '--model', model]


def _invoke(command, work, env, task, deadline, on_stop=None):
    """Assign the suspended native process to a Windows job before it can spawn children."""
    if time.perf_counter() >= deadline:
        return _TIMED_OUT
    import _winapi
    import msvcrt
    from ctypes import wintypes

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel.ResumeThread.argtypes = [wintypes.HANDLE]
    create_suspended = 0x4
    # Redirect to delete-on-close files. Detached descendants cannot hold a
    # pipe open and defeat the deadline or block a second communicate().
    with (tempfile.TemporaryFile(dir=env['TEMP']) as stdin,
          tempfile.TemporaryFile(dir=env['TEMP']) as stdout,
          tempfile.TemporaryFile(dir=env['TEMP']) as stderr):
        stdin.write(task.encode('utf-8'))
        stdin.seek(0)
        handles = [msvcrt.get_osfhandle(file.fileno()) for file in (stdin, stdout, stderr)]
        for handle in handles:
            os.set_handle_inheritable(handle, True)
        startup = subprocess.STARTUPINFO(dwFlags=subprocess.STARTF_USESTDHANDLES,
                                         hStdInput=handles[0], hStdOutput=handles[1], hStdError=handles[2],
                                         lpAttributeList={'handle_list': handles})
        job = kernel.CreateJobObjectW(None, None)
        if not job:
            raise ctypes.WinError(ctypes.get_last_error())
        process = thread = None
        stopped = None
        try:
            if time.perf_counter() >= deadline:
                return _TIMED_OUT
            process, thread, _, _ = _winapi.CreateProcess(
                command[0], subprocess.list2cmdline(command), None, None, True,
                create_suspended | subprocess.CREATE_NO_WINDOW, env, str(work), startup)
            if not kernel.AssignProcessToJobObject(job, process):
                error = ctypes.WinError(ctypes.get_last_error())
                _winapi.TerminateProcess(process, 1)
                raise error
            for handle in handles:
                os.set_handle_inheritable(handle, False)
            # Process creation itself can exhaust the remaining budget. The
            # job owns the suspended process, so cleanup below still reaps it.
            if time.perf_counter() >= deadline:
                return _TIMED_OUT
            if kernel.ResumeThread(thread) == -1:
                raise ctypes.WinError(ctypes.get_last_error())
            wait_ms = max(0, math.ceil((deadline - time.perf_counter()) * 1000))
            status = _winapi.WaitForSingleObject(process, wait_ms)
            # The Windows wait rounds up to whole milliseconds. A signaled
            # process can still have missed the absolute trial deadline.
            stopped = time.perf_counter()
            if status == _winapi.WAIT_TIMEOUT or stopped >= deadline:
                return _TIMED_OUT
            code = _winapi.GetExitCodeProcess(process)
        finally:
            if on_stop is not None:
                on_stop(stopped if stopped is not None else time.perf_counter())
            try:
                kernel.TerminateJobObject(job, 124)
                # These waits only drain descendants and release mapped files.
                # A cleanup failure cannot change the observed CLI exit.
                if process is not None:
                    for handle in (process, job):
                        with suppress(OSError):
                            _winapi.WaitForSingleObject(handle, 5000)
            finally:
                for handle in (thread, process, job):
                    if handle is not None:
                        with suppress(OSError):
                            _winapi.CloseHandle(handle)
        stdout.seek(0)
        return code, False, stdout.read()


def _driver_result(output: bytes) -> dict:
    # Only the driver's single typed record may cross into the study report.
    # Never include raw stdout, stderr or decoder diagnostics on failure.
    try:
        result = json.loads(output)
    except (ValueError, RecursionError):
        result = None
    fields = {'code': int, 'timeout': bool, 'final': bool, 'detail': str,
              'verified': bool, 'verification': str, 'events': dict}
    if (isinstance(result, dict) and result.keys() == fields.keys()
            and all(type(result[key]) is kind for key, kind in fields.items())
            and all(type(n) is int and n >= 0 for n in result['events'].values())):
        if result['final'] and not (result['code'] or result['timeout'] or result['detail']):
            return result
        # Error records can carry private text even in correctly typed fields.
        # Retain only known failure categories, never free-form diagnostics.
        detail = 'deadline' if result['timeout'] else result['detail']
        return {'code': result['code'], 'timeout': result['timeout'], 'final': False,
                'detail': detail if detail in _DRIVER_FAILURES else 'client_error',
                'verified': False, 'verification': '', 'events': {}}
    return {'code': -1, 'timeout': False, 'final': False, 'detail': 'invalid_driver_result'}


def _outcome(product, code, timed_out, output):
    final = False
    text_message = None
    detail = ''
    if timed_out:
        detail = 'deadline'
    elif product == 'rivet':
        if code == 0:
            return _driver_result(output)
        detail = f'exit_{code}'
    else:
        for line in output.splitlines():
            try:
                event = json.loads(line)
            except (ValueError, RecursionError):
                continue
            if not isinstance(event, dict):
                continue
            kind = event.get('type')
            if kind == 'usage':
                continue
            final = False
            if kind == 'error':
                detail = 'client_error'
                break
            if product == 'freehand' and kind == 'result':
                summary = event.get('summary')
                final = (event.get('status') == 'done' and event.get('model') == MODEL
                         and isinstance(summary, str) and bool(summary.strip()))
                if not final:
                    detail = 'incomplete_result'
            elif product == 'opencode':
                part = event.get('part')
                if kind == 'step_start':
                    text_message = None
                elif isinstance(part, dict) and kind == 'text':
                    text = part.get('text')
                    if isinstance(text, str) and text.strip():
                        text_message = part.get('messageID')
                elif isinstance(part, dict) and kind == 'step_finish':
                    final = (part.get('reason') == 'stop' and bool(text_message)
                             and part.get('messageID') == text_message)
                    text_message = None
        if code and not detail:
            detail = f'exit_{code}'
        if not final and not detail:
            detail = 'missing_final'
    return {'code': code, 'timeout': timed_out, 'final': final and not detail, 'detail': detail}


def _check_gateway(base: str) -> None:
    match = re.fullmatch(r'http://127\.0\.0\.1:([1-9][0-9]{0,4})/v1', base)
    if not match or int(match[1]) > 65535:
        raise ValueError('invalid loopback gateway')


def _os_error(error: OSError) -> dict:
    return {'code': -1, 'timeout': False, 'final': False,
            'detail': f'native_os_error_{getattr(error, "winerror", None) or error.errno}'}


def measured(product: str, work: Path, env: dict[str, str], base: str, task: str,
             started: float, deadline: float, calls: int) -> tuple[dict, float]:
    """Charge configuration, launch and execution against the caller's absolute clock."""
    if product != 'rivet' and product not in _COMMANDS:
        raise ValueError('unknown native product')
    _check_gateway(base)
    if not math.isfinite(started) or not math.isfinite(deadline):
        raise ValueError('invalid deadline')
    budget = max(0.0, deadline - started)
    if not budget or time.perf_counter() >= deadline:
        return _outcome(product, *_TIMED_OUT), budget

    stopped = []
    try:
        work = Path(work).resolve()
        if product == 'rivet':
            command = [sys.executable, '-I', '-S', '-B', '-X', 'utf8', '-c', _BOOTSTRAP,
                       str(Path(__file__).resolve().parents[1]), base, str(deadline), str(calls)]
        else:
            command = _configure(product, Path(env['HOME']), base)
        code, timed_out, output = _invoke(command, work, env, task, deadline, stopped.append)
    except OSError as error:
        end = stopped[0] if stopped else time.perf_counter()
        return _os_error(error), max(0.0, min(end, deadline) - started)
    elapsed = budget if timed_out else max(0.0, stopped[0] - started)
    return _outcome(product, code, timed_out, output), elapsed


def run(product: str, work: Path, home: Path, base: str, task: str, timeout: float) -> dict:
    """Compatibility entry point for standalone native peer probes."""
    if product not in _COMMANDS:
        raise ValueError('unknown native product')
    _check_gateway(base)
    if not math.isfinite(timeout) or timeout < 0:
        raise ValueError('invalid deadline')
    if timeout == 0:
        _directories(work, home)
        return _outcome(product, *_TIMED_OUT)
    try:
        with profile(work, home) as env:
            started = time.perf_counter()
            client, _ = measured(product, work, env, base, task, started, started + timeout, 0)
            return client
    except OSError as error:
        return _os_error(error)
