"""Grade already selected patches in a networkless Linux guest. Never run them on the host."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from bench import study, terminal_verifier as linux
from . import repair_plan as plan
from .scorecard import require

# The same content-addressed, empty CPython + NumPy image as the table verifier.
# No benchmark files, reference solutions or mounted host directories in the base image.
IMAGE = 'telecom-entity-resolution'
PYTHON = '3.12.14'
NUMPY = '2.4.6'
LIMIT = 120
OUTCOMES = ('pass', 'assertion', 'exception', 'timeout', 'memory')

# Read by PID 1 in the guest. A separate process and globals dict for each test suite.
# The parent, not the tested program, writes verdicts to the second virtual serial port.
_CONTROLLER = rb'''
import json, os, random, resource, signal, sys
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import numpy


def trial(program, entry, tests, plus, limit):
    pid = os.fork()
    if pid:
        _, status = os.waitpid(pid, 0)
        code = os.waitstatus_to_exitcode(status)
        if code in (-signal.SIGALRM, -signal.SIGXCPU):
            return 'timeout'
        if code not in (0, 1, 2, 3):
            raise RuntimeError('Unexpected child status')
        return ('pass', 'assertion', 'exception', 'memory')[code]
    try:
        with open(os.devnull, 'r+b', buffering=0) as sink:
            for target in (0, 1, 2):
                os.dup2(sink.fileno(), target)
        os.setgroups([])
        os.setgid(65534)
        os.setuid(65534)
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
        resource.setrlimit(resource.RLIMIT_AS, (768 << 20, 768 << 20))
        resource.setrlimit(resource.RLIMIT_CPU, (limit, limit+1))
        signal.alarm(2*limit)
        random.seed(42)
        namespace = {'__name__': 'solution'}
        exec(compile(program, 'solution.py', 'exec'), namespace)
        target = namespace[entry]
        test_scope = dict(namespace)
        exec(compile(tests, 'tests.py', 'exec'), test_scope)
        if plus:
            test_scope['check'](target)
    except AssertionError:
        os._exit(1)
    except MemoryError:
        os._exit(3)
    except BaseException:
        os._exit(2)
    os._exit(0)


def main():
    data = json.loads(Path('/run/cases.json').read_bytes())
    output = {}
    for task in data['cases']:
        pairs = {}
        for label, program in task['programs'].items():
            if program not in pairs:
                pairs[program] = [trial(program, task['entry'], task[key], key == 'plus', data['limit'])
                                  for key in ('pack', 'plus')]
            output[task['key'] + '.' + label] = pairs[program]
    print(json.dumps(dict(batch=data['id'], python=sys.version.split()[0], numpy=numpy.__version__,
                          grades=output), separators=(',', ':')), flush=True)


main()
'''


def batch(folder, programs):
    """The caller must commit all suggestions before passing this function their sources."""
    import duckdb

    keys = list(programs)
    require(keys and set(keys) <= {f'Python/{i}' for i in range(plan.TOTAL)}, 'Unexpected tasks')
    plus_keys = [k.replace('Python/', 'HumanEval/') for k in keys]
    with duckdb.connect(config={'threads': 1, 'memory_limit': '256MB'}) as db:
        base = db.execute('SELECT task_id, entry_point, test, declaration, buggy_solution, canonical_solution '
                          'FROM read_parquet(?) WHERE task_id IN (SELECT unnest(?))',
                          [str(plan.source(folder, 'pack')), keys]).fetchall()
        extra = db.execute('SELECT task_id, entry_point, test, prompt, canonical_solution FROM read_parquet(?) '
                           'WHERE task_id IN (SELECT unnest(?))',
                           [str(plan.source(folder, 'plus')), plus_keys]).fetchall()
    catalog = {k: (entry, tests, decl + bad, decl + good) for k, entry, tests, decl, bad, good in base}
    additional = {k.replace('HumanEval/', 'Python/'): (entry, tests, prompt + good)
                  for k, entry, tests, prompt, good in extra}
    require(len(base) == len(extra) == len(keys) and set(catalog) == set(additional) == set(keys),
            'Missing or repeated suite')
    cases = []
    for key, variants in programs.items():
        entry, tests, before, control = catalog[key]
        other, expanded, plus_control = additional[key]
        require(entry == other and entry.isidentifier() and tests and expanded, 'Test alignment failed')
        require(set(variants) <= {'simple', 'guided'} and all(isinstance(src, str) and 0 < len(src) <= 16384
                                                            and src != before for src in variants.values()),
                'Expected changed submissions')
        cases.append(dict(key=key, entry=entry, pack=tests, plus=expanded,
                          programs=dict(original=before, control=control, plus_control=plus_control, **variants)))
    return study._seal(dict(cases=cases, limit=LIMIT))


def validate(data, result):
    require(isinstance(result, dict) and set(result) == {'batch', 'python', 'numpy', 'grades'} and
            result['batch'] == data['id'] and result['python'] == PYTHON and result['numpy'] == NUMPY,
            'Wrong verdict or guest')
    expected = {t['key'] + '.' + label for t in data['cases'] for label in t['programs']}
    grades = result['grades']
    require(isinstance(grades, dict) and set(grades) == expected and
            all(type(v) is list and len(v) == 2 and all(x in OUTCOMES for x in v) for v in grades.values()),
            'Missing or malformed guest grades')
    for row in data['cases']:
        seen = {}
        for name, program in row['programs'].items():
            score = grades[row['key'] + '.' + name]
            require(seen.setdefault(program, score) == score, 'Identical programs scored differently')
    return result


def components(runtime):
    runtime = Path(runtime).resolve()
    kernel = runtime / 'linux'
    exe = runtime / 'qemu/qemu-system-x86_64.exe'
    image = runtime / (IMAGE + '.cpio.zst')
    if not image.exists():
        image = runtime / (IMAGE + '.cpio')
    digest = linux._ZSTD[IMAGE] if image.suffix == '.zst' else linux._BASE[IMAGE]
    require(linux._digest(exe) == linux._QEMU and linux._digest(kernel) == linux._KERNEL and
            linux._digest(image) == digest, 'Unexpected Linux runtime')
    return exe, kernel, image


def run(runtime, data, *, diagnostic=None):
    runtime = Path(runtime).resolve()
    exe, kernel, image = components(runtime)
    require(data == study._seal(dict(cases=data['cases'], limit=LIMIT)), 'Invalid grade request')
    with tempfile.TemporaryDirectory(dir=runtime) as directory:
        root = Path(directory)
        with (root / 'guest.cpio').open('wb') as stream:
            with image.open('rb') as src:
                shutil.copyfileobj(src, stream, 1024 * 1024)
            archive = linux._Archive(stream)
            init = linux._INIT.replace(b'python3 -I -S /control.py', b'python3 -I -B /control.py')
            archive.entry('init', init, 0o100755)
            archive.entry('control.py', _CONTROLLER, 0o100600)
            archive.entry('run/cases.json', study._bytes(data), 0o100600)
            archive.entry('TRAILER!!!')
        cmd = [str(exe), '-L', str(exe.parent / 'share'), '-no-user-config', '-nodefaults', '-no-reboot',
               '-display', 'none', '-monitor', 'none', '-nic', 'none', '-serial', 'file:console.log',
               '-serial', 'file:verdict.json', '-machine', 'pc', '-accel', 'tcg,thread=single', '-cpu', 'max',
               '-m', '1536', '-smp', '2', '-kernel', str(kernel), '-initrd', 'guest.cpio',
               '-append', 'console=ttyS0,115200 panic=1 rdinit=/init loglevel=4']
        try:
            worst = sum(len(set(t['programs'].values())) for t in data['cases']) * (4 * LIMIT + 5)
            subprocess.run(cmd, cwd=root, check=True, timeout=300 + worst,
                           stdin=subprocess.DEVNULL, capture_output=True,
                           creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0) |
                           getattr(subprocess, 'BELOW_NORMAL_PRIORITY_CLASS', 0))
        finally:
            if diagnostic is not None and (root / 'console.log').is_file():
                shutil.copyfile(root / 'console.log', diagnostic)
        return validate(data, json.loads((root / 'verdict.json').read_bytes()))
