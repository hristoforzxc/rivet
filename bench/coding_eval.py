"""Pinned LiveCodeBench v6 Python tasks and a local, one-submission judge."""

import argparse
import base64
from contextlib import suppress
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import errno
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Thread
import time
import zlib

from rivet import workspace


REVISION = '0fe84c3912ea0c4d4a78037083943e8f0c4dd505'
URL = f'https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/{REVISION}/test6.jsonl'
SHA256 = 'bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5'
_SIZE = 134_303_240
_SEED = 'rivet-1'
_ORDER = (('atcoder', 'easy'), ('leetcode', 'medium'), ('atcoder', 'hard'),
          ('leetcode', 'easy'), ('atcoder', 'medium'), ('leetcode', 'hard'))
_CASE_SECONDS = 6
_MAX_OUTPUT = 8 << 20
_MAX_UNPACKED = 40 << 20
_PYTHON = [sys.executable, '-I', '-S', '-B', '-X', 'utf8', '-c']
_FAILURES = {'missing_or_invalid_solution', 'timeout', 'output_limit', 'runtime_error',
             'invalid_output', 'wrong_answer'}


@dataclass(frozen=True)
class _Entry:
    id: str
    group: tuple[str, str]
    prompt: str
    offset: int
    size: int
    digest: str


def fetch(source: Path) -> None:
    """Explicit download only. Never replace an existing file or import dataset code."""
    from urllib.request import urlopen

    path = Path(source)
    if path.exists():
        _entries(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(tmp.name)
    try:
        digest = hashlib.sha256()
        with tmp as out, urlopen(URL, timeout=90) as stream:
            while chunk := stream.read(1 << 20):
                if out.tell() + len(chunk) > _SIZE:
                    raise ValueError('Unexpected LiveCodeBench download size')
                out.write(chunk)
                digest.update(chunk)
        if digest.hexdigest() != SHA256:
            raise ValueError('LiveCodeBench SHA-256 mismatch')
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _prompt(row):
    requirement = ('Create a standalone solution.py in the project root. Use Python 3.12 and '
                   'the standard library only. Include all required imports. ')
    if row['starter_code']:
        requirement += ('Implement this Solution method with the specified signature. Return '
                        'the result without reading stdin or printing.\n\n' + row['starter_code'].rstrip())
    else:
        requirement += ('When run as a script, read the problem input from stdin and print '
                        'only the required output to stdout.')
    return requirement + '\n\n' + row['question_content']


def _entries(path):
    path = Path(path).resolve(strict=True)
    st = path.stat()
    if st.st_size != _SIZE:
        raise ValueError('Unexpected LiveCodeBench shard size')
    return _index(path, st.st_dev, st.st_ino, st.st_ctime_ns, st.st_mtime_ns)


@lru_cache(maxsize=2)
def _index(path, *_identity):
    # Keep only public statements and the byte range/hash of each record.
    entries = {}
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != SHA256:
            raise ValueError('LiveCodeBench SHA-256 mismatch')
        stream.seek(0)
        while line := stream.readline():
            row = json.loads(line)
            task_id = f"lcb6-{row['platform']}-{row['question_id']}"
            group = row['platform'], row['difficulty']
            if task_id in entries or group not in _ORDER or not row['question_content'].strip():
                raise ValueError('Invalid LiveCodeBench question')
            entries[task_id] = _Entry(task_id, group, _prompt(row), stream.tell() - len(line),
                                      len(line), hashlib.sha256(line).hexdigest())
    return entries


def _record(source, entry):
    with Path(source).open('rb') as stream:
        stream.seek(entry.offset)
        line = stream.read(entry.size)
    if hashlib.sha256(line).hexdigest() != entry.digest:
        raise ValueError('LiveCodeBench record changed')
    return line


def _selection(source, count, seed):
    entries = _entries(source)
    if type(count) is not int or not 0 < count <= len(entries) or not isinstance(seed, str) or not seed:
        raise ValueError('Expected a positive sample size within the shard and a nonempty string seed')
    groups = {group: [] for group in _ORDER}
    for entry in entries.values():
        rank = hashlib.sha256((seed + '\0' + entry.id).encode()).digest()
        groups[entry.group].append((rank, entry.id))
    ordered = [(i, g, key) for g, group in enumerate(groups.values())
               for i, (_, key) in enumerate(sorted(group))]
    return [entries[key] for _, _, key in sorted(ordered)[:count]]


def jobs(source: Path, count: int = 12, seed: str = _SEED) -> list[dict]:
    """The sole public view. No judge data or test filenames enter the agent workspace."""
    return [dict(id=item.id, prompt=item.prompt, files={}) for item in _selection(source, count, seed)]


def _private(encoded):
    # The pinned shard wraps a JSON string in protocol 4. Accept only a single
    # length-prefixed UTF-8 literal, never a general-purpose object stream.
    decoder = zlib.decompressobj()
    try:
        data = decoder.decompress(base64.b64decode(encoded, validate=True), _MAX_UNPACKED + 1)
    except (ValueError, zlib.error) as exc:
        raise ValueError('Invalid LiveCodeBench compressed data') from exc
    if (not decoder.eof or decoder.unused_data or decoder.unconsumed_tail
            or len(data) > _MAX_UNPACKED or not data.startswith(b'\x80\x04')):
        raise ValueError('Invalid LiveCodeBench envelope')
    pos = 2
    if data[2:3] == b'\x95':
        if int.from_bytes(data[3:11], 'little') != len(data) - 11:
            raise ValueError('Invalid LiveCodeBench frame length')
        pos = 11
    size = int.from_bytes(data[pos + 1:pos + 5], 'little')
    if data[pos:pos + 1] != b'X' or data[pos + 5 + size:] != b'\x94.':
        raise ValueError('Expected one literal LiveCodeBench JSON string')
    return json.loads(data[pos + 5:-2].decode('utf-8'))


def _cases(row):
    method = json.loads(row['metadata']).get('func_name')
    if bool(method) != bool(row['starter_code']) or (method and not method.isidentifier()):
        raise ValueError('Invalid LiveCodeBench interface')
    public = json.loads(row['public_test_cases'])
    private = _private(row['private_test_cases'])
    for cases in (public, private):
        if not isinstance(cases, list) or not cases:
            raise ValueError('Missing LiveCodeBench tests')
        for case in cases:
            if (case['testtype'] != ('functional' if method else 'stdin')
                    or not isinstance(case['input'], str) or not isinstance(case['output'], str)):
                raise ValueError('Malformed LiveCodeBench test')
            if method:
                for argument in case['input'].split('\n'):
                    json.loads(argument)
                json.loads(case['output'])
    return method, public, private


def audit_entry(source, entry):
    """Verify a selected entry. Never return actual test inputs or reference outputs."""
    method, public, private = _cases(json.loads(_record(source, entry)))
    return dict(id=entry.id, platform=entry.group[0], difficulty=entry.group[1],
                interface='functional' if method else 'stdin',
                public=len(public), private=len(private), sha256=entry.digest,
                prompt_sha256=hashlib.sha256(entry.prompt.encode()).hexdigest())


def audit(source: Path, count: int = 12, seed: str = _SEED) -> list[dict]:
    """Validate every selected case and return a manifest safe to publish."""
    return [audit_entry(source, entry) for entry in _selection(source, count, seed)]


def _matches(actual, expected, method):
    try:
        if method:
            return json.loads(actual) == json.loads(expected)
        a, b = actual.strip().split('\n'), expected.strip().split('\n')
        return len(a) == len(b) and all(
            x.strip() == y.strip() or list(map(Decimal, x.split())) == list(map(Decimal, y.split()))
            for x, y in zip(a, b)
        )
    except (InvalidOperation, ValueError, RecursionError):
        return False


def _environment(home):
    env = {name: str(home) for name in ('HOME', 'USERPROFILE', 'TEMP', 'TMP', 'TMPDIR',
                                        'APPDATA', 'LOCALAPPDATA')}
    env['PATH'] = os.defpath
    if os.name == 'nt':
        system = os.environ['SystemRoot']
        env.update(SystemRoot=system, WINDIR=system,
                   PATH=os.pathsep.join([str(Path(sys.executable).parent), str(Path(system) / 'System32')]))
    return env


# Wait for process-tree limits before executing a submission. The child gets
# one input through stdin, no expected results and no grader import path.
_RUN = r'''
import os, runpy, sys
if os.read(0, 1) != b'+':
    raise RuntimeError('missing start signal')
if os.name == 'posix':
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (512 << 20,) * 2)
    resource.setrlimit(resource.RLIMIT_FSIZE, (64 << 20,) * 2)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
sys.setrecursionlimit(50000)
method = sys.argv.pop()
sys.argv = ['solution.py']
os.write(1, b'+')
if not method:
    runpy.run_path('solution.py', run_name='__main__')
else:
    import json
    arguments = [json.loads(a) for a in sys.stdin.read().split('\n')]
    with os.fdopen(os.dup(1), 'wb') as channel, open(os.devnull, 'wb') as sink:
        os.dup2(sink.fileno(), 1)
        solution = runpy.run_path('solution.py')['Solution']()
        value = getattr(solution, method)(*arguments)
        channel.write(json.dumps(value, allow_nan=False, ensure_ascii=False).encode())
'''


def _trial(code, method, data, timeout):
    with tempfile.TemporaryDirectory() as temp:
        cwd = Path(temp)
        (cwd / 'solution.py').write_text(code, encoding='utf-8', newline='')
        result = bytearray()
        errors = []
        with subprocess.Popen([*_PYTHON, _RUN, method or ''], cwd=cwd, env=_environment(cwd),
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, start_new_session=os.name != 'nt') as proc:
            def write():
                try:
                    with suppress(BrokenPipeError), proc.stdin:
                        proc.stdin.write(b'+' + data.encode())
                except OSError as exc:
                    # On Windows a closed pipe can also report EINVAL.
                    if os.name != 'nt' or exc.errno != errno.EINVAL:
                        errors.append(exc)

            def read():
                try:
                    result.extend(proc.stdout.read(_MAX_OUTPUT + 2))
                    if len(result) > _MAX_OUTPUT + 1:
                        proc.kill()
                except OSError as exc:
                    errors.append(exc)

            threads = [Thread(target=write), Thread(target=read)]
            timed_out = False
            with workspace._process_tree(proc):
                for thread in threads:
                    thread.start()
                try:
                    proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    timed_out = True
            for thread in threads:
                thread.join()
        if errors:
            raise OSError('LiveCodeBench pipe failure') from errors[0]
        if timed_out:
            return 'timeout', ''
        if not result.startswith(b'+'):
            raise OSError('LiveCodeBench interpreter did not start')
        if len(result) > _MAX_OUTPUT + 1:
            return 'output_limit', ''
        if proc.returncode:
            return 'runtime_error', ''
        try:
            return '', result[1:].decode('utf-8')
        except UnicodeDecodeError:
            return 'invalid_output', ''


def _evaluate(row, code):
    method, public, private = _cases(row)
    cases = public + private
    evaluated = 0
    if code is None or not code.strip():
        reason = 'missing_or_invalid_solution'
    else:
        for evaluated, case in enumerate(cases, 1):
            reason, result = _trial(code, method, case['input'], _CASE_SECONDS)
            if reason:
                break
            if not _matches(result, case['output'], method):
                reason = 'wrong_answer'
                break
    return dict(passed=not reason, reason=reason, tests=len(cases), evaluated=evaluated)


_WORKER = '''
import json, sys
sys.path[:0] = sys.argv[1:]
from bench.coding_eval import _evaluate
row = json.loads(sys.stdin.buffer.readline())
code = json.load(sys.stdin.buffer)
print(json.dumps(_evaluate(row, code)))
'''


def _verdict(raw):
    try:
        verdict = json.loads(raw)
    except (ValueError, RecursionError):
        raise OSError('Invalid LiveCodeBench judge response') from None
    if not isinstance(verdict, dict) or verdict.keys() != {'passed', 'reason', 'tests', 'evaluated'}:
        raise OSError('Invalid LiveCodeBench judge response')
    passed, reason = verdict['passed'], verdict['reason']
    total, ran = verdict['tests'], verdict['evaluated']
    if type(total) is not int or type(ran) is not int or total < 1 or not 0 <= ran <= total:
        raise OSError('Invalid LiveCodeBench test counts')
    if passed is True and reason == '' and ran == total:
        return verdict
    if passed is False and isinstance(reason, str) and reason in _FAILURES:
        if (ran == 0) == (reason == 'missing_or_invalid_solution'):
            return verdict
    raise OSError('Invalid LiveCodeBench judge response')


def grade(source: Path, task_id: str, work: Path) -> dict:
    """Grade one frozen solution.py. Fixture and judge failures raise, never score as misses."""
    start = time.perf_counter()
    if Path(source).resolve().is_relative_to(Path(work).resolve()):
        raise ValueError('Keep the LiveCodeBench shard outside the agent workspace')
    entry = _entries(source).get(task_id)
    if not entry:
        raise ValueError('Unknown LiveCodeBench task')
    row = _record(source, entry)
    project = workspace.Workspace(work)
    try:
        code = project.read('solution.py')
    except (FileNotFoundError, ValueError):
        code = None
    command = [*_PYTHON, _WORKER, str(Path(__file__).resolve().parents[1]),
               str(Path(workspace.__file__).resolve().parents[1])]
    with tempfile.TemporaryDirectory(prefix='rivet-lcb-') as home:
        with subprocess.Popen(command, cwd=home, env=_environment(home), stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              start_new_session=os.name != 'nt') as proc, workspace._process_tree(proc):
            try:
                raw, _ = proc.communicate(row.rstrip(b'\r\n') + b'\n' + json.dumps(code).encode(), timeout=360)
            except subprocess.TimeoutExpired:
                raise OSError('LiveCodeBench judge timed out') from None
    if proc.returncode:
        raise OSError('LiveCodeBench judge failed')
    result = _verdict(raw)
    result['elapsed'] = time.perf_counter() - start
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--fetch', action='store_true')
    parser.add_argument('--count', type=int, default=12)
    parser.add_argument('--seed', default=_SEED)
    parser.add_argument('--grade', metavar='TASK_ID')
    parser.add_argument('--workspace', type=Path)
    args = parser.parse_args()
    if bool(args.grade) != bool(args.workspace):
        parser.error('--grade and --workspace go together')
    if args.fetch:
        fetch(args.source)
    if args.grade:
        output = grade(args.source, args.grade, args.workspace)
    else:
        output = dict(revision=REVISION, sha256=SHA256, seed=args.seed,
                      tasks=audit(args.source, args.count, args.seed))
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
