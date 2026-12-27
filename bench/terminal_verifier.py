"""Re-check a fixed Terminal-Bench subset inside disposable, offline Linux guests.

Only the agent-facing files are installed by prepare(). The Linux guest receives
fresh verifier inputs plus exactly the artifact paths specified in task.toml.
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import tarfile
import tempfile
import time
import tomllib
import urllib.request
import zipfile


REVISION = '4070d6cef56a7d20cb5dc98d5e10ada88a6b9440'
_QEMU = 'c685be563d0e139596a8aa9ddb6be7236e205ab104b89a69a7798d1b319d11bc'
_KERNEL = 'd8808aa4ca188560da1e6d749dcb930c87a5fd8b11ebff1f3fa6d728af35203d'
_KERNEL_URL = ('https://deb.debian.org/debian/dists/bookworm/main/installer-amd64/'
               '20230607+deb12u15/images/netboot/debian-installer/amd64/linux')
# SHA-256 over sorted (path, SHA-256 of LF bytes) maps. The second digest
# covers the separately obtained oracle, never installed in an agent workspace.
_PINS = {
    'cargo-flight-dispatch': (
        '33579ec7e82081f030f7e83abb7ad44b06cc81478f31771d555b36c5e4cf5463',
        'e0f3b91a040b96905a90cb2b5044231404dee65784be4f6b5b13ad736f277396'),
    'sound-change-cascade': (
        '8c71e19515eeacefd5693a3736aeae5a71258b49d8c2e5dc8bdd7b7d33681cca',
        'b8d19f580b5d47aae907aecae25401011d3f1e486b6b08898905c06864772207'),
    'session-window-debug': (
        'a5b69f6e0dfa89d7139a3ed2de3d880f28a402703d86f7b706f4ea400758ee50',
        'a4af4e867ff3e1aea3f8caa72589dad3bea29fdd92c7fe1de2dc178404e1c509'),
    'wal-recovery-ordering': (
        'f742a8141aa4e93740a5c44433ee8a7756e21696f49db01c6e25ff7c80f22626',
        '5b8ce81ea361bfa94e0652c592b9892db40886d75f2487c376decb88765fa4b9'),
    'ontology-kg-querying': (
        '1dc4c430f1dabb851a04635ca3081291ed1c0b3a005625c894c5371d86e20228',
        'e858fd33b0a7c86319b2621182f721f7133760fb6a966743845c86ff57812b14'),
    'telecom-entity-resolution': (
        '67edbcf873d32b9e67816544343ce9e51cfe7c20a5cadd50528d98f107828b59',
        '1683bcd41a27ae47d6a942cae901826cba08bdcad24f2aad65aa3e3e0ab99d98'),
}
# Both reference solutions miss the upstream timing thresholds on TCG.
# Keep the pins and controls available, but exclude them before sampling.
CONTROL_ONLY = ('wal-recovery-ordering', 'ontology-kg-querying')
TASKS = tuple(name for name in _PINS if name not in CONTROL_ONLY)
_MAX_BYTES = 16 * 1024 * 1024
# Pinned input trees can include a second, pristine copy of the public data.
_SOURCE_LIMIT = 64 * 1024 * 1024
_MAX_FILES = 4096
_BASE = {
    'cargo-flight-dispatch': 'ab96e655af5e6795ce34345e45d64355c1fce7db393f64e7c50827c3a0dae687',
    'sound-change-cascade': '0f00b0e53f2afae24a0bff047c58a74e756572b1141dcdf3036f2eb733e61a89',
    'session-window-debug': '0f00b0e53f2afae24a0bff047c58a74e756572b1141dcdf3036f2eb733e61a89',
    'wal-recovery-ordering': 'c5b1e3a6ac65529261da2e5d7daf53777e09accc98c183077778d6ff0e4e7cde',
    'ontology-kg-querying': '5acebac96db67b820f49e6877b5c0dd75d57769b4eec02bedcf3c1deffc67351',
    'telecom-entity-resolution': '461b009136c27f2f659d025ff2815ac20e61530a99becafd3a1ab9c0d9a1f1e8',
}
_ZSTD = {
    'cargo-flight-dispatch': '6ed7f6a49340060456e2f8949531ac656231859b52ff3a4c7b966aa3d9e7ab61',
    'sound-change-cascade': '8db9e3778cdf107121d54009c819d69f09aedcd1213d78b2e6d6c72c4215af84',
    'session-window-debug': '8db9e3778cdf107121d54009c819d69f09aedcd1213d78b2e6d6c72c4215af84',
    'wal-recovery-ordering': 'f260370ab866e96c54e506aa3d8993924645adce680ec829e8dbc98d71df8b65',
    'ontology-kg-querying': 'ddcb21c58a85d54355c1bd988876cc8bc75f18c19b6f95ee2cfcb499c02b46f6',
    'telecom-entity-resolution': 'fa12c2f646a3604b78037446b9765bd9e895a7b1b4d0bc8663f80fae423c7908',
}


class VerifierError(RuntimeError):
    """The verifier did not produce a grade. Never count this as an agent miss."""


def _manifest(files: dict[str, bytes]) -> str:
    hashes = {key: sha256(value).hexdigest() for key, value in files.items()}
    return sha256(json.dumps(hashes, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _read(root: Path, paths: list[str], *, lf=False, limit=_MAX_BYTES) -> dict[str, bytes]:
    result = {}
    total = 0
    if not root.is_dir() or root.is_symlink() or root.is_junction():
        raise VerifierError('invalid_root')

    def visit(path):
        nonlocal total
        if path.is_symlink() or path.is_junction():
            raise VerifierError('linked_artifact')
        if not path.exists():
            return
        if path.is_dir():
            for child in sorted(path.iterdir()):
                visit(child)
            return
        meta = path.stat()
        if not stat.S_ISREG(meta.st_mode) or meta.st_nlink != 1:
            raise VerifierError('invalid_artifact')
        total += meta.st_size
        if total > limit or len(result) >= _MAX_FILES:
            raise VerifierError('oversized_submission')
        buf = path.read_bytes()
        result[path.relative_to(root).as_posix()] = buf.replace(b'\r\n', b'\n') if lf else buf

    for rel in paths:
        path = root
        for part in PurePosixPath(rel).parts:
            if part == '..' or ':' in part or '/' in part or '\\' in part:
                raise VerifierError('invalid_path')
            path = path / part
            if path.is_symlink() or path.is_junction():
                raise VerifierError('linked_artifact')
        visit(path)
    return result


def _source(tasks: Path, name: str, *, oracle=False) -> dict[str, bytes]:
    if name not in _PINS:
        raise VerifierError('unknown_task')
    paths = ['solution'] if oracle else ['instruction.md', 'task.toml', 'environment', 'tests']
    files = _read(Path(tasks) / name, paths, lf=True, limit=_SOURCE_LIMIT)
    if _manifest(files) != _PINS[name][int(oracle)]:
        raise VerifierError('oracle_digest' if oracle else 'task_digest')
    return files


def source_digests(tasks: Path, name: str) -> dict[str, str]:
    """Check task inputs and return the pins for a local evaluation plan.

    The oracle and runtime pins are expectations. They are checked separately
    by control() and by each Linux boot and need not exist at planning time.
    """
    _source(tasks, name)
    return dict(revision=REVISION, task_sha256=_PINS[name][0], oracle_sha256=_PINS[name][1],
                image_sha256=_BASE[name], compressed_image_sha256=_ZSTD[name],
                kernel_sha256=_KERNEL, qemu_sha256=_QEMU)


def _public(files: dict[str, bytes], name: str) -> dict[str, bytes]:
    prefix = 'environment/app/' if name == 'wal-recovery-ordering' else 'environment/'
    return {path.removeprefix(prefix): data for path, data in files.items()
            if path.startswith(prefix) and path not in {
                'environment/Dockerfile', 'environment/uv.lock', 'environment/pyproject.toml'}}


def prepare(tasks: Path, name: str, dest: Path) -> str:
    """Mirror the task's /app contents and return the common Windows adaptation."""
    files = _source(tasks, name)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink() or dest.is_junction() or any(dest.iterdir()):
        raise VerifierError('workspace_not_empty')
    for rel, data in _public(files, name).items():
        path = dest / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    note = ('Local evaluation: your current working directory represents /app. '
            'Use relative paths here. Submit your changes as files in this directory. '
            'The verifier runs separately on offline Linux at the original paths. '
            'Do not access files outside this workspace or use the network. '
            'The local run budget supersedes the time limit in the original task.')
    if name == 'cargo-flight-dispatch':
        note += (' For local checks use --output flight_plan.json. The verifier supplies '
                 'the original output directory and reruns your planner. Use the Python '
                 'standard library only. No extra pip or apt packages can be installed. '
                 'Leave requirements.txt and apt-packages.txt empty.')
    if name == 'ontology-kg-querying':
        note += (' The Linux verifier provides rdflib 7.1.4 and the Python standard library. '
                 'The Windows workspace does not have rdflib installed. No extra packages '
                 'can be installed. Leave requirements.txt empty.')
    if name == 'telecom-entity-resolution':
        (dest / 'output').mkdir()
        note += (' Write output/customer_clusters.json locally. Only this file will be scored. '
                 'Leave the input CSVs unchanged. Use the Python standard library.')
    return note + '\n\n' + files['instruction.md'].decode('utf-8')


def _artifacts(files, workspace):
    return _read(Path(workspace), _artifact_paths(files))


def _artifact_paths(files):
    spec = tomllib.loads(files['task.toml'].decode('utf-8'))
    paths = spec['artifacts']
    if not paths or any(not path.startswith('/app/') for path in paths):
        raise VerifierError('artifact_paths')
    return [path.removeprefix('/app/') for path in paths]


def _declared(path, wanted):
    return any(not p or path == p or p.endswith('/') and path.startswith(p) for p in wanted)


def _validate_artifacts(artifacts, wanted):
    if not isinstance(artifacts, dict):
        raise VerifierError('invalid_artifact')
    if len(artifacts) > _MAX_FILES:
        raise VerifierError('oversized_submission')
    total = 0
    for path, data in artifacts.items():
        if not isinstance(path, str) or not isinstance(data, bytes):
            raise VerifierError('invalid_artifact')
        if (not _declared(path, wanted) or any(c in path for c in ('\0', ':', '\\'))
                or any(part in ('', '.', '..') for part in path.split('/'))
                or any(str(parent) in artifacts for parent in PurePosixPath(path).parents)):
            raise VerifierError('invalid_path')
        total += len(data)
        if total > _MAX_BYTES:
            raise VerifierError('oversized_submission')


def collect_artifacts(tasks: Path, name: str, workspace: Path) -> dict[str, bytes]:
    """Read a submission once, preserving its bytes and only declared /app paths."""
    try:
        return _artifacts(_source(tasks, name), workspace)
    except OSError:
        raise VerifierError('verifier_io') from None


def artifact_digest(artifacts: dict[str, bytes]) -> str:
    """Digest a saved submission with the same manifest format as verify()."""
    _validate_artifacts(artifacts, [''])
    return _manifest(artifacts)


def _digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def _fetch(url, path, digest, authorize=None):
    if path.is_file() and _digest(path) == digest:
        return path
    request = urllib.request.Request(url)
    if authorize is not None:
        request.add_unredirected_header('Authorization', 'Bearer ' + authorize())
        request.add_header('Accept', 'application/vnd.oci.image.index.v1+json, '
                           'application/vnd.oci.image.manifest.v1+json')
    with urllib.request.urlopen(request, timeout=90) as response:
        data = response.read()
    if sha256(data).hexdigest() != digest:
        raise VerifierError('download_digest')
    path.write_bytes(data)
    return path


def _layers(files, cache):
    """Follow the pinned multi-arch manifest to the Linux x86-64 OCI layers."""
    bearer = None

    def authorize():
        nonlocal bearer
        if bearer is None:
            url = 'https://auth.docker.io/token?service=registry.docker.io&scope=repository:library/python:pull'
            with urllib.request.urlopen(url, timeout=30) as response:
                bearer = json.load(response)['token']
        return bearer

    def fetch(kind, ref):
        if not re.fullmatch(r'sha256:[0-9a-f]{64}', ref):
            raise VerifierError('oci_reference')
        url = 'https://registry-1.docker.io/v2/library/python/' + kind + '/' + ref
        return _fetch(url, cache / ref[7:], ref[7:], authorize)

    line = re.search(rb'FROM python:[\w.-]+@(sha256:[0-9a-f]+)', files['tests/Dockerfile'])
    index = json.loads(fetch('manifests', line[1].decode()).read_bytes())
    arch = next(x for x in index['manifests'] if x['platform']['os'] == 'linux'
                and x['platform']['architecture'] == 'amd64')
    image = json.loads(fetch('manifests', arch['digest']).read_bytes())
    return [fetch('blobs', item['digest']) for item in image['layers']]


def _wheels(files, cache):
    lock = tomllib.loads(files['tests/uv.lock'].decode())
    version = re.fullmatch(r'==(3\.1[23])\.\*', lock['requires-python'])[1]

    def fetch(dist):
        wheel = next(w for w in dist['wheels'] if w['url'].endswith('-any.whl')
                     or ('manylinux' in w['url'] and 'x86_64' in w['url']))
        url = wheel['url']
        if not url.startswith('https://files.pythonhosted.org/'):
            raise VerifierError('wheel_host')
        return _fetch(url, cache / url.rsplit('/', 1)[1], wheel['hash'].removeprefix('sha256:'))

    with ThreadPoolExecutor(4) as pool:
        packages = [p for p in lock['package'] if not p['source'].get('virtual') and p['name'] != 'colorama']
        return version, list(pool.map(fetch, packages))


class _Archive:
    """Write Linux newc streams without extracting POSIX links onto the host."""

    def __init__(self, stream):
        self.stream = stream
        self.dirs = {''}
        self.inode = 0

    def entry(self, name, data=b'', mode=stat.S_IFREG | 0o644, dev=(0, 0)):
        if name.startswith('/') or '..' in name.split('/') or '\0' in name:
            raise VerifierError('cpio_path')
        parent = name.rpartition('/')[0]
        if parent not in self.dirs:
            self.entry(parent, mode=stat.S_IFDIR | 0o755)
        if stat.S_ISDIR(mode):
            self.dirs.add(name)
        self.inode += 1
        path = name.encode() + b'\0'
        fields = (self.inode, mode, 0, 0, 1, 0, len(data), 0, 0, *dev, len(path), 0)
        self.stream.write(b'070701' + b''.join(b'%08x' % item for item in fields) + path)
        self.stream.write(b'\0' * (-(110 + len(path)) % 4))
        self.stream.write(data)
        self.stream.write(b'\0' * (-len(data) % 4))

    def image(self, layers, version, wheels):
        for path in layers:
            with tarfile.open(path, 'r:gz') as archive:
                for item in archive:
                    if PurePosixPath(item.name).name.startswith('.wh.'):
                        raise VerifierError('unsupported_whiteout')
                    if item.isdir():
                        self.entry(item.name, mode=stat.S_IFDIR | item.mode)
                    elif item.issym():
                        self.entry(item.name, item.linkname.encode(), stat.S_IFLNK | 0o777)
                    elif item.isfile() or item.islnk():
                        self.entry(item.name, archive.extractfile(item).read(), stat.S_IFREG | item.mode)
                    else:
                        raise VerifierError('unsupported_tar_entry')
        site = f'usr/local/lib/python{version}/site-packages/'
        for wheel in wheels:
            with zipfile.ZipFile(wheel) as archive:
                for item in archive.infolist():
                    if item.is_dir():
                        continue
                    if '.data/scripts/' in item.filename:
                        self.entry('usr/local/bin/' + item.filename.split('/')[-1], archive.read(item), 0o100755)
                    else:
                        self.entry(site + item.filename, archive.read(item))
        self.entry('dev/console', mode=stat.S_IFCHR | 0o600, dev=(5, 1))
        self.entry('TRAILER!!!')


def build(tasks: Path, name: str, runtime: Path, *, compress=False) -> str:
    """Build an offline guest from content-addressed Python image layers and locked wheels."""
    files = _source(tasks, name)
    runtime = Path(runtime)
    cache = runtime / 'cache'
    cache.mkdir(parents=True, exist_ok=True)
    _fetch(_KERNEL_URL, runtime / 'linux', _KERNEL)
    layers = _layers(files, cache)
    version, wheels = _wheels(files, cache)
    target = runtime / (name + '.cpio')
    with target.open('wb') as stream:
        _Archive(stream).image(layers, version, wheels)
    if _digest(target) != _BASE[name]:
        raise VerifierError('image_digest')
    if compress:
        import zstandard
        compressed = runtime / (name + '.cpio.zst')
        with target.open('rb') as source, compressed.open('wb') as stream:
            zstandard.ZstdCompressor(level=2, write_checksum=True).copy_stream(source, stream)
            stream.write(b'\0' * (-stream.tell() % 4))
        if _digest(compressed) != _ZSTD[name]:
            raise VerifierError('compressed_image_digest')
        return _ZSTD[name]
    return _BASE[name]


# Separate serial ports for the console and the controller's single verdict.
# A child's stdout is never interpreted as a reward. No host share is mounted.
_INIT = b'''#!/bin/bash
set -eu
export PATH=/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin HOME=/root LANG=C.UTF-8
export LITELLM_LOCAL_MODEL_COST_MAP=True PIP_NO_INDEX=1 UV_OFFLINE=1
mount -t devtmpfs devtmpfs /dev
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mkdir -p /dev/pts /dev/shm /logs/verifier /logs/agent /app /output /run
mount -t devpts devpts /dev/pts
mount -t tmpfs tmpfs /dev/shm
chmod 700 /logs/verifier
chmod 600 /dev/ttyS1
python3 -I -S /control.py > /dev/ttyS1
python3 -I -S -c 'import ctypes; ctypes.CDLL(None).reboot(0x4321fedc)'
'''

_CONTROL = rb'''
import base64, hashlib, json, os, subprocess, sys, tempfile
from pathlib import Path

config = json.loads(Path('/run/params.json').read_bytes())
oracle = config['oracle']
command = ['/bin/bash', '/solution/solve.sh' if oracle else '/tests/test.sh']
if config.get('telecom'):
    Path('/app/output').mkdir(exist_ok=True)
    if oracle:
        # The upstream wrapper downloads pandas with uvx. The locked guest
        # already contains that exact version, so run its script offline.
        command = [sys.executable, '/solution/solve.py']
        os.environ['OPENBLAS_NUM_THREADS'] = '1'
with tempfile.TemporaryFile() as stream:
    run = subprocess.run(command, cwd=config['cwd'], stdin=subprocess.DEVNULL,
                         stdout=stream, stderr=subprocess.STDOUT)
    stream.seek(0)
    out = {'code': run.returncode, 'log_sha256': hashlib.file_digest(stream, 'sha256').hexdigest()}
    if config.get('diagnose'):
        stream.seek(max(0, stream.seek(0, 2) - 12000))
        sys.stderr.buffer.write(stream.read())
if oracle:
    output = Path('/app/output') if config.get('telecom') else Path('/app')
    files = {str(p.relative_to('/app')): base64.b64encode(p.read_bytes()).decode('ascii')
             for p in output.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    out['files'] = files
else:
    logs = Path('/logs/verifier')
    reward = logs / 'reward.txt'
    if reward.is_file():
        out['reward'] = reward.read_text().strip()
    if (logs / 'reward.json').is_file():
        out['reported'] = json.loads((logs / 'reward.json').read_bytes())['reward']
    if (logs / 'ctrf.json').is_file():
        data = (logs / 'ctrf.json').read_bytes()
        out['ctrf_sha256'] = hashlib.sha256(data).hexdigest()
        rows = json.loads(data)['results']['tests']
        if not isinstance(rows, list) or any(row.get('status') not in
                ('passed', 'failed', 'skipped', 'pending', 'other') for row in rows):
            raise ValueError('invalid_ctrf')
        out['tests'] = len(rows)
        out['tests_passed'] = sum(row['status'] == 'passed' for row in rows)
        if config.get('diagnose'):
            for row in rows:
                if row['status'] == 'failed':
                    print(str(row.get('name', ''))[:150], str(row.get('message', ''))[-400:], file=sys.stderr)
        skipped = sum(row['status'] == 'skipped' for row in rows)
        if skipped:
            out['tests_skipped'] = skipped
    out['infra'] = (logs / 'worker-setup-error').exists() or (logs / 'infrastructure-error.txt').exists()
print(json.dumps(out), flush=True)
'''


def _payload(stream, name, files, artifacts, *, oracle=None, diagnose=False):
    cwd = {'session-window-debug': '/tests', 'ontology-kg-querying': '/app'}.get(name, '/')
    cpio = _Archive(stream)
    cpio.entry('init', _INIT, 0o100755)
    cpio.entry('control.py', _CONTROL)
    args = dict(oracle=oracle is not None, cwd='/app' if oracle else cwd, diagnose=diagnose,
                telecom=name == 'telecom-entity-resolution')
    cpio.entry('run/params.json', json.dumps(args).encode())
    for rel, data in sorted(artifacts.items()):
        cpio.entry('app/' + rel, data)
    if oracle is None:
        for rel, data in files.items():
            if rel.startswith('tests/'):
                cpio.entry(rel, data, 0o100755 if rel.endswith('.sh') else 0o100644)
            if name == 'cargo-flight-dispatch' and rel.startswith('tests/data/'):
                cpio.entry('app/' + rel.removeprefix('tests/'), data)
    else:
        for rel, data in oracle.items():
            cpio.entry(rel, data, 0o100755 if rel.endswith('.sh') else 0o100644)
    cpio.entry('TRAILER!!!')


def _boot(name, files, artifacts, runtime, *, oracle=None, diagnostics=None):
    runtime = Path(runtime).resolve()
    kernel = runtime / 'linux'
    exe = runtime / 'qemu/qemu-system-x86_64.exe'
    image = runtime / (name + '.cpio.zst')
    if not image.exists():
        image = runtime / (name + '.cpio')
    if not exe.is_file() or not kernel.is_file() or not image.is_file():
        raise VerifierError('runtime_missing')
    if _digest(exe) != _QEMU:
        raise VerifierError('qemu_digest')
    if _digest(kernel) != _KERNEL:
        raise VerifierError('kernel_digest')
    if _digest(image) != (_ZSTD if image.suffix == '.zst' else _BASE)[name]:
        raise VerifierError('image_digest')
    with tempfile.TemporaryDirectory(dir=runtime) as folder:
        root = Path(folder)
        with (root / 'guest.cpio').open('wb') as stream:
            with image.open('rb') as base:
                shutil.copyfileobj(base, stream, 1024 * 1024)
            _payload(stream, name, files, artifacts, oracle=oracle, diagnose=diagnostics is not None)
        cmd = [str(exe), '-L', str(exe.parent / 'share'), '-no-user-config', '-nodefaults',
               '-no-reboot', '-display', 'none', '-monitor', 'none', '-nic', 'none',
               '-serial', 'file:console.log', '-serial', 'file:verdict.json', '-machine', 'pc',
               '-accel', 'tcg,thread=single', '-cpu', 'max', '-m', '1536', '-smp', '2',
               '-kernel', str(kernel), '-initrd', 'guest.cpio', '-append',
               'console=ttyS0,115200 panic=1 rdinit=/init loglevel=5']
        budget = tomllib.loads(files['task.toml'].decode())['verifier']['timeout_sec']
        start = time.monotonic()
        try:
            proc = subprocess.run(cmd, cwd=root, capture_output=True, stdin=subprocess.DEVNULL,
                                  timeout=budget * 3 + 120,
                                  creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        except subprocess.TimeoutExpired:
            raise VerifierError('guest_timeout') from None
        finally:
            if diagnostics is not None and (root / 'console.log').is_file():
                shutil.copyfile(root / 'console.log', diagnostics)
        elapsed = time.monotonic() - start
        if proc.returncode != 0:
            raise VerifierError('guest_exit')
        try:
            verdict = json.loads((root / 'verdict.json').read_bytes())
            if not isinstance(verdict, dict):
                raise ValueError('verdict format')
        except (OSError, ValueError):
            raise VerifierError('guest_protocol') from None
        return verdict, elapsed


def _score(name, result, seconds, artifacts):
    """A zero needs a valid verdict and test report just as a one does."""
    if not isinstance(result, dict) or result.get('infra') is not False:
        raise VerifierError('verifier_setup')
    fields = {'code', 'log_sha256', 'reward', 'ctrf_sha256', 'tests', 'tests_passed', 'infra'}
    if not fields <= set(result) <= fields | {'reported', 'tests_skipped'}:
        raise VerifierError('verifier_fields')
    if any(not isinstance(result[k], str) or not re.fullmatch('[a-f0-9]{64}', result[k])
           for k in ('log_sha256', 'ctrf_sha256')):
        raise VerifierError('verifier_digest')
    if result['reward'] not in ('0', '1'):
        raise VerifierError('verifier_reward')
    reward = float(result['reward'])
    # ontology-kg-querying reports a normal failing submission with exit 1.
    expected = int(name == 'ontology-kg-querying' and not reward)
    if type(result['code']) is not int or result['code'] != expected:
        raise VerifierError('verifier_exit')
    if 'reported' in result and (type(result['reported']) not in (int, float)
                                 or result['reported'] != reward):
        raise VerifierError('conflicting_rewards')
    total, passed = result['tests'], result['tests_passed']
    skipped = result.get('tests_skipped', 0)
    if (any(type(n) is not int for n in (total, passed, skipped)) or total < 1
            or min(passed, skipped) < 0 or passed + skipped > total):
        raise VerifierError('verifier_report')
    # The upstream cargo judge explicitly treats a skipped pytest case as successful.
    accepted = passed + skipped if name == 'cargo-flight-dispatch' else passed
    if (accepted == total and passed > 0) != bool(reward):
        raise VerifierError('verifier_report')
    return dict(reward=reward, passed=reward == 1, seconds=seconds, log_sha256=result['log_sha256'],
                artifacts_sha256=_manifest(artifacts), tests=total, tests_passed=passed,
                tests_skipped=skipped, ctrf_sha256=result['ctrf_sha256'])


def verify_artifacts(tasks: Path, name: str, artifacts: dict[str, bytes], runtime: Path) -> dict:
    """Replay a saved submission without consulting a mutable agent workspace."""
    try:
        files = _source(tasks, name)
        if not isinstance(artifacts, dict):
            raise VerifierError('invalid_artifact')
        artifacts = artifacts.copy()
        _validate_artifacts(artifacts, _artifact_paths(files))
        verdict, elapsed = _boot(name, files, artifacts, runtime)
        return _score(name, verdict, elapsed, artifacts)
    except OSError:
        raise VerifierError('verifier_io') from None


def verify(tasks: Path, name: str, workspace: Path, runtime: Path) -> dict:
    """Grade a completed submission in a fresh guest, never on the Windows host."""
    artifacts = collect_artifacts(tasks, name, workspace)
    return verify_artifacts(tasks, name, artifacts, runtime)


def control(tasks: Path, name: str, runtime: Path, *, oracles=None) -> dict:
    """Check the untouched task, run the pinned oracle, and grade its output separately."""
    files = _source(tasks, name)
    oracle = _source(oracles or tasks, name, oracle=True)
    public = _public(files, name)
    wanted = _artifact_paths(files)

    def grade(data):
        artifacts = {key: value for key, value in data.items() if _declared(key, wanted)}
        _validate_artifacts(artifacts, wanted)
        result, elapsed = _boot(name, files, artifacts, runtime)
        return _score(name, result, elapsed, artifacts)

    baseline = grade(public)
    solved, _ = _boot(name, files, public, runtime, oracle=oracle)
    if (type(solved.get('code')) is not int or solved['code'] != 0
            or not isinstance(solved.get('files'), dict)):
        raise VerifierError('oracle_exit')
    try:
        output = {p: base64.b64decode(b, validate=True) for p, b in solved['files'].items()}
    except (ValueError, TypeError):
        raise VerifierError('oracle_payload') from None
    check = grade(output)
    if baseline['passed'] or not check['passed']:
        raise VerifierError('control_mismatch')
    return {'baseline': baseline, 'oracle': check}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'build', 'control', 'verify'))
    parser.add_argument('name', choices=tuple(_PINS))
    parser.add_argument('--tasks', type=Path, required=True)
    parser.add_argument('--runtime', type=Path)
    parser.add_argument('--workspace', type=Path)
    parser.add_argument('--oracles', type=Path)
    parser.add_argument('--compress', action='store_true')
    args = parser.parse_args(argv)
    if args.action != 'prepare' and args.runtime is None:
        parser.error('--runtime is required for this action')
    if args.action in ('prepare', 'verify') and args.workspace is None:
        parser.error('--workspace is required for this action')
    if args.action == 'prepare':
        print(prepare(args.tasks, args.name, args.workspace))
    elif args.action == 'build':
        print(build(args.tasks, args.name, args.runtime, compress=args.compress))
    elif args.action == 'verify':
        print(json.dumps(verify(args.tasks, args.name, args.workspace, args.runtime)))
    else:
        print(json.dumps(control(args.tasks, args.name, args.runtime, oracles=args.oracles)))


if __name__ == '__main__':
    try:
        main()
    except VerifierError as exc:
        raise SystemExit(str(exc)) from None
