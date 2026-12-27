"""Prepare or verify local inputs for bench.panel without contacting a model."""

from __future__ import annotations

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import tempfile

from bench import coding_eval, panel_plan, questions, terminal_verifier as linux
from .panel_data import read_panel


REMOTE = 'https://github.com/harbor-framework/terminal-bench.git'


def _tasks(data):
    folder = data / 'public-sources' / 'tb4'
    if not folder.exists():
        folder.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            clone = Path(tmp) / 'checkout'

            def git(*args):
                subprocess.run(['git', '-c', 'core.autocrlf=false', '-c', 'core.longpaths=true', *args],
                               stdin=subprocess.DEVNULL, cwd=tmp, check=True, timeout=900)

            git('init', '--quiet', str(clone))
            git('-C', str(clone), 'remote', 'add', 'origin', REMOTE)
            git('-C', str(clone), 'sparse-checkout', 'set', '--cone', *('tasks/' + n for n in linux.TASKS))
            git('-C', str(clone), 'fetch', '--no-tags', '--depth=1', '--filter=blob:none', 'origin', linux.REVISION)
            git('-C', str(clone), 'checkout', '--quiet', '--detach', linux.REVISION)
            clean = Path(tmp) / 'verified'
            (clean / 'tasks').mkdir(parents=True)
            for name in linux.TASKS:
                linux.source_digests(clone / 'tasks', name)
                linux._source(clone / 'tasks', name, oracle=True)
                (clone / 'tasks' / name).rename(clean / 'tasks' / name)
            (clone / 'README.md').rename(clean / 'README.md')
            clean.rename(folder)
    for name in linux.TASKS:
        linux.source_digests(folder / 'tasks', name)


def fetch(data):
    questions.fetch(data / 'public-sources')
    coding_eval.fetch(data / 'coding-source' / 'test6.jsonl')
    _tasks(data)


def _verify(path, expected):
    if not path.is_file():
        raise ValueError('Missing runtime component: ' + path.name)
    with path.open('rb') as stream:
        if file_digest(stream, 'sha256').hexdigest() != expected:
            raise ValueError('Runtime digest mismatch: ' + path.name)


def verify_runtime(data):
    runtime = data / 'linux-runner'
    _verify(runtime / 'qemu/qemu-system-x86_64.exe', linux._QEMU)
    _verify(runtime / 'linux', linux._KERNEL)
    for name in linux.TASKS:
        path = runtime / (name + '.cpio.zst')
        if path.exists():
            _verify(path, linux._ZSTD[name])
        else:
            _verify(path.with_suffix(''), linux._BASE[name])


def verify(data, *, reference=None, clients=False, runtime=False):
    """Rebuild samples, prompts and the schedule without reading model responses."""
    expected = read_panel(reference).plan if reference else {}
    inv = panel_plan.Inventory(data, expected.get('coding_count', 24), expected.get('seed', panel_plan.SEED))
    spec = inv.protocol()
    if clients:
        spec['clients'] = panel_plan.clients.identity()
    if expected:
        changed = sorted(k for k, value in spec.items() if value != expected.get(k))
        if changed:
            raise ValueError('Differs from the published experiment: ' + ', '.join(changed))
    if runtime:
        verify_runtime(data)
    return dict(suites=spec['suites'], slots=len(spec['slots']), seed=spec['seed'],
                reference=expected.get('id'), checked_clients=clients, checked_runtime=runtime)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('fetch', 'build', 'check', 'controls'))
    p.add_argument('data', type=Path, help='Private data directory outside this repository')
    p.add_argument('--reference', type=Path, help='Require agreement with an exported experiment')
    p.add_argument('--clients', action='store_true', help='Check installed CLI versions and hashes')
    p.add_argument('--runtime', action='store_true', help='Check Linux image, kernel and QEMU hashes')
    p.add_argument('--oracles', type=Path, help='Optional separate tasks directory with reference solutions')
    args = p.parse_args(argv)
    data = args.data.resolve()
    if data.is_relative_to(panel_plan.ROOT):
        p.error('Keep data outside the checkout')
    if (args.reference or args.clients or args.runtime) and args.action != 'check':
        p.error('--reference, --clients and --runtime require check')
    if args.oracles and args.action != 'controls':
        p.error('--oracles requires controls')
    if args.action == 'check':
        print(json.dumps(verify(data, reference=args.reference, clients=args.clients, runtime=args.runtime)))
        return
    if args.action == 'fetch':
        fetch(data)
        print(json.dumps(verify(data)))
        return
    runtime = data / 'linux-runner'
    tasks = data / 'public-sources/tb4/tasks'
    if args.action == 'build':
        for name in linux.TASKS:
            print(name, linux.build(tasks, name, runtime, compress=True), flush=True)
        return
    verify_runtime(data)
    for name in linux.TASKS:
        control = linux.control(tasks, name, runtime, oracles=args.oracles)
        print(json.dumps(dict(task=name, **control)), flush=True)


if __name__ == '__main__':
    main()
