"""Автономный срез опубликованных оценок доверенного локального прогона Rivet."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from bench import study
from tools import paired


def _published(scores):
    # A directory scan need not be atomic. Equal scans of an append-only set
    # identify a cut between them. Never expand it while copying or replaying.
    previous = None
    for _ in range(4):
        names = {n for n in os.listdir(scores) if n.endswith('.json')}
        if names == previous:
            return sorted(names)
        if previous is not None and not previous <= names:
            raise ValueError('Исчезла опубликованная оценка')
        previous = names
    raise ValueError('Не удалось зафиксировать список оценок')


def _inventory(root, names):
    plan = paired._read(root / 'plan.json')
    records = {}
    for name in names:
        score = paired._read(root / 'scores' / name)
        records[name] = dict(attempt=score['submission'], score=score['id'])
    return plan, study._seal(dict(plan=plan['id'], records=records))


def _snapshot(source, root):
    for folder in ('attempts', 'scores'):
        path = source / folder
        if not path.is_dir() or path.is_symlink() or path.is_junction():
            raise ValueError(f'Ожидался локальный каталог: {folder}')
        (root / folder).mkdir(parents=True)
    names = _published(source / 'scores')
    plan, cut = _inventory(source, names)
    owners, _ = paired._slots(plan)
    if plan['schema'] != 2 or plan['source'].keys() != set(study._SOURCES):
        raise ValueError('Неизвестный набор исходников')

    def copy(relative):
        path = source / relative
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError(f'Ожидался локальный файл: {relative}')
        shutil.copyfile(path, root / relative)

    copy('plan.json')
    for name in names:
        copy(Path('scores') / name)
        copy(Path('attempts') / name)
    if paired._read(root / 'plan.json') != plan:
        raise ValueError('План изменился при копировании')
    paired._records(root, plan, owners, cut=cut)
    for name in study._SOURCES:
        relative = Path('frozen') / name
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        copy(relative)
    paired._check_frozen(root, plan['source'])
    return cut


_REPLAY = '''
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from bench import study
root = Path.cwd().parent
plan, tasks = study._load(root, live=False)
rows, _, _ = study._restore(root, plan, tasks)
study._publish(root, plan, rows)
study.audit(root)
'''


def verify(root):
    """Check an existing cut offline, including fields absent from aggregate metrics."""
    result, _, cut = paired.verify(root, require_checkpoint=True)
    return cut, result


def checkpoint(source, target):
    source = Path(source).resolve(strict=True)
    if os.path.lexists(target):
        raise FileExistsError(target)
    target = Path(target).resolve()
    # Windows extended-length and ordinary paths can name the same directory.
    if target.is_relative_to(source) or any(p.exists() and p.samefile(source) for p in target.parents):
        raise ValueError('Срез должен находиться вне исходного прогона')
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.checkpoint-', dir=target.parent) as tmp:
        root = Path(tmp) / 'study'
        cut = _snapshot(source, root)
        env = dict(TEMP=tmp, TMP=tmp, TMPDIR=tmp)
        if os.name == 'nt':
            env['SystemRoot'] = os.environ['SystemRoot']
        replay = subprocess.run([sys.executable, '-I', '-S', '-B', '-X', 'utf8', '-c', _REPLAY],
                                cwd=root / 'frozen', env=env, stdin=subprocess.DEVNULL,
                                capture_output=True, encoding='utf-8', errors='replace')
        if replay.returncode:
            raise ValueError('Ошибка аудита: ' + replay.stderr.strip().split('\n')[-1])
        study._write(root / 'checkpoint.json', cut)
        _, result = verify(root)
        if os.path.lexists(target):
            raise FileExistsError(target)
        root.rename(target)  # Same volume; Windows rename refuses a concurrent creation.
    return cut, result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('target', type=Path, nargs='?', help='новый каталог вне прогона')
    mode.add_argument('--verify', action='store_true', help='проверить существующий срез без записи')
    args = parser.parse_args(argv)
    try:
        cut, result = verify(args.study) if args.verify else checkpoint(args.study, args.target)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, OverflowError, RecursionError) as exc:
        print(f'Ошибка среза: {exc}', file=sys.stderr)
        return 1
    print(f"Срез {cut['id']} · зачтено {result['valid']}/{result['planned']} · "
          f"сбоев {result['infra']} · {(args.target or args.study) / 'report.md'}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
