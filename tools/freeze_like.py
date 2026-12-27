"""Подготовить новый план Rivet по аудиту доверенного локального прогона или среза."""

import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from bench import study
from tools import compare, paired


def _baseline(root):
    plan = paired._read(root / 'plan.json')
    if plan['schema'] != 2 or plan['kind'] not in ('full', 'calibration'):
        raise ValueError('Нужен полный план или калибровка схемы 2')
    if plan['source'].keys() != set(study._SOURCES):
        raise ValueError('Неизвестный набор исходников')
    peers = plan['peers']
    hashes = [peers[name]['sha256'] for name in paired.PEERS] + [peers['freehand']['source_sha256']]
    if peers.keys() != set(paired.PEERS) or not all(re.fullmatch('[0-9a-f]{64}', h) for h in hashes):
        raise ValueError('Неверные контрольные суммы соперников')
    result, _ = paired.verify(root)
    if result['id'] != plan['id']:
        raise ValueError('План изменился за время сверки')
    paired._check_frozen(root, plan['source'])
    return plan


def _check_tree(root, expected):
    paired._check_frozen(root, expected)
    # An unlisted package could shadow a checked module of the same name.
    frozen = root / 'frozen'
    files = {p.relative_to(frozen).as_posix() for p in frozen.rglob('*')
             if p.is_symlink() or p.is_junction() or not p.is_dir()}
    if files != expected.keys():
        raise ValueError('Посторонние файлы в каталоге исходников')


def _stage(before, tmp, plan):
    expected = plan['source'].copy()
    for name in study._SOURCES:
        current = name.startswith('rivet/')
        source = (study._ROOT if current else before / 'frozen') / name
        if source.resolve(strict=True) != source or not source.is_file():
            raise ValueError(f'Ожидался локальный файл: {name}')
        if current:
            expected[name] = hashlib.sha256(source.read_bytes()).hexdigest()
        target = tmp / 'frozen' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    # Check the actual import tree after copying, before the child imports anything from it.
    _check_tree(tmp, expected)
    return expected


_FREEZE = '''
import sys
sys.path.insert(0, sys.argv[1])
from bench import study
study.freeze(sys.argv[2], sys.argv[3], int(sys.argv[4]))
'''


def _verify(root, old, expected):
    plan = paired._read(root / 'plan.json')
    if (plan['id'] == old['id'] or plan['created'] == old['created']
            or plan['rivet'] != study.__version__ or plan['source'] != expected):
        raise ValueError('Неверный идентификатор, версия или исходники нового плана')
    _check_tree(root, expected)
    a, b = compare._inputs(old), compare._inputs(plan)
    changed = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
    if changed:
        raise ValueError('Различаются условия: ' + ', '.join(changed))
    summary = paired._read(root / 'summary.json', sealed=False)
    entries = {'plan.json', 'summary.json', 'report.md', 'attempts', 'scores', 'frozen'}
    if (summary['id'] != plan['id'] or summary['valid'] or summary['totals']['attempts']
            or any(any((root / name).iterdir()) for name in ('attempts', 'scores'))
            or {p.name for p in root.iterdir()} != entries):
        raise ValueError('Ожидался новый план без результатов')
    return plan


def freeze_like(before, target):
    before, target = Path(before).resolve(strict=True), Path(target)
    target = target.parent.resolve(strict=True) / target.name
    if os.path.lexists(target):
        raise FileExistsError(target)
    if ':' in target.name or target.is_reserved() or any(p.samefile(before) for p in target.parents):
        raise ValueError('Нужен новый каталог вне исходного прогона')
    old = _baseline(before)
    with tempfile.TemporaryDirectory(prefix='.freeze-', dir=target.parent) as directory:
        tmp = Path(directory)
        expected = _stage(before, tmp, old)
        root = tmp / 'study'
        env = {k: os.environ[k] for k in ('SYSTEMROOT', 'WINDIR', 'SYSTEMDRIVE', 'COMSPEC', 'PATHEXT', 'OS',
                                         'PROCESSOR_ARCHITECTURE', 'NUMBER_OF_PROCESSORS', 'PROGRAMFILES',
                                         'PROGRAMFILES(X86)') if k in os.environ}
        env.update(TEMP=directory, TMP=directory, TMPDIR=directory)
        child = subprocess.run([sys.executable, '-I', '-S', '-B', '-X', 'utf8', '-c', _FREEZE,
                                tmp / 'frozen', root, old['kind'], str(old['jobs'])],
                               cwd=tmp, env=env, stdin=subprocess.DEVNULL, capture_output=True,
                               encoding='utf-8', errors='replace')
        if child.returncode:
            raise ValueError('Ошибка создания плана: ' + child.stderr.strip().split('\n')[-1])
        plan = _verify(root, old, expected)
        if os.path.lexists(target):
            raise FileExistsError(target)
        root.rename(target)  # Windows refuses an existing destination, including a racing creation.
    return plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('before', type=Path, metavar='BEFORE', help='доверенный каталог с audit.json')
    parser.add_argument('new', type=Path, metavar='NEW', help='новый каталог вне исходного прогона')
    args = parser.parse_args(argv)
    try:
        plan = freeze_like(args.before, args.new)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, OverflowError, RecursionError) as exc:
        print(f'Ошибка подготовки: {exc}', file=sys.stderr)
        return 1
    print(f"{plan['kind']} · план {plan['id']} · запусков 0/{len(plan['slots'])} · {args.new / 'plan.json'}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
