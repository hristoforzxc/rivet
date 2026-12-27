"""Собрать сравнение на 24 отложенных задачах ARC-AGI-2 из training."""

import argparse
import json
import os
from pathlib import Path
import re
import sys

from tools import arc_holdout as base


_DATA = base._ROOT / 'bench/data/arc_reserve'
_INDEX = 'ad1d1e87864fe46074991dbd88b23a1f39dde060f9f9dac629e78bc81c9543f6'
_MANIFEST = '894c18318bde51c2fac7c3bd09ac1a38e74df903c03ea2d912c3cf3f276d3689'
_ORIGINAL = '8ff61a4088631726770d6c1d8afcb4b4d794dbbdc0899a773726f0d6f1635617'
_PROTOCOL = 'arc-training-reserve-24-v1'
_COMMIT = 'f3283f727488ad98fe575ea6a5ac981e4a188e49'
_PREFIX = 'rivet-training-v1/'


def _check_selection(index, manifest):
    """Recompute the order from filenames alone before opening any puzzle."""
    if (index['repository'] != 'https://github.com/arcprize/ARC-AGI-2' or index['subset'] != 'training'
            or index['commit'] != _COMMIT or manifest['commit'] != _COMMIT
            or manifest['directory'] != 'data/training' or manifest['index_sha256'] != _INDEX
            or manifest['protocol'] != _PROTOCOL or manifest['positions'] != [801, 824]
            or manifest['ranking'] != _PREFIX or index['ranking'] != _PREFIX
            or (manifest['development'], manifest['reserve'], manifest['population']) != (800, 200, 1000)
            or len(index['dev']) != 800 or len(index['reserve']) != 200):
        raise ValueError('Неверные метаданные резерва ARC')
    rows = index['dev'] + index['reserve']
    if not all(re.fullmatch('[0-9a-f]{8}[.]json', file) and re.fullmatch('[0-9a-f]{64}', sha)
               for file, sha in rows):
        raise ValueError('Недопустимая запись индекса ARC')
    ids = [file[:-5] for file, _ in rows]
    expected = sorted(set(ids), key=lambda name: (base._sha((_PREFIX + name).encode('ascii')), name))
    if ids != expected or len({sha for _, sha in rows}) != len(rows):
        raise ValueError('Нарушен порядок отбора или повторяются задачи ARC')
    selected = [dict(id=file[:-5], sha256=sha) for file, sha in index['reserve'][:24]]
    if selected != manifest['puzzles']:
        raise ValueError('Изменились 24 закреплённые задачи ARC')
    return [item['id'] for item in selected]


def metadata():
    raw = base._read(_DATA / 'manifest.json')
    index_raw = base._read(_DATA / 'index.json')
    if base._sha(raw) != _MANIFEST or base._sha(index_raw) != _INDEX:
        raise ValueError('Не совпадает SHA-256 манифеста или индекса резерва ARC')
    index, manifest = json.loads(index_raw), json.loads(raw)
    _check_selection(index, manifest)
    return raw, index, manifest


def _sources(source):
    # Adapt only the pinned data paths, selection, size checks and report.
    # The prompt, judge, clients and budgets stay identical to the main study.
    replacements = {
        'bench/arc.py': [(_ORIGINAL, _MANIFEST), ('Load the pinned prefix.', 'Load the pinned training reserve.'),
                         ("_DATA / 'evaluation'", "_DATA / 'training'")],
        'tools/arc_compare.py': [
            ('на восьми публичных задачах ARC-AGI-2', 'на 24 резервных задачах ARC-AGI-2 из training'),
            ("arc._DATA / 'evaluation'", "arc._DATA / 'training'"),
            ('bench/data/arc/evaluation/', 'bench/data/arc/training/'),
            ('len(tasks) != 8 or sum(map(len, targets.values())) != 11',
             'len(tasks) != 24 or not all(targets.values())'),
            ('восемь задач ARC с одиннадцатью входами', '24 задачи ARC с тестовыми входами'),
            ('exactly four tasks', 'exactly twelve tasks'), ('arc-agi-2-public-8', _PROTOCOL),
            ('# ARC-AGI-2 · {mode}', '# ARC-AGI-2 · резерв training · {mode}'),
            ('Это первые восемь публичных задач по идентификатору.',
             'Отобраны позиции 801–824 по SHA-256 в публичном разделе training. '
             'Эти 24 задачи входят в резерв из 200 и не относятся к разделу evaluation.'),
        ],
    }
    for name in base._source_inventory(source):
        raw = base._read(source / name)
        for old, new in replacements.get(name, ()):
            raw = base._replace(raw, old, new)
        compile(raw, name, 'exec')
        yield name, raw


def _puzzle(file, digest, training):
    if training is None:
        raw = base._download(base._RAW + _COMMIT + '/data/training/' + file)
    else:
        raw = base._read(training / file)
    if base._sha(raw) != digest:
        raise ValueError(f'Не совпадает SHA-256 файла ARC — {file}')
    return raw


def build(source, out, *, training):
    source, out = Path(source).resolve(strict=True), Path(out).absolute()
    if os.path.lexists(out):
        raise FileExistsError(out)
    if training is not None:
        training = Path(training).resolve(strict=True)
    raw, _, manifest = metadata()
    license_raw = base._read(base._ROOT / 'bench/data/arc/LICENSE')
    if base._sha(license_raw) != manifest['license_sha256']:
        raise ValueError('Не совпадает SHA-256 лицензии ARC')
    files = dict(_sources(source))
    data = {'manifest.json': raw, 'LICENSE': license_raw, 'PROVENANCE.txt': base._read(_DATA / 'PROVENANCE.txt')}
    for puzzle in manifest['puzzles']:
        file = puzzle['id'] + '.json'
        data['training/' + file] = _puzzle(file, puzzle['sha256'], training)
    files.update({'bench/data/arc/' + name: value for name, value in data.items()})
    base._publish_source(out, files)
    return [p['id'] for p in manifest['puzzles']]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=base._ROOT, help='исходники Rivet')
    parser.add_argument('--out', type=Path, required=True, help='новый каталог для протокола training')
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument('--training', type=Path, help='локальный каталог data/training из ARC-AGI-2')
    where.add_argument('--upstream', action='store_true', help='получить 24 закреплённых файла с GitHub')
    args = parser.parse_args(argv)
    try:
        selected = build(args.source, args.out, training=args.training)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, SyntaxError, RuntimeError) as exc:
        print(f'Ошибка подготовки резерва ARC — {exc}', file=sys.stderr)
        return 1
    print(f'{_PROTOCOL} · {len(selected)} задач · {_MANIFEST} · {args.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
