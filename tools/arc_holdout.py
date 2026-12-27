"""Собрать каталог сравнения ARC-AGI-2 на второй или третьей выборке из восьми задач."""

import argparse
import ast
from hashlib import sha1, sha256
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from urllib.request import build_opener, HTTPRedirectHandler


_ROOT = Path(__file__).resolve().parents[1]
_DATA = _ROOT / 'bench/data/arc_holdout'
_MANIFEST = '4a59fe491e4dd9ebc0c4fd41af81153d32a840a56d7091f10dfc8c497176d494'
_CONFIRM_DATA = _ROOT / 'bench/data/arc_confirmation'
_CONFIRM_MANIFEST = 'ef9c70a0ae83b0942a49fd305fb51a839776cba0e406896a004cb14a693cf23c'
_API = 'https://api.github.com/repos/arcprize/ARC-AGI-2/git/'
_RAW = 'https://raw.githubusercontent.com/arcprize/ARC-AGI-2/'


def _sha(data):
    return sha256(data).hexdigest()


def _lines(rows):
    return _sha(''.join(row + chr(10) for row in rows).encode('ascii'))


def _read(path):
    if not path.is_file() or path.resolve(strict=True) != path:
        raise ValueError(f'Ожидался локальный файл — {path}')
    return path.read_bytes()


def _selection(manifest, original, second=None):
    if _sha(original) != manifest['excluded_manifest_sha256']:
        raise ValueError('Изменился манифест первой выборки')
    first = json.loads(original)
    for key in ('repository', 'commit', 'directory', 'population', 'sorted_paths_sha256', 'license', 'license_sha256'):
        if first[key] != manifest[key]:
            raise ValueError(f'Расхождение метаданных ARC — {key}')
    ids = manifest['population_ids']
    excluded = [x['id'] for x in first['puzzles']]
    if (len(ids) != manifest['population'] or ids != sorted(set(ids))
            or not all(re.fullmatch('[0-9a-f]{8}', k) for k in ids)
            or _lines(manifest['directory'] + '/' + k + '.json' for k in ids) != manifest['sorted_paths_sha256']
            or excluded != ids[:8]):
        raise ValueError('Изменился состав публичного набора или список исключений')
    if second is not None:
        if _sha(second) != _MANIFEST or manifest.get('second_manifest_sha256') != _MANIFEST:
            raise ValueError('Изменился манифест второй выборки')
        excluded = sorted(excluded + _selection(json.loads(second),original))
    if excluded != manifest['excluded']:
        raise ValueError('Не совпадает список исключённых задач ARC')
    ranked = sorted(set(ids) - set(excluded), key=lambda k: (_sha(k.encode('ascii')), k))
    if _lines(ranked) != manifest['ranked_ids_sha256'] or ranked[:8] != [x['id'] for x in manifest['puzzles']]:
        raise ValueError('Не совпадает порядок отбора по SHA-256')
    return ranked[:8]


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError('Перенаправление GitHub не разрешено')


def _download(url):
    with build_opener(_NoRedirect).open(url, timeout=30) as response:
        return response.read()


def _upstream(manifest):
    commit, tree = manifest['commit'], manifest['tree']
    revision = json.loads(_download(_API + 'commits/' + commit))
    if revision['sha'] != commit or revision['tree']['sha'] != tree:
        raise ValueError('Не совпадает коммит или корневое дерево ARC-AGI-2')
    data = json.loads(_download(_API + 'trees/' + tree + '?recursive=1'))
    if data['sha'] != tree or data['truncated'] is not False:
        raise ValueError('Дерево GitHub не совпадает или усечено')
    entries = {x['path']: x for x in data['tree']}
    paths = sorted(p for p in entries if re.fullmatch('data/evaluation/[^/]+[.]json', p) and entries[p]['type'] == 'blob')
    if len(entries) != len(data['tree']) or _lines(paths) != manifest['sorted_paths_sha256']:
        raise ValueError('Изменился список файлов GitHub')
    return entries


def _blob(raw, entry, path):
    header = b'blob ' + str(len(raw)).encode('ascii') + bytes(1)
    if (len(raw) != entry['size'] or sha1(header + raw).hexdigest() != entry['git_blob']
            or _sha(raw) != entry['sha256']):
        raise ValueError(f'Не совпадают размер, Git blob или SHA-256 — {path}')


def _records(manifest, upstream, data=None):
    data = _DATA if data is None else data
    entries = _upstream(manifest) if upstream else None
    files = {'LICENSE': dict(manifest['license_file'], sha256=manifest['license_sha256'])}
    files.update({'evaluation/' + p['id'] + '.json': p for p in manifest['puzzles']})
    for name, record in files.items():
        path = name if name == 'LICENSE' else 'data/' + name
        if entries is None:
            raw = _read(data / name)
        else:
            item = entries[path]
            if item['type'] != 'blob' or item['sha'] != record['git_blob'] or item['size'] != record['size']:
                raise ValueError(f'Изменился объект GitHub — {path}')
            raw = _download(_RAW + manifest['commit'] + '/' + path)
        _blob(raw, record, path)
        yield name, raw


def _paths(source, module, field):
    # Read the selected checkout's inventory without importing its clients or reading user settings.
    nodes = ast.parse(_read(source / module)).body
    values = [ast.literal_eval(n.value) for n in nodes if isinstance(n, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id == field for t in n.targets)]
    if len(values) != 1 or not isinstance(values[0], (tuple, list)):
        raise ValueError(f'Неизвестный перечень файлов — {module} {field}')
    for name in values[0]:
        if name.endswith('.py'):
            if not re.fullmatch(r'(rivet|bench|tools)/([A-Za-z0-9_]+/)*[A-Za-z0-9_]+[.]py', name):
                raise ValueError(f'Недопустимый путь в перечне исходников — {name}')
            yield name


def _replace(raw, old, new):
    needle = old.encode('utf-8')
    if raw.count(needle) != 1:
        raise ValueError(f'Несовместимый протокол ARC — {old}')
    return raw.replace(needle, new.encode('utf-8'))


def _source_inventory(source):
    names = [*_paths(source, 'bench/study.py', '_SOURCES'), *_paths(source, 'tools/holdout.py', '_TOOLS'),
             'tools/arc_compare.py', 'bench/arc.py']
    if len(names) != len(set(names)) or not {'rivet/__init__.py', 'rivet/agent.py', 'bench/study.py',
                                          'tools/holdout.py'}.issubset(names):
        raise ValueError('Неполный или повторяющийся перечень исходников')
    return names


def _sources(source, manifest, *, confirmation=False):
    for name in _source_inventory(source):
        raw = _read(source / name)
        if name == 'bench/arc.py':
            raw = _replace(raw, manifest['excluded_manifest_sha256'], _CONFIRM_MANIFEST if confirmation else _MANIFEST)
            raw = _replace(raw, 'Load the pinned prefix.',
                           'Load the pinned third sample.' if confirmation else 'Load the pinned second sample.')
        if name == 'tools/arc_compare.py':
            raw = _replace(raw, 'sum(map(len, targets.values())) != 11', 'not all(targets.values())')
            raw = _replace(raw, 'с одиннадцатью входами', 'с тестовыми входами')
            raw = _replace(raw, 'arc-agi-2-public-8', 'arc-agi-2-public-confirmation-8' if confirmation
                           else 'arc-agi-2-public-holdout-8')
            note = ('Выбраны восемь задач по SHA-256 идентификатора с исключением двух прежних выборок.'
                    if confirmation else 'Выбраны восемь задач по SHA-256 идентификатора с исключением первой выборки.')
            raw = _replace(raw, 'Это первые восемь публичных задач по идентификатору.', note)
        compile(raw, name, 'exec')
        yield name, raw


def build(source, out, *, upstream=False, confirmation=False):
    source = Path(source).resolve(strict=True)
    out = Path(out).absolute()
    if os.path.lexists(out):
        raise FileExistsError(out)
    cache = _CONFIRM_DATA if confirmation else _DATA
    raw = _read(cache / 'manifest.json')
    if _sha(raw) != (_CONFIRM_MANIFEST if confirmation else _MANIFEST):
        raise ValueError('Не совпадает SHA-256 манифеста ARC')
    manifest = json.loads(raw)
    second = _read(_DATA / 'manifest.json') if confirmation else None
    ids = _selection(manifest, _read(source / 'bench/data/arc/manifest.json'), second)
    files = dict(_sources(source, manifest, confirmation=confirmation))
    data = {'manifest.json': raw, 'PROVENANCE.txt': _read(cache / 'PROVENANCE.txt')}
    data.update(_records(manifest, upstream,cache))
    files.update({'bench/data/arc/' + k: v for k, v in data.items()})
    _publish_source(out, files)
    return ids


def _publish_source(out, files):
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix='.arc-build-') as tmp:
        root = Path(tmp) / 'source'
        for name, payload in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
        if os.path.lexists(out):
            raise FileExistsError(out)
        root.rename(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=_ROOT, help='исходники Rivet с исходным протоколом ARC')
    parser.add_argument('--out', type=Path, required=True, help='новый каталог исходников сравнения')
    parser.add_argument('--upstream', action='store_true', help='заново проверить GitHub и загрузить девять файлов')
    parser.add_argument('--confirmation', action='store_true', help='третья выборка, не пересекается с первыми двумя')
    args = parser.parse_args(argv)
    try:
        ids = build(args.source, args.out, upstream=args.upstream, confirmation=args.confirmation)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, SyntaxError, RuntimeError) as exc:
        print(f'Ошибка подготовки ARC — {exc}', file=sys.stderr)
        return 1
    print(f'Выбраны {len(ids)} задач · {", ".join(ids)}')
    print(f'Манифест {_CONFIRM_MANIFEST if args.confirmation else _MANIFEST} · {args.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
