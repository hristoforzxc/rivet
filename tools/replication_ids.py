"""Сверить независимую выборку по списку идентификаторов и именам файлов попыток."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from tools import holdout


def attempted(root, plans):
    ids = set()
    for plan in plans:
        for path in (root / plan / 'attempts').iterdir():
            if not path.name.startswith(('humaneval-', 'mbpp-')):
                continue
            match = re.fullmatch(r'((?:humaneval|mbpp)-[0-9]+)-[0-9]+-(?:baseline|rivet|freehand|opencode)'
                                 r'\.[0-9]+\.(?:json|pending)', path.name)
            if not match or not path.is_file() or path.is_symlink():
                raise ValueError(f'Неизвестная запись в {plan}/attempts')
            ids.add(match[1])
    return ids


def _digest(ids):
    return sha256('\n'.join(ids).encode('utf-8')).hexdigest()


def verify(root, *, confirmation=False):
    root = Path(root)
    # This plan contains only IDs and checksums in the tasks mapping. Attempt
    # directories supply the exclusion set. Do not open submissions or scores.
    ids = {k for k in json.loads((root / 'full-04/plan.json').read_bytes())['tasks']
           if re.fullmatch(r'(?:humaneval|mbpp)-[0-9]+', k)}
    spec = holdout._selection(True)
    plans = (f'{name}-{i:02d}' for name, (lo, hi) in spec['exclude_any_attempt'].items()
             if name != 'holdout' for i in range(lo, hi + 1))
    previous = attempted(root, plans)
    if len(previous) != 242 or _digest(sorted(previous)) != spec['previous_excluded_ids_sha256']:
        raise ValueError('Изменились исключения первых 20 планов')
    extra = attempted(root, ['holdout-01'])
    excluded = previous | extra
    if (extra != set(holdout._TASKS) or len(excluded) != 248 or not excluded <= ids
            or _digest(sorted(excluded)) != spec['excluded_ids_sha256']):
        raise ValueError('Не совпадает список из 248 исключённых задач')
    pool = ids - excluded
    if _digest(sorted(pool)) != spec['remaining_ids_sha256']:
        raise ValueError('Изменился состав доступных задач')
    if confirmation:
        # Exclude even the unfinished slots in the first 16-task plan. Their
        # results are irrelevant, so no scores or submissions are read here.
        first = verify(root)
        spec = holdout._selection(False, confirmation=True)
        if (first['selected'] != tuple(spec['exclude_planned'])
                or _digest(sorted(excluded)) != spec['previous_excluded_ids_sha256']):
            raise ValueError('Не совпадают исходные 16 задач')
        previous = excluded
        excluded = previous | set(first['selected'])
        pool = ids - excluded
        if (len(excluded) != 264 or _digest(sorted(excluded)) != spec['excluded_ids_sha256']
                or _digest(sorted(pool)) != spec['remaining_ids_sha256']):
            raise ValueError('Не совпадает список из 264 исключённых задач')
    groups = []
    for suite in ('humaneval', 'mbpp'):
        names = (k for k in pool if k.startswith(suite + '-'))
        groups.append(sorted(names, key=lambda k: sha256((spec['prefix'] + k).encode('utf-8')).digest())
                      [:spec['per_suite']])
    selected = tuple(k for pair in zip(*groups, strict=True) for k in pair)
    expected = holdout._CONFIRMATION if confirmation else holdout._REPLICATION
    if selected != expected or _digest(selected) != spec['selected_ids_sha256']:
        raise ValueError('Не совпадает порядок 16 выбранных задач')
    return dict(previous=len(previous), excluded=len(excluded), available=len(pool), selected=selected,
                checksums={k: v for k, v in spec.items() if k.endswith('_sha256')})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=Path('runs'), help='каталог исходных планов')
    parser.add_argument('--confirmation', action='store_true', help='следующие 16 задач для версии 0.12.0')
    args = parser.parse_args(argv)
    try:
        print(json.dumps(verify(args.runs, confirmation=args.confirmation), ensure_ascii=False, indent=2))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f'Ошибка сверки — {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
