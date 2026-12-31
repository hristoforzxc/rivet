"""Pin the Python debugging inputs without projecting a solution or a hidden test."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

from bench import study
from .scorecard import require

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'benchmarks/019'
PLAN = DATA / 'plan.json'
SOURCES = {
    'pack': dict(dataset='bigcode/humanevalpack', revision='9a41762f73a8cb23bb5811b73d5aab164efcf378',
                 path='python/test-00000-of-00001.parquet', file='test-00000-of-00001.parquet', size=191279,
                 sha256='ed5f15d789156e21222bfcd556c425a39042355c84ae1e8b058abd6a3d7f8075'),
    'plus': dict(dataset='evalplus/humanevalplus', revision='d32357cf319e50e9c8d8dab5ea876c72b0fd321b',
                 path='data/test-00000-of-00001-5973903632b82d40.parquet', file='plus.parquet', size=2902210,
                 sha256='4436f5c03d77c17e0cbc57543b90665b5c1266f55a43992a5ed7922cd34a7558'),
}
SEED = 'rivet-repair-python-v1'
TOTAL = 164
DEV = 40
SEARCH = dict(candidate_limit=512, time_limit_seconds=8, suggestions=1, model_calls=0)


def digest(text):
    return sha256(text.encode('utf-8')).hexdigest()


@dataclass(frozen=True)
class Input:
    key: str
    source: str
    examples: str

    def manifest(self):
        return dict(key=self.key, source=digest(self.source), examples=digest(self.examples))


def checked(body, spec):
    require(len(body) == spec['size'] and sha256(body).hexdigest() == spec['sha256'], 'Source checksum mismatch')
    return body


def source(folder, name, *, download=False):
    spec = SOURCES[name]
    path = Path(folder) / spec['file']
    if download and not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        url = f"https://huggingface.co/datasets/{spec['dataset']}/resolve/{spec['revision']}/{spec['path']}"
        with urlopen(url, timeout=90) as response:
            data = checked(response.read(spec['size'] + 1), spec)
        with path.open('xb') as f:
            f.write(data)
    with path.open('rb') as f:
        checked(f.read(spec['size'] + 1), spec)
    return path


def inputs(folder):
    import duckdb

    path = source(folder, 'pack')
    with duckdb.connect(config={'threads': 1, 'memory_limit': '256MB'}) as db:
        rows = db.execute('SELECT task_id, declaration, buggy_solution, example_test FROM read_parquet(?)',
                          [str(path)]).fetchall()
    items = {key: Input(key, declaration + body, examples) for key, declaration, body, examples in rows}
    require(len(rows) == len(items) == TOTAL and set(items) == {f'Python/{i}' for i in range(TOTAL)},
            'Unexpected problem inventory')
    require(len({i.source for i in items.values()}) == TOTAL, 'Repeated source')
    return items


def groups():
    # The first public example appears in the upstream documentation. Keep it in development.
    rest = sorted((f'Python/{i}' for i in range(1, TOTAL)), key=lambda k: digest(SEED + '\0' + k))
    return {'development': ['Python/0', *rest[:DEV-1]], 'holdout': rest[DEV-1:]}


def specification(items):
    split = groups()
    order = split['development'] + split['holdout']
    require(len(order) == len(set(order)) == len(items) == TOTAL and set(order) == set(items), 'Invalid split')
    rows = [items[k].manifest() for k in order]
    require(all(row['key'] == k for k, row in zip(order, rows)) and len({r['source'] for r in rows}) == TOTAL,
            'Misidentified or duplicate program')
    return study._seal(dict(schema=1, kind='rivet-single-edit-debugging', seed=SEED, sources=SOURCES,
                            planner=sha256(Path(__file__).read_bytes()).hexdigest(), search=SEARCH,
                            groups=split, inputs=rows, methods=['simple', 'guided'],
                            primary='both_suites_pass_after_change', denominator='all_holdout_inputs',
                            comparison='two_sided_exact_mcnemar', disagreement_alpha=0.05))


def load(folder):
    items = inputs(folder)
    record = specification(items)
    require(study._read(PLAN) == record and PLAN.read_bytes() == study._bytes(record) + b'\n',
            'Different plan, split or input data')
    return record, items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('fetch', 'create', 'check'))
    parser.add_argument('--data', type=Path, required=True)
    args = parser.parse_args()
    for key in SOURCES:
        source(args.data, key, download=args.operation == 'fetch')
    if args.operation == 'create':
        DATA.mkdir(parents=True, exist_ok=True)
        study._write(PLAN, specification(inputs(args.data)))
    plan, _ = load(args.data)
    print(plan['id'], {k: len(v) for k, v in plan['groups'].items()})


if __name__ == '__main__':
    main()
