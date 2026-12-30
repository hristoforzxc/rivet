"""Declare the two entire Python output-prediction sets, including any duplicate prompts."""

from __future__ import annotations

import argparse
import ast
from hashlib import sha256
import json
import math
from pathlib import Path
from urllib.request import urlopen
import warnings

from bench import questions, study
from .scorecard import require


PATH = Path(__file__).resolve().parents[1] / 'benchmarks/016/trace-plan.json'
SOURCES = {
    'crux': dict(dataset='cruxeval-org/cruxeval', revision='b96af0450242eb4da433032b90998f25588a5d0f',
                 name='crux.jsonl', remote='test.jsonl', rows=800, distinct=800, size=186873,
                 sha256='8368b81047dc5014e4caf5a2f97604eff7644e0ecd7415e3ceeb184bbc2e0c96'),
    'execution': dict(dataset='livecodebench/execution-v2', revision='ff6ea0e2a638001006ddcc41259eff23a4283fb2',
                      name='execution.parquet', remote='data/test-00000-of-00001.parquet', rows=479, distinct=478,
                      size=71483, sha256='c54e4377642f689758c2ee8664457af1b95ba95813a18208003c7a5a1efa410f'),
}
TEMPLATE = ('What value does this Python function call return?\n~~~python\n{source}\n\n{call}\n~~~\n'
            'Return only the answer as a Python literal.')


def _checked(blob, spec):
    require(len(blob) == spec['size'] and sha256(blob).hexdigest() == spec['sha256'], 'Source checksum mismatch')
    return blob


def fetch(folder):
    folder.mkdir(exist_ok=True, parents=True)
    for spec in SOURCES.values():
        path = folder / spec['name']
        if not path.exists():
            url = f"https://huggingface.co/datasets/{spec['dataset']}/resolve/{spec['revision']}/{spec['remote']}"
            with urlopen(url, timeout=90) as response:
                blob = _checked(response.read(spec['size'] + 1), spec)
            with path.open('xb') as handle:
                handle.write(blob)
        _checked(path.read_bytes(), spec)


def _rows(folder, key, *, labels=False):
    """Read pinned data, discarding references when generating or checking the plan."""
    spec = SOURCES[key]
    path = folder / spec['name']
    raw = _checked(path.read_bytes(), spec)
    if key == 'crux':
        for line in raw.splitlines():
            record = json.loads(line)
            yield record['id'], record['code'], 'f(' + record['input'] + ')', record['output'] if labels else None
    else:
        import duckdb

        with duckdb.connect() as db:
            columns = 'id, code, input, ' + ('output' if labels else 'NULL')
            yield from db.execute('SELECT ' + columns + ' FROM read_parquet(?, file_row_number = true) ORDER BY file_row_number',
                                  [str(path)]).fetchall()


def inventory(folder, *, labels=False):
    for key, spec in SOURCES.items():
        found = set()
        rows = list(_rows(folder, key, labels=labels))
        require(len(rows) == spec['rows'], 'Unexpected source length')
        for i, (sample, source, call, reference) in enumerate(rows):
            require(sample == f'sample_{i}' and source.strip() and call.strip() and '~~~' not in source + call,
                    'Unexpected task order or delimiter')
            prompt = TEMPLATE.format(source=source.rstrip(), call=call.strip())
            found.add(prompt)
            yield questions.Question(key, f'{key}-{i}', key, prompt, reference)
        require(len(found) == spec['distinct'], 'Unexpected number of distinct prompts')


def _typed(x):
    # Python normally treats True, 1 and 1.0 as equal, even inside a nested container.
    kind = type(x)
    if kind in (list, tuple):
        value = tuple(map(_typed, x))
    elif kind == dict:
        value = frozenset((_typed(k), _typed(v)) for k, v in x.items())
    elif kind == set:
        value = frozenset(map(_typed, x))
    elif x is None or kind in (bool, int, str, bytes) or kind == float and math.isfinite(x):
        value = x
    else:
        raise ValueError('Expected a finite Python literal')
    return kind, value


def literal(source):
    require(isinstance(source, str) and 0 < len(source) <= 16384, 'Bad literal length')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', SyntaxWarning)
        tree = ast.parse(source.strip(), mode='eval')
    require(sum(1 for _ in ast.walk(tree)) <= 4096, 'Literal too large')
    return _typed(ast.literal_eval(tree))


def grade(reply, reference):
    """A single typed Python literal, with no tolerant matching or code evaluation."""
    try:
        return literal(reply) == literal(reference)
    except (ValueError, SyntaxError, TypeError, ArithmeticError, RecursionError):
        return False


def protocol(rows):
    return study._seal(dict(
        schema=1, kind='local-python-output', sources=SOURCES, template=TEMPLATE,
        program=sha256(Path(__file__).read_bytes()).hexdigest(),
        questions=[dict(id=q.id, suite=q.suite, sha256=sha256(q.prompt.encode()).hexdigest()) for q in rows],
        selection='All rows of both frozen releases in source order. No exclusions, retries or development sample.',
        primary='Fraction of all rows with a correct typed result per source using local-first without a provider.',
        secondary='The same fraction retaining only the first occurrence of each exact prompt in each source.',
        grading='Python literal equality with recursive type checks, unordered dictionaries and sets, finite numbers.',
        failures='Malformed replies, invalid references, model fallback and errors earn zero. No execution of snippets.',
        replay='Repeat with a different Python hash seed. Compare each outcome. Report differences, do not select a run.'))


def check(folder, path=PATH):
    plan = protocol(inventory(folder))
    require(path.read_bytes() == study._bytes(plan) + b'\n', 'Different output prediction protocol')
    return plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('fetch', 'sample', 'check'))
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--plan', type=Path, default=PATH)
    args = parser.parse_args(argv)
    if args.action == 'fetch':
        fetch(args.data)
        return
    if args.action == 'sample':
        args.plan.parent.mkdir(exist_ok=True, parents=True)
        study._write(args.plan, protocol(inventory(args.data)))
    plan = check(args.data, args.plan)
    print(plan['id'], len(plan['questions']))


if __name__ == '__main__':
    main()
