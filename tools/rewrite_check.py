"""Reproduce a development check on one public, agent-visible table. Uses no API."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import ModuleType

from rivet import rewrites


_TABLE = '261f825d9bb42c202840dcf7256998f2103ba4511bbbb6a6dca3af99af057b3d'
_ENGINE = 'edde5b508f9a631885ed84b9de5738ba55be8ca4311586cef62a2e51d1911465'
_SEED = 'cascade-study-1'


def _read(path, expected):
    raw = path.read_bytes().replace(b'\r\n', b'\n')
    if sha256(raw).hexdigest() != expected:
        raise ValueError('Changed public input ' + path.name)
    return raw.decode('utf-8')


def evaluate(source):
    table = _read(source / 'data/train.tsv', _TABLE)
    engine = _read(source / 'engine/apply.py', _ENGINE)
    module = ModuleType('public_string_engine')
    exec(compile(engine, 'apply.py', 'exec', dont_inherit=True), module.__dict__)
    rows = [tuple(row.split('\t')) for row in table.splitlines() if row]
    if len(rows) != 780 or len(dict(rows)) != len(rows):
        raise ValueError('Expected distinct labelled inputs')
    rows.sort(key=lambda p: sha256((_SEED + '/' + p[0]).encode()).digest())
    train, check = rows[:624], rows[624:]
    alphabet = set(''.join(a+b for a, b in train))
    groups = {'V': ''.join(sorted(module.VOWELS)), 'C': ''.join(sorted(alphabet - module.VOWELS))}
    fitted = rewrites.learn(train, groups, seconds=60)
    if fitted.limited:
        raise TimeoutError('Local search did not finish')
    rules = [dict(name=str(i), src=x, tgt=t, left=l, right=r)
             for i, (x, t, l, r) in enumerate(fitted.rules, 1)]

    def score(part):
        predictions = [module.apply_cascade(a, rules) for a, _ in part]
        if predictions != [rewrites.apply(a, fitted.rules, groups) for a, _ in part]:
            raise ValueError('Rule interpreters disagree')
        return dict(pairs=len(part), exact=sum(b == p for (_, b), p in zip(part, predictions, strict=True)),
                    predictions_sha256=sha256(json.dumps(predictions).encode()).hexdigest())

    result = dict(kind='development split within one published training table', seed=_SEED,
                  data_sha256=_TABLE, interpreter_sha256=_ENGINE, rules=len(rules),
                  program_sha256=sha256(json.dumps(rules, sort_keys=True).encode()).hexdigest(),
                  fit=score(train), held_out=score(check))
    if result['fit']['exact'] != fitted.exact:
        raise ValueError('Reported fit does not match public interpreter')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('environment', type=Path, help='sound-change-cascade/environment')
    parser.add_argument('--check', type=Path, help='Compare with saved development result')
    args = parser.parse_args()
    result = evaluate(args.environment)
    print(json.dumps(result, indent=2))
    if args.check and result != json.loads(args.check.read_bytes()):
        raise SystemExit('Output differs from the saved run')


if __name__ == '__main__':
    main()
