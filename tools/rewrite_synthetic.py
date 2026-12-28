"""Generate held-out strings for unknown ordered substitutions. CPU only, no dataset."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from rivet import rewrites


_FAMILIES = ('class', 'literal', 'mixed', 'deletion')
_ALPHABETS = ('abcdefghijklm', 'αβγδεζηθικλμν', 'абвгдежзиклмн')
_TRAIN, _SHORT, _LONG = 256, 64, 64


def reference(word, program, classes):
    """Match on padded triples and replace simultaneously, independently of Rivet."""
    for source, target, left, right in program:
        result = []
        for a, b, c in zip('\0'+word, word, word[1:]+'\0'):
            match = b == source
            if left:
                match &= a in classes.get(left, left)
            if right:
                match &= c in classes.get(right, right)
            result.append(target if match else b)
        word = ''.join(result)
    return word


def generate(seed, family, index):
    """Labels are computed after the split. No rule uses an index or an entire word."""
    if family not in _FAMILIES:
        raise ValueError('Unknown family')
    rng = Random(f'{seed}/{family}/{index}')
    symbols = rng.sample(_ALPHABETS[index % len(_ALPHABETS)], 9)
    classes = {} if family == 'literal' else {'X': ''.join(symbols[:4]), 'Y': ''.join(symbols[4:])}
    conditions = list(classes) if family == 'class' else list(symbols)
    if family in ('mixed', 'deletion'):
        conditions += list(classes) * 5
    program = []
    for i in range(7):
        source = symbols[i] if i < 5 else rng.choice(symbols[:5])
        target = rng.choice([c for c in symbols if c != source])
        if family == 'deletion' and i in (1, 4):
            target = ''
        left, right = rng.choices(conditions, k=2)
        if i % 3 == 0:
            left = ''
        if i % 3 == 1:
            right = ''
        program.append((source, target, left, right))
    words = {}
    while len(words) < _TRAIN + _SHORT + _LONG:
        bounds = (4, 9) if len(words) < _TRAIN + _SHORT else (12, 18)
        words[''.join(rng.choices(symbols, k=rng.randint(*bounds)))] = None
    rows = [(w, reference(w, program, classes)) for w in words]
    return classes, program, rows[:_TRAIN], rows[_TRAIN:]


def run_case(seed, family, index, *, seconds=20):
    classes, program, training, unseen = generate(seed, family, index)
    fit = rewrites.learn(training, classes, seconds=seconds)
    if fit.limited:
        raise TimeoutError(f'Incomplete search for {family}/{index}')
    if fit.exact != sum(reference(w, fit.rules, classes) == t for w, t in training):
        raise ValueError('Training count differs from independent evaluation')
    predicted = [reference(w, fit.rules, classes) for w, _ in unseen]
    if predicted != [rewrites.apply(w, fit.rules, classes) for w, _ in unseen]:
        raise ValueError('Disagreement on held-out strings')
    exact = [p == target for p, (_, target) in zip(predicted, unseen, strict=True)]
    changes = [word != target for word, target in unseen]
    digest = sha256(json.dumps([program, training, unseen, fit.rules, predicted]).encode()).hexdigest()
    return dict(family=family, index=index, rules=len(fit.rules), fit=fit.exact,
                short=sum(exact[:_SHORT]), long=sum(exact[_SHORT:]), changed=sum(changes),
                exact_changed=sum(a and b for a, b in zip(exact, changes)), sha256=digest)


def evaluate(seed, count):
    cases = [run_case(seed, family, i) for i in range(count) for family in _FAMILIES]
    return dict(kind='synthetic string transformations', seed=seed, per_family=count,
                train=_TRAIN, short=_SHORT, long=_LONG, cases=cases,
                exact=sum(c['short'] + c['long'] for c in cases), total=len(cases) * (_SHORT + _LONG),
                changed=sum(c['changed'] for c in cases),
                exact_changed=sum(c['exact_changed'] for c in cases))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', default='transfer-1')
    parser.add_argument('--count', type=int, default=6, choices=range(1, 25))
    parser.add_argument('--check', type=Path)
    args = parser.parse_args()
    result = evaluate(args.seed, args.count)
    print(json.dumps(result, indent=2))
    if args.check and result != json.loads(args.check.read_bytes()):
        raise SystemExit('Output differs from the saved run')


if __name__ == '__main__':
    main()
