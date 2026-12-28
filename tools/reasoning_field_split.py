"""Predeclare a five-client test of end-to-end answers, disjoint from every earlier split."""

from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from bench import questions, study
from . import reasoning_eval as evaluation, reasoning_split as split
from .scorecard import require


PATH = evaluation.STUDY / 'routing-split.json'
SEED = 'rivet-local-routing-015-1'
PER_STRATUM = 2


def select(data):
    original = evaluation.STUDY / 'reasoning-split.json'
    require(evaluation._sha(original) == evaluation.LOCKED_SPLIT, 'Unexpected reasoning split')
    declared = json.loads(original.read_bytes())
    require(split.protocol(data) == declared, 'Different source corpus')
    groups, entries = split.select(data)
    seen = {entry['input'].strip() for entry in entries if entry['mini']}
    seen.update(entries[i]['input'].strip() for group in groups.values() for i in group)
    selected = defaultdict(list)
    for i in sorted(range(len(entries)), key=lambda x: sha256(f'{SEED}/{x}'.encode()).digest()):
        item = entries[i]
        text = item['input'].strip()
        category = item['task']
        if text in seen or len(selected[category]) >= PER_STRATUM:
            continue
        seen.add(text)
        selected[category].append(questions.Question('bbeh', f'bbeh-{i}', category, text + split.SUFFIX, item['target']))
    require(set(selected) == set(declared['strata']) and all(len(x) == PER_STRATUM for x in selected.values()),
            'Not enough unused tasks')
    return [selected[name][i] for i in range(PER_STRATUM) for name in declared['strata']]


def protocol(rows):
    return study._seal(dict(schema=1, kind='rivet-routing-sample', seed=SEED,
                            exclude=evaluation.LOCKED_SPLIT, exclude_mini=True, per_stratum=PER_STRATUM,
                            suffix=split.SUFFIX, questions=[q.fingerprint() for q in rows],
                            primary='first non-infrastructure pass fraction on common tasks',
                            inference='two-sided exact McNemar vs each peer with Holm correction over four peers',
                            efficiency='median client time, total model calls, estimated cost per success',
                            policy='Every client may submit without model calls. Rivet uses --local-first --check.'))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data', type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--out', type=Path)
    group.add_argument('--check', type=Path)
    args = p.parse_args(argv)
    item = protocol(select(args.data))
    if args.out:
        require(not args.out.exists(), 'Choose a new sampling file')
        study._write(args.out, item)
    else:
        require(args.check.read_bytes() == study._bytes(item) + b'\n', 'Sampling changed')
    print(json.dumps(dict(id=item['id'], count=len(item['questions']), per_stratum=PER_STRATUM)))


if __name__ == '__main__':
    main()
