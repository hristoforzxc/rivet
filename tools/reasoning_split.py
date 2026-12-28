"""Reconstruct disjoint development, offline and paired samples without exposing answers."""

from collections import defaultdict
from hashlib import sha256
import argparse
import json
from pathlib import Path

from bench import questions


DEV = 'development-example-15'
SEED = 'rivet-reasoning-transfer-1'
SUFFIX = '\n\nGive only the final answer in the requested format.'
GROUPS = {'development': 24, 'paired': 2, 'offline': 20, 'replication': 20}


def select(root):
    raw = questions._check('bbeh.json', (root / 'bbeh.json').read_bytes())
    entries = json.loads(raw)
    strata = defaultdict(list)
    for i, entry in enumerate(entries):
        if not entry['mini']:
            strata[entry['task']].append(i)
    if len(strata) != 23:
        raise ValueError('Wrong category count')
    groups = {key: [] for key in GROUPS}
    excluded = {entry['input'].strip() for entry in entries if entry['mini']}
    for name in sorted(strata):
        indices = sorted(strata[name], key=lambda i: sha256(f'{DEV}:{i}'.encode()).digest())
        dev = indices[:GROUPS['development']]
        groups['development'].append(dev)
        excluded.update(entries[i]['input'].strip() for i in dev)
    for name in sorted(strata):
        order = sorted(strata[name], key=lambda i: sha256(f'{SEED}/{i}'.encode()).digest())
        available = []
        for i in order:
            text = entries[i]['input'].strip()
            if text not in excluded:
                available.append(i)
                excluded.add(text)
        for key, size in GROUPS.items():
            if key == 'development':
                continue
            if len(available) < size:
                raise ValueError('Insufficient distinct questions')
            groups[key].append(available[:size])
            del available[:size]
    return {key: [i for row in zip(*by_group, strict=True) for i in row]
            for key, by_group in groups.items()}, entries


def protocol(root):
    groups, entries = select(root)
    return dict(schema=1, seed=SEED, development_seed=DEV, per_stratum=GROUPS,
                exclude_mini=True, order='round then category', groups=groups,
                sources={s: questions.SOURCES[s]['sha256'] for s in ('bbeh.json', 'bbeh-evaluate.py.txt')},
                suffix=SUFFIX, strata=sorted({r['task'] for r in entries}),
                paired=dict(products=['rivet', 'freehand'], calls=5, seconds=180, mode='compute',
                            model='gpt-6.2-sol', metric='first non-infrastructure pass fraction',
                            inference='paired two-sided exact McNemar test, all categories'),
                offline='diagnostic calculations only, include abstentions and errors',
                replication='sealed second offline diagnostic, disjoint from all other groups')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--check', type=Path)
    args = p.parse_args()
    plan = protocol(args.root)
    if args.check and json.loads(args.check.read_bytes()) != plan:
        raise SystemExit('Sampling plan changed')
    print(json.dumps(plan, ensure_ascii=False, sort_keys=True, separators=(',', ':')))


if __name__ == '__main__':
    main()
