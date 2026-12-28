"""Draw six new paired samples, excluding the entire original five-client panel."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from bench import coding_eval, questions, study
from .scorecard import require


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'benchmarks/013/plan.json'
ORIGINAL = '61718db496b82d7bbdbb1c218840a16d54ea3b8b5e14f2c950701e31883fd446'
PATH = ROOT / 'benchmarks/015/transfer-split.json'
SEED = 'rivet-transfer-015-1'
# Preserve the original question strata. Coding gets two tasks per platform and difficulty.
PER_STRATUM = {'lcb': 2, 'mmlu': 1, 'aime': 2, 'ifeval': 18, 'charxiv': 2, 'aa': 2}
COUNTS = {'lcb': 12, **{key: questions.COUNTS[key] for key in PER_STRATUM if key != 'lcb'}}


def sample(suite, rows, excluded, per_stratum):
    """Rank by seed and public ID only. Duplicates include repeated prompts and figure bytes."""
    ids = {q['id'].casefold() for q in excluded}
    texts = {q['text_sha256'] for q in excluded}
    images = {q['image_sha256'] for q in excluded} - {None}
    strata = defaultdict(list)
    seen = set()
    for q in rows:
        require(q.suite == suite and q.id.casefold() not in seen, 'Duplicate ID or unexpected suite')
        seen.add(q.id.casefold())
        strata[q.stratum].append(q)
    require(bool(strata) and per_stratum > 0, 'Empty transfer stratum')
    chosen = {}
    for label, group in sorted(strata.items()):
        hits = []
        for q in sorted(group, key=lambda x: sha256((SEED + '/' + x.id).encode()).digest()):
            fingerprint = q.fingerprint()
            text, image = fingerprint['text_sha256'], fingerprint['image_sha256']
            if q.id.casefold() in ids or text in texts or image in images:
                continue
            ids.add(q.id.casefold())
            texts.add(text)
            if image:
                images.add(image)
            hits.append(q)
            if len(hits) == per_stratum:
                break
        require(len(hits) == per_stratum, 'Insufficient disjoint tasks in ' + suite)
        chosen[label] = hits
    return [group[i] for i in range(per_stratum) for group in chosen.values()]


def draw(data):
    old = study._read(BASE)
    require(old['id'] == ORIGINAL, 'Original panel changed')
    previous = list(old['questions'])
    corpus = questions.Questions(data / 'public-sources')
    path = data / 'coding-source/test6.jsonl'
    entries = coding_eval._entries(path)

    def coding():
        for e in entries.values():
            yield questions.Question('lcb', e.id, '/'.join(e.group), e.prompt, None)

    sources = {'lcb': coding, 'mmlu': corpus._mmlu, 'aime': corpus._aime, 'ifeval': corpus._instructions,
               'charxiv': corpus._charxiv, 'aa': corpus._aa}
    groups = {}
    for name, size in PER_STRATUM.items():
        selected = sample(name, sources[name](), previous, size)
        require(len(selected) == COUNTS[name], 'Unexpected transfer sample size')
        groups[name] = selected
        previous.extend(item.fingerprint() for item in selected)
    metadata = [coding_eval.audit_entry(path, entries[q.id]) for q in groups['lcb']]
    return corpus, groups, metadata


def protocol(groups, metadata):
    rows = [q.fingerprint() for name in PER_STRATUM for q in groups[name]]
    require(Counter(q['suite'] for q in rows) == COUNTS, 'Incomplete six-suite sample')
    return study._seal(dict(schema=1, kind='rivet-six-suite-transfer-sampling', seed=SEED,
                            exclude_panel=ORIGINAL, exclusion='ID, prompt bytes or identical figure',
                            per_stratum=PER_STRATUM, counts=COUNTS, questions=rows,
                            coding=dict(url=coding_eval.URL, sha256=coding_eval.SHA256, manifest=metadata),
                            sources={k: v['sha256'] for k, v in questions.SOURCES.items()},
                            primary='unweighted mean of five binary pass fractions, AA reported separately',
                            pairing='both clients per question, alternating first client within each suite',
                            inference='two-sided exact McNemar per binary suite, Holm across five tests'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument('--out', type=Path)
    output.add_argument('--check', type=Path)
    args = parser.parse_args(argv)
    _, groups, metadata = draw(args.data.resolve())
    plan = protocol(groups, metadata)
    if args.out:
        require(not args.out.exists(), 'Choose a new sampling file')
        study._write(args.out, plan)
    elif args.check.read_bytes() != study._bytes(plan) + b'\n':
        raise ValueError('Disjoint transfer sample changed')
    print(json.dumps(dict(id=plan['id'], suites=plan['counts'], excluded=plan['exclude_panel'])))


if __name__ == '__main__':
    main()
