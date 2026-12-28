"""Rivet vs FreeHand on six previously unused samples. Only run and judge contact the API."""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path
import platform
from statistics import mean, median
import sys

from bench import native, panel_plan, study
from rivet import provider
from . import panel_data, reasoning_eval as evaluation, reasoning_pair as pair, transfer_split as split
from .scorecard import exact, holm, require


SAMPLING_ID = 'cea060ac1d5bbb478b40b9cb0f7dcae7408ca0de51e4fc9b248cb66ef4784a09'
CLIENTS = pair.CLIENTS


def sampling():
    selection = study._read(split.PATH)
    require(selection['id'] == SAMPLING_ID and selection['counts'] == split.COUNTS and
            selection['exclude_panel'] == split.ORIGINAL, 'Transfer sample changed')
    return selection


def schedule(questions):
    """Interleave by progress through each suite. Alternate the first client inside every suite."""
    sizes = Counter(q['suite'] for q in questions)
    require(sizes == split.COUNTS and len(questions) == len({q['id'].casefold() for q in questions}),
            'Duplicate question or missing suite')
    indices = Counter()
    sequence = []
    for q in questions:
        suite = q['suite']
        i = indices[suite]
        indices[suite] += 1
        first = (i + list(split.PER_STRATUM).index(suite)) % 2
        sequence.append((Fraction(i, sizes[suite]), suite, q['id'], first))
    slots = []
    for _, suite, name, first in sorted(sequence):
        for product in CLIENTS[::-1] if first else CLIENTS:
            slots.append(dict(key=name + '.' + product, product=product, task=name, suite=suite))
    return slots


def specification(selection, engine):
    limits = {s: dict(mode=mode, calls=calls, seconds=seconds)
              for s, (mode, calls, seconds) in panel_plan.LIMITS.items() if s in split.COUNTS}
    return dict(schema=1, kind='rivet-paired-transfer', engine=engine['id'], sampling=selection['id'],
                inputs=dict(coding=selection['coding'], questions=selection['sources']),
                model=provider.MODEL, endpoint=provider.DEFAULT_BASE_URL + '/responses', sent_effort=None,
                stream=True, store=False, output=provider.OUTPUT_TOKENS, parallel_contestants=1,
                limits=limits, prices=panel_plan.PRICES, judge=panel_plan.JUDGE, max_attempts=6,
                retry_block_tasks=8, attempts_per_block=3, primary=selection['primary'],
                inference=selection['inference'], suites=split.COUNTS, questions=selection['questions'],
                dependencies=study._read(split.BASE)['dependencies'], slots=schedule(selection['questions']))


class Inventory:
    def __init__(self, data):
        self.engine = evaluation.check_lock(pair.LOCK)
        self.selection = sampling()
        self.lcb = data / 'coding-source/test6.jsonl'
        self.questions, groups, metadata = split.draw(data)
        require(split.protocol(groups, metadata) == self.selection, 'Transfer selection differs from the lock')
        self.rows = {q.id: q for group in groups.values() for q in group}

    def protocol(self):
        current = specification(self.selection, self.engine)
        require(all(version(name) == expected for name, expected in current['dependencies'].items()),
                'Install the pinned panel dependencies')
        return dict(**current, platform=sys.platform, python=platform.python_version(),
                    python_sha256=native._sha(Path(sys.executable)))


def validate_plan(plan):
    engine = study._read(pair.LOCK)
    selected = sampling()
    require(study._read(split.BASE)['id'] == split.ORIGINAL and
            engine['sources']['benchmarks/015/transfer-split.json'] == evaluation._sha(split.PATH),
            'Pinned plan or sampling file changed')
    return pair.validate_runtime(plan, specification(selected, engine), engine)


def freeze(root, data):
    return pair.freeze_study(root, data, Inventory, validate_plan)


def load(root, data, *, live=False):
    return pair.load_study(root, data, Inventory, validate_plan, live=live)


def read_public(path):
    try:
        return panel_data._read(path, schedule=validate_plan)
    except (KeyError, AttributeError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError('Invalid transfer ledger') from exc


def _comparison(ledger, suite):
    matched = ledger.matched(suite)
    size = len(matched)
    data = {}
    for name in CLIENTS:
        grades = [ledger.grades[task + '.' + name]['result'] for task in matched]
        values = [g['points'] for g in grades]
        data[name] = dict(correct=values.count(1), points=sum(values),
                          score=100 * sum(values) / size if size else None)
        if suite == 'aa':
            data[name]['grades'] = dict(Counter(g.get('grade', 'missing') for g in grades))
    diff = Counter(ledger.grades[t + '.rivet']['result']['points'] -
                   ledger.grades[t + '.freehand']['result']['points'] for t in matched)
    return dict(planned=split.COUNTS[suite], matched=size, products=data, ties=diff[0],
                wins=sum(n for k, n in diff.items() if k > 0), losses=sum(n for k, n in diff.items() if k < 0),
                delta=100 * (data['rivet']['points'] - data['freehand']['points']) / size if size else None)


def summary(ledger):
    suites = {name: _comparison(ledger, name) for name in split.COUNTS}
    binary = {k: v for k, v in suites.items() if k != 'aa'}
    matched = [task for name in suites for task in ledger.matched(name)]
    full = ledger.status['complete']
    count = sum(v['matched'] for v in binary.values())
    raw = {k: exact(v['wins'], v['losses']) for k, v in binary.items()} if full else {}
    adjusted = holm(raw)
    for name in binary:
        binary[name].update(exact_p=raw.get(name), holm_p=adjusted.get(name))
    products = {}
    for name in CLIENTS:
        measured = [ledger.accepted[task + '.' + name] for task in matched]
        attempts = [r for r in ledger.trials if r['key'].endswith('.' + name)]
        data = [v['products'][name] for v in binary.values()]
        products[name] = dict(correct=sum(x['correct'] for x in data), total=count,
                              macro=mean(x['score'] for x in data) if full else None,
                              matched_median_seconds=median(r['seconds'] for r in measured) if measured else None,
                              matched_usage=panel_data._total(measured), all_usage=panel_data._total(attempts),
                              attempts=len(attempts), infrastructure=sum(r['status'] == 'infra' for r in attempts))
    return dict(plan=ledger.plan['id'], manifest=ledger.manifest, complete=full, products=products, suites=suites,
                matched=len(matched), planned=sum(split.COUNTS.values()), accepted=ledger.status['accepted'],
                attempts=ledger.status['attempts'], estimated_usd=ledger.status['estimated_usd'],
                exhausted=ledger.status['exhausted'], exhausted_grades=ledger.status['exhausted_grades'])


def export(journal, dest, *, partial=False):
    return pair.publish(journal, dest, read_public, summary, partial=partial)


def main(argv=None):
    return pair.command(sys.modules[__name__], argv, blind_grader=True)


if __name__ == '__main__':
    raise SystemExit(main())
