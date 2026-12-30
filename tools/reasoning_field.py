"""Compare five complete clients on the unused routing sample. Only run contacts the API."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import platform
from statistics import median
import sys

from bench import native, panel_clients, panel_plan, questions, study
from rivet import provider
from . import panel_data, reasoning_eval as evaluation, reasoning_field_split as split, reasoning_pair as pair
from .scorecard import exact, holm, require


SAMPLING_ID = '5ae889f6e91a8d777e5a689f0bcfba27e5c20a1f51767e602614c44fbac13610'
CLIENTS = panel_clients.PRODUCTS


def sampling():
    sample = study._read(split.PATH)
    require(sample['id'] == SAMPLING_ID and sample['exclude'] == evaluation.LOCKED_SPLIT,
            'Different routing sample')
    return sample


def schedule(fingerprints):
    require(len(fingerprints) == 46 and len({q['id'] for q in fingerprints}) == 46 and
            len({q['text_sha256'] for q in fingerprints}) == 46 and
            set(Counter(q['stratum'] for q in fingerprints).values()) == {2} and
            all(q['suite'] == 'bbeh' and q['image_sha256'] is None for q in fingerprints),
            'Unexpected routing task distribution')
    return [dict(key=q['id'] + '.' + product, task=q['id'], product=product, suite='bbeh', allow_offline=True)
            for i, q in enumerate(fingerprints) for product in panel_plan._client_order(i)]


def specification(selection, engine):
    require(evaluation._sha(pair.SPLIT) == evaluation.LOCKED_SPLIT and
            engine['sources']['benchmarks/015/routing-split.json'] == evaluation._sha(split.PATH),
            'Sampling or engine changed')
    original = json.loads(pair.SPLIT.read_bytes())
    mode, calls, seconds = panel_plan.LIMITS['bbeh']
    rows = selection['questions']
    require((mode, calls, seconds) == ('compute', 5, 180) and provider.MODEL == original['paired']['model'],
            'Wrong model or budget')
    return dict(schema=1, kind='rivet-five-client-routing', engine=engine['id'], sampling=selection['id'],
                inputs=original['sources'], model=provider.MODEL, endpoint=provider.DEFAULT_BASE_URL + '/responses',
                sent_effort=None, stream=True, store=False, output=provider.OUTPUT_TOKENS, parallel_contestants=1,
                limits={'bbeh': dict(mode=mode, calls=calls, seconds=seconds)}, prices=panel_plan.PRICES,
                max_attempts=6, retry_block_tasks=8, attempts_per_block=3, primary=selection['primary'],
                inference=selection['inference'], efficiency=selection['efficiency'], policy=selection['policy'],
                suites={'bbeh': len(rows)}, questions=rows, slots=schedule(rows))


class Inventory:
    def __init__(self, data):
        self.engine = evaluation.check_lock(pair.LOCK)
        self.selection = sampling()
        rows = split.select(data)
        require(self.selection == split.protocol(rows), 'Source sample changed')
        self.rows = {q.id: q for q in rows}
        self.questions = questions.Questions.__new__(questions.Questions)
        self.questions.bbeh = questions._module(data, 'bbeh-evaluate.py.txt', 'bbeh_score')

    def protocol(self):
        return dict(**specification(self.selection, self.engine), platform=sys.platform,
                    python=platform.python_version(), python_sha256=native._sha(Path(sys.executable)))


def validate_plan(plan):
    engine = study._read(pair.LOCK)
    return pair.validate_runtime(plan, specification(sampling(), engine), engine, five_clients=True)


def freeze(root, data):
    return pair.freeze_study(root, data, Inventory, validate_plan, identity=panel_clients.identity)


def load(root, data, *, live=False):
    return pair.load_study(root, data, Inventory, validate_plan, live=live, identity=panel_clients.identity)


def read_public(path):
    try:
        ledger = panel_data._read(path, schedule=validate_plan)
        require(not ledger.calls and set(ledger.accepted) == set(ledger.grades), 'Unexpected judges or missing grades')
        return ledger
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError('Invalid routing ledger') from exc


def summary(ledger):
    return compare_clients(ledger, 'bbeh')


def compare_clients(ledger, suite):
    """Use the same paired denominators and four Holm comparisons in both five-client trials."""
    matched = ledger.matched(suite)
    size = len(matched)
    full = ledger.status['complete']
    products, scores = {}, {}
    for name in CLIENTS:
        trials = [t for t in ledger.trials if t['key'].endswith('.' + name)]
        rows = [ledger.accepted[task + '.' + name] for task in matched]
        successes = [ledger.grades[t['key']]['result']['points'] for t in rows]
        scores[name] = successes
        offline = [s for s, t in zip(successes, rows, strict=True) if not t['usage']['calls'] and t['status'] == 'score']
        usage = panel_data._total(rows)
        cost = usage['quarter_micro_usd'] / 4e6
        correct = sum(successes)
        products[name] = dict(correct=correct, accuracy=correct / size if size else None,
                              offline=len(offline), correct_offline=sum(offline),
                              matched_median_seconds=median(t['seconds'] for t in rows) if rows else None,
                              matched_total_seconds=sum(t['seconds'] for t in rows), matched_usage=usage,
                              matched_estimated_usd=cost, matched_usd_per_correct=cost / correct if correct else None,
                              all_usage=panel_data._total(trials), attempts=len(trials),
                              infrastructure=sum(t['status'] == 'infra' for t in trials))
    contrasts = {}
    for name in CLIENTS[1:]:
        diff = Counter(x - y for x, y in zip(scores['rivet'], scores[name], strict=True))
        base = products[name]['correct']
        contrasts[name] = dict(wins=diff[1], losses=diff[-1], ties=diff[0],
                               delta_points=100 * (diff[1] - diff[-1]) / size if size else None,
                               accuracy_ratio=products['rivet']['correct'] / base if base else None,
                               exact_p=exact(diff[1], diff[-1]) if full else None, holm_p=None)
    if full:
        for name, p in holm({k: v['exact_p'] for k, v in contrasts.items()}).items():
            contrasts[name]['holm_p'] = p
    return dict(plan=ledger.plan['id'], manifest=ledger.manifest, complete=full, matched=size,
                accepted=ledger.status['accepted'], attempts=ledger.status['attempts'],
                exhausted=ledger.status['exhausted'], estimated_usd=ledger.status['estimated_usd'],
                planned=len(ledger.plan['questions']), products=products, contrasts=contrasts)


def export(journal, dest, *, partial=False):
    return pair.publish(journal, dest, read_public, summary, partial=partial)


def main(argv=None):
    return pair.command(sys.modules[__name__], argv)


if __name__ == '__main__':
    raise SystemExit(main())
