"""Paired Rivet and FreeHand trials on the predeclared reasoning split. Only run contacts the API."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
import math
from pathlib import Path
import platform
import re
import shutil
from statistics import median
import sys

from bench import native, panel, panel_plan, questions, study
from bench.panel_journal import Journal
from rivet import __version__, provider
from . import panel_data, panel_export, reasoning_eval as evaluation
from .scorecard import exact, is_hash, require


CLIENTS = ('rivet', 'freehand')
SPLIT = evaluation.STUDY / 'reasoning-split.json'
LOCK = evaluation.STUDY / 'engine.json'


def schedule(fingerprints):
    """Odd stratum count reverses the starting client within each category on its second task."""
    slots = []
    for i, q in enumerate(fingerprints):
        for name in CLIENTS[::(-1 if i % 2 else 1)]:
            slots.append(dict(key=q['id'] + '.' + name, task=q['id'], product=name, suite='bbeh'))
    return slots


def clients():
    metadata = native.identity(freehand_only=True)['freehand']
    return {'rivet': {'version': __version__}, 'freehand': {k: v for k, v in metadata.items() if k != 'path'}}


def specification(split, engine, fingerprints):
    plan = split['paired']
    budget = {k: plan[k] for k in ('mode', 'calls', 'seconds')}
    require(tuple(plan['products']) == CLIENTS and provider.MODEL == plan['model'] and
            tuple(budget.values()) == panel_plan.LIMITS['bbeh'], 'Budget, model or participants changed')
    return dict(schema=1, kind='rivet-paired-reasoning', engine=engine['id'], split_sha256=evaluation.LOCKED_SPLIT,
                inputs=split['sources'], model=plan['model'], endpoint=provider.DEFAULT_BASE_URL + '/responses',
                sent_effort=None, stream=True, store=False, output=provider.OUTPUT_TOKENS, parallel_contestants=1,
                limits={'bbeh': budget}, prices=panel_plan.PRICES, max_attempts=6, retry_block_tasks=8,
                attempts_per_block=3, primary=plan['metric'], inference=plan['inference'],
                suites={'bbeh': len(fingerprints)}, questions=fingerprints, slots=schedule(fingerprints))


class Inventory:
    def __init__(self, data):
        self.engine = evaluation.check_lock(LOCK)
        rows = evaluation.inventory(data, 'paired')
        self.rows = {q.id: q for q in rows}
        self.split = json.loads(SPLIT.read_bytes())
        self.questions = questions.Questions.__new__(questions.Questions)
        self.questions.bbeh = questions._module(data, 'bbeh-evaluate.py.txt', 'bbeh_score')

    def protocol(self):
        return dict(**specification(self.split, self.engine, [q.fingerprint() for q in self.rows.values()]),
                    platform=sys.platform, python=platform.python_version(), python_sha256=native._sha(Path(sys.executable)))


def freeze(root, data):
    return freeze_study(root, data, Inventory, validate_plan)


def freeze_study(root, data, inventory, validate, *, identity=None, lock=None):
    require(not root.resolve().is_relative_to(evaluation.ROOT), 'Use a private directory outside the checkout')
    inv = inventory(data)
    plan = study._seal(dict(**inv.protocol(), created=panel_plan.now(), clients=(identity or clients)()))
    validate(plan)
    root.mkdir(parents=True)
    for name in panel_plan.FOLDERS:
        (root / name).mkdir()
    for path in inv.engine['sources']:
        dst = root / 'frozen' / path
        dst.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(evaluation.ROOT / path, dst)
    frozen = root / 'frozen'
    metadata = frozen / 'benchmarks/015'
    metadata.mkdir(exist_ok=True, parents=True)
    target = frozen / lock.relative_to(evaluation.ROOT) if lock else metadata / 'engine.json'
    target.parent.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(lock or LOCK, target)
    shutil.copyfile(SPLIT, metadata / 'reasoning-split.json')
    require(evaluation._sha(metadata / 'reasoning-split.json') == evaluation.LOCKED_SPLIT,
            'The split changed while freezing the study')
    evaluation.check_lock(target, frozen)
    study._write(root / 'plan.json', plan)
    return panel.checkpoint(Journal(root, plan, inv))


def load(root, data, *, live=False):
    return load_study(root, data, Inventory, validate_plan, live=live)


def load_study(root, data, inventory, validate, *, live, identity=None, lock=None):
    plan = study._read(root / 'plan.json')
    inv = inventory(data)
    validate(plan)
    location = lock.relative_to(evaluation.ROOT) if lock else Path('benchmarks/015/engine.json')
    require(inv.engine == evaluation.check_lock(root / 'frozen' / location, root / 'frozen'),
            'Engine differs from immutable copy')
    require(evaluation._sha(root / 'frozen/benchmarks/015/reasoning-split.json') == evaluation.LOCKED_SPLIT,
            'Frozen split changed')
    expected = inv.protocol()
    if not live:
        for key in ('platform', 'python', 'python_sha256'):
            expected[key] = plan[key]
    require(study._seal(dict(**expected, created=plan['created'], clients=plan['clients'])) == plan,
            'Paired trial specification changed')
    if live:
        require(plan['clients'] == (identity or clients)(), 'Installed participant changed')
    return plan, inv


def validate_plan(plan):
    """Reconstruct the task and client order without a dataset, credentials or installed clients."""
    require(evaluation._sha(SPLIT) == evaluation.LOCKED_SPLIT, 'Sampling plan changed')
    split = json.loads(SPLIT.read_bytes())
    engine = study._read(LOCK)
    fingerprints = plan['questions']
    pairs = split['groups']['paired']
    require(len(fingerprints) == len(pairs) == 46 and engine['split_sha256'] == evaluation.LOCKED_SPLIT,
            'Wrong sample or lock')
    for i, (q, index) in enumerate(zip(fingerprints, pairs, strict=True)):
        require(q == dict(id=f'bbeh-{index}', suite='bbeh', stratum=split['strata'][i % len(split['strata'])],
                          text_sha256=q['text_sha256'], image_sha256=None) and is_hash(q['text_sha256']),
                'Unexpected question identity')
    current = specification(split, engine, fingerprints)
    return validate_runtime(plan, current, engine)


def validate_runtime(plan, current, engine, *, five_clients=False):
    meta = ('created', 'clients', 'python', 'python_sha256', 'platform')
    expected = study._seal(dict(current, **{k: plan[k] for k in meta}))
    require(study._bytes(expected) == study._bytes(plan), 'Unrecognized plan metadata or protocol')
    created = datetime.fromisoformat(plan['created'])
    require(created.utcoffset() is not None and created.isoformat() == plan['created'] and plan['platform'] == 'win32'
            and is_hash(plan['python_sha256']) and re.fullmatch(r'3\.\d+\.\d+', plan['python']), 'Bad runtime metadata')
    pair = plan['clients']
    if five_clients:
        panel_data._clients(plan)
        for name, version in native._VERSIONS.items():
            require(pair[name]['version'] == version, 'Wrong participant version')
        for name, (_, _, _, version) in panel_plan.clients._JS.items():
            require(pair[name]['version'] == version, 'Wrong participant version')
    else:
        require(set(pair) == set(CLIENTS), 'Wrong participant list')
    peer = pair['freehand']
    require(pair['rivet'] == {'version': engine['version']} and
            set(peer) == {'version', 'sha256', 'source_sha256'} and peer['version'] == native._VERSIONS['freehand']
            and is_hash(peer['sha256']) and is_hash(peer['source_sha256']), 'Bad participant metadata')
    return {item['key']: item for item in plan['slots']}


def read_public(path):
    try:
        result = panel_data._read(path, schedule=validate_plan)
        require(not result.calls and set(result.accepted) == set(result.grades), 'Unexpected judges or missing grades')
        return result
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError('Invalid paired study data') from exc


def summary(ledger):
    matched = ledger.matched('bbeh')
    products = {}
    by_task = {}
    per_stratum = {}
    for q in ledger.plan['questions']:
        task = q['id']
        group = per_stratum.setdefault(q['stratum'], {'matched': 0, 'rivet': 0, 'freehand': 0})
        if task in matched:
            group['matched'] += 1
            by_task[task] = {}
            for name in CLIENTS:
                value = ledger.grades[task + '.' + name]['result']['points']
                group[name] += value
                by_task[task][name] = value
    for product in CLIENTS:
        attempts = [r for r in ledger.trials if r['key'].endswith('.' + product)]
        runs = [ledger.accepted[task + '.' + product] for task in matched]
        timings = [r['seconds'] for r in runs]
        passed = sum(row[product] for row in by_task.values())
        usd = sum(r['usage']['quarter_micro_usd'] for r in runs) / 4e6
        products[product] = dict(correct=passed, accuracy=passed / len(runs) if runs else None,
                                 matched_median_seconds=median(timings) if timings else None,
                                 matched_calls=sum(r['usage']['calls'] for r in runs), matched_estimated_usd=usd,
                                 matched_usd_per_correct=usd / passed if passed else None,
                                 all_attempts=panel_data._total(attempts),
                                 infrastructure=sum(r['status'] == 'infra' for r in attempts))
    contrasts = Counter(x['rivet'] - x['freehand'] for x in by_task.values())
    won, lost = contrasts[1], contrasts[-1]
    baseline = products['freehand']['correct']
    full = ledger.status['complete']
    return dict(plan=ledger.plan['id'], manifest=ledger.manifest, complete=full, matched=len(matched),
                accepted=ledger.status['accepted'], attempts=ledger.status['attempts'],
                exhausted=ledger.status['exhausted'], estimated_usd=ledger.status['estimated_usd'],
                planned=len(ledger.plan['questions']), products=products, strata=per_stratum,
                wins=won, losses=lost, ties=contrasts[0],
                delta_points=100 * (won - lost) / len(matched) if matched else None,
                accuracy_ratio=products['rivet']['correct'] / baseline if baseline else None,
                exact_two_sided_p=exact(won, lost) if full else None)


def export(journal, dest, *, partial=False):
    return publish(journal, dest, read_public, summary, partial=partial)


def publish(journal, dest, reader, summarize, *, partial):
    require(not dest.resolve().is_relative_to(journal.root.resolve()), 'Keep the private journal separate')
    audit = journal.verify(replay=True)
    require(audit['complete'] or partial, 'Incomplete comparison requires --partial')
    require((journal.root / 'summary.json').read_bytes() == study._bytes(panel.status(journal)) + b'\n',
            'Stale status, run score before exporting')
    panel_export.publish(journal, audit, dest, validate=reader)
    return summarize(reader(dest))


def main(argv=None):
    return command(sys.modules[__name__], argv)


def command(study_type, argv, *, blind_grader=False):
    p = argparse.ArgumentParser(description=study_type.__doc__)
    actions = ['freeze', 'run', 'score', 'status', 'export', 'report']
    if blind_grader:
        actions.append('judge')
    p.add_argument('action', choices=actions)
    p.add_argument('root', type=Path)
    p.add_argument('--data', type=Path)
    p.add_argument('--dest', type=Path)
    p.add_argument('--partial', action='store_true')
    p.add_argument('--ask-key', action='store_true')
    p.add_argument('--limit', type=int)
    p.add_argument('--ceiling', type=float, help='Stop before a new trial once the recorded estimate reaches USD')
    args = p.parse_args(argv)
    if args.action != 'report' and not args.data:
        p.error('Provide --data pointing to the pinned source directory')
    if args.action == 'export' and not args.dest:
        p.error('Provide --dest for a new public export')
    if (args.action in ('run', 'judge') and (not args.ceiling or not math.isfinite(args.ceiling) or args.ceiling <= 0)
            or args.limit is not None and args.limit < 1):
        p.error('Use positive run limits and a finite --ceiling')
    root = args.root.resolve()
    ok = True
    if args.action == 'report':
        result = study_type.summary(study_type.read_public(root))
    elif args.action == 'freeze':
        result = study_type.freeze(root, args.data)
    else:
        with study._writer(root):
            live = args.action in ('run', 'judge')
            plan, inv = study_type.load(root, args.data, live=live)
            journal = Journal(root, plan, inv, repair=live or args.action == 'score')
            if live or args.action == 'score':
                panel.score(journal)
                if live:
                    ok = panel.run(journal, ask=args.ask_key, limit=args.limit, ceiling=args.ceiling,
                                   judge=args.action == 'judge')
                    if args.action == 'judge':
                        panel.score(journal)
                result = panel.checkpoint(journal)
            elif args.action == 'export':
                result = study_type.export(journal, args.dest, partial=args.partial)
            else:
                result = panel.status(journal)
    print(json.dumps(result, sort_keys=True))
    return 0 if ok else 2


if __name__ == '__main__':
    raise SystemExit(main())
