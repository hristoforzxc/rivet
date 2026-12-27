"""Freeze and run the eight-suite comparison. Only run and judge contact Hollow."""

from __future__ import annotations

import argparse
from collections import Counter
from getpass import GetPassWarning, getpass
import json
import math
import os
from pathlib import Path
import sys
import warnings

from rivet import provider
from . import panel_plan, panel_trial, study
from .panel_journal import Journal


def credential(ask):
    base = os.environ.get('HOLLOW_BASE_URL', '').strip() or provider.DEFAULT_BASE_URL
    if provider._endpoint(base) != provider._endpoint(provider.DEFAULT_BASE_URL):
        raise ValueError('This study requires the pinned HTTPS origin')
    if ask:
        if not sys.stdin.isatty():
            raise ValueError('Hidden input requires a terminal')
        with warnings.catch_warnings():
            warnings.simplefilter('error', GetPassWarning)
            return provider._key(getpass('Ключ Hollow (ввод скрыт) > '))
    return provider.load_key(require_default_endpoint=True)


def accounting(events):
    totals = Counter(calls=0, requests=0, input=0, cached=0, output=0, tool_calls=0,
                     missing_usage=0, missing_cache=0, queue_refusals=0)
    for event in events:
        totals['calls'] += 1
        totals['requests'] += len(event.get('attempts', []))
        totals['queue_refusals'] += sum(bool(a.get('queue_refusal')) for a in event.get('attempts', []))
        totals['tool_calls'] += event.get('tool_calls', 0)
        usage = event.get('usage', {})
        if any(type(n) is not int or n < 0 for n in (event.get('tool_calls', 0),
                usage.get('input_tokens', 0), usage.get('output_tokens', 0))):
            raise ValueError('Invalid token or tool count')
        if not {'input_tokens', 'output_tokens'} <= usage.keys():
            totals['missing_usage'] += 1
        n = usage.get('input_tokens', 0)
        totals['input'] += n
        totals['output'] += usage.get('output_tokens', 0)
        cached = usage.get('input_tokens_details', {}).get('cached_tokens')
        if cached is None:
            totals['missing_cache'] += 1
        elif type(cached) is not int or not 0 <= cached <= n:
            raise ValueError('Invalid cache measurement')
        else:
            totals['cached'] += cached
    # Integer microdollars / 4. Unknown cache fields receive no discount.
    rates = {name: int(4 * panel_plan.PRICES[name]) for name in ('input', 'cached', 'output')}
    totals['quarter_micro_usd'] = (rates['input'] * (totals['input'] - totals['cached'])
                                   + rates['cached'] * totals['cached'] + rates['output'] * totals['output'])
    return dict(totals)


def status(journal):
    agents = accounting(e for r in journal.rows if not r.get('interrupted') for e in r['api']['events'])
    judges = accounting(j['event'] for j in journal.grader_calls if not j.get('interrupted'))
    pending = journal.requests().keys() - journal.judges.keys()
    scheduled = Counter(slot['task'] for slot in journal.slots.values())
    scored = Counter(journal.slots[key]['task'] for key in journal.grades)
    return dict(plan=journal.plan['id'], planned=len(journal.slots), attempts=len(journal.rows),
                accepted=len(journal.accepted), interrupted=sum(bool(r.get('interrupted')) for r in journal.rows),
                infra=len(journal.rows) - len(journal.accepted), scored=len(journal.grades),
                matched_tasks=sum(scored[t] == n for t, n in scheduled.items()),
                exhausted=sum(k not in journal.accepted and journal.attempts[k] >= journal.plan['max_attempts']
                              for k in journal.slots), remaining_grader_requests=len(pending),
                exhausted_grades=sum(journal.judge_counts[k] >= panel_plan.JUDGE['attempts'] for k in pending),
                grader_interruptions=sum(bool(j.get('interrupted')) for j in journal.grader_calls),
                complete=len(journal.grades) == len(journal.slots), agent_usage=agents, judge_usage=judges,
                estimated_usd=(agents['quarter_micro_usd'] + judges['quarter_micro_usd']) / 4e6)


def checkpoint(journal):
    summary = status(journal)
    study._write(journal.root / 'summary.json', summary, replace=True)
    return summary


def _stop(kind, reason, consecutive):
    return (kind in ('auth', 'quota', 'config') or reason in ('certificate', 'response_model', 'response_effort')
            or reason.startswith('native_os_error_') or consecutive >= 3)


def _agent(journal, token):
    slot = journal.next_slot()
    row, state, reason = journal.sample(slot, token)
    if state != 'infra' and slot['suite'] not in ('terminal', 'lcb', *panel_plan.JUDGED):
        journal.score(row)
    print(f"{len(journal.accepted)}/{len(journal.slots)} {slot['key']} #{row['attempt']} "
          f"{state} {reason} {row['elapsed']:.1f}s {row['api']['input']}/{row['api']['output']}", flush=True)
    return state == 'infra', row['api']['failure'], reason


def _unjudged(journal):
    for level in range(panel_plan.JUDGE['attempts']):
        for fingerprint, row in journal.requests().items():
            if fingerprint not in journal.judges and journal.judge_counts[fingerprint] == level:
                yield fingerprint, row


def _judge(journal, token):
    fingerprint, row = next(_unjudged(journal))
    item = journal.judge(fingerprint, row, token)
    print(f"judge {row['suite']} {fingerprint[:12]} #{item['attempt']} {item['failure'] or 'ok'}", flush=True)
    return bool(item['failure']), item['failure'], item['reason']


def run(journal, *, ask, limit, ceiling, judge=False):
    count = failures = 0
    token = None
    while limit is None or count < limit:
        if not (next(_unjudged(journal), None) if judge else journal.next_slot()):
            break
        if ceiling is not None and status(journal)['estimated_usd'] >= ceiling:
            print('Estimated-cost stop reached before the next reservation.', flush=True)
            break
        if token is None:
            token = credential(ask)
        bad, kind, reason = (_judge if judge else _agent)(journal, token)
        count += 1
        checkpoint(journal)
        failures = failures + 1 if bad else 0
        if bad and _stop(kind, reason, failures):
            print('Stopped after infrastructure errors:', reason, flush=True)
            return False
    return True


def score(journal, suites=None):
    for key, row in journal.accepted.items():
        if key in journal.grades or suites and row['suite'] not in suites:
            continue
        if row['suite'] in panel_plan.JUDGED and panel_trial.classify(row)[0] == 'score':
            if panel_trial.judge_sha(journal.inv, row) not in journal.judges:
                continue
        result = journal.score(row)
        checkpoint(journal)
        print(f"{len(journal.grades)}/{len(journal.slots)} {key} {result['points']:+d}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('freeze', 'run', 'judge', 'score', 'status', 'audit'))
    parser.add_argument('root', type=Path, help='Private results folder, outside the source checkout')
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--ask-key', action='store_true')
    parser.add_argument('--coding-count', type=int, choices=(6, 12, 18, 24), default=24)
    parser.add_argument('--seed', default=panel_plan.SEED)
    parser.add_argument('--limit', type=int, help='Maximum number of new reservations this invocation')
    parser.add_argument('--ceiling', type=float, help='Stop before another trial once recorded estimate reaches USD')
    parser.add_argument('--suite', action='append', choices=sorted(panel_plan.LIMITS), help='Limit local scoring')
    parser.add_argument('--replay', action='store_true', help='Audit with a fresh run of every code and Linux verifier')
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit <= 0:
        parser.error('Expected a positive limit')
    if args.ceiling is not None and (not math.isfinite(args.ceiling) or args.ceiling <= 0):
        parser.error('Expected a positive estimate limit')
    if not args.seed.strip():
        parser.error('Expected a nonempty seed')
    if args.suite and args.action != 'score' or args.replay and args.action != 'audit':
        parser.error('Unexpected option for this action')
    root = args.root.resolve()
    if args.action == 'freeze':
        if root.is_relative_to(panel_plan.ROOT):
            parser.error('Place the private journal outside the source checkout')
        inv = panel_plan.Inventory(args.data, args.coding_count, args.seed)
        plan = panel_plan.freeze(root, inv)
        print(json.dumps(checkpoint(Journal(root, plan, inv))))
        return 0
    ok = True
    with study._writer(root):
        plan, inv = panel_plan.load(root, args.data, live=args.action == 'run')
        mutating = args.action in ('run', 'judge', 'score')
        journal = Journal(root, plan, inv, repair=mutating)
        if mutating:
            (root / 'audit.json').unlink(missing_ok=True)
        if args.action in ('run', 'judge'):
            ok = run(journal, ask=args.ask_key, limit=args.limit, ceiling=args.ceiling, judge=args.action == 'judge')
        elif args.action == 'score':
            score(journal, args.suite)
        elif args.action == 'audit':
            result = journal.verify(replay=args.replay)
            if study._bytes(status(journal)) != study._bytes(json.loads((root / 'summary.json').read_bytes())):
                raise ValueError('Published summary differs from journal')
            if args.replay or not (root / 'audit.json').exists():
                study._write(root / 'audit.json', result, replace=True)
            ok = result['complete']
        summary = checkpoint(journal) if mutating else status(journal)
        print(json.dumps(summary), flush=True)
    return 0 if ok else 3


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError, RuntimeError, provider.Failure, GetPassWarning) as exc:
        print(f'Panel stopped ({type(exc).__name__}): {exc}', file=sys.stderr)
        sys.exit(2)
