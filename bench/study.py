"""Freeze, run, resume and replay a matched Hollow comparison. See BENCHMARKS.md."""

import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import tempfile
import time

from rivet import __version__, provider
from rivet.provider import MODEL, OUTPUT_TOKENS, retryable
from rivet.workspace import Workspace
from . import corpus, local, metrics, native, scorer
from .gateway import Gateway


_ROOT = Path(__file__).resolve().parents[1]
_PRODUCTS = ('rivet', 'opencode', 'freehand')
_PILOT = ('mbpp-425', 'humaneval-129', 'workshop-interchange')
# All four discordant public cases in full-02-cut-01, plus one all-pass
# control per suite. Developer feedback only; these are not new holdouts.
_CALIBRATION = ('humaneval-116', 'mbpp-750', 'humaneval-163', 'mbpp-394', 'humaneval-148', 'mbpp-390')
_CALLS, _SECONDS, _SCORE_SECONDS = 10, 240, 10
_SCORE_HASH_SEED = 42
_MAX_FAILURES = 3
_SOURCES = ('rivet/__init__.py', 'rivet/provider.py', 'rivet/agent.py', 'rivet/workspace.py', 'rivet/preview.py',
            'rivet/navigation.py',
            'rivet/drafts.py', 'rivet/deliverables.py', 'rivet/table_preview.py', 'rivet/record_linkage.py',
            'rivet/history.py', 'rivet/reference.py', 'rivet/scaling.py', 'rivet/constraints.py', 'rivet/recall.py',
            'rivet/rewrites.py', 'rivet/rewrite_task.py', 'rivet/answer_groups.py',
            'rivet/evidence.py', 'rivet/streams.py', 'rivet/grids.py', 'rivet/grid_search.py', 'rivet/grid_rules.py',
            'rivet/grid_relations.py', 'rivet/grid_layouts.py', 'rivet/grid_patterns.py', 'rivet/grid_paint.py',
            'rivet/grid_panels.py', 'rivet/grid_counts.py', 'rivet/grid_motion.py', 'rivet/grid_routes.py',
            'rivet/grid_extract.py', 'rivet/grid_motifs.py', 'rivet/grid_tallies.py', 'rivet/grid_objects.py',
            'rivet/grid_regions.py',
            'rivet/grid_dynamics.py', 'rivet/grid_assembly.py', 'rivet/grid_completion.py', 'rivet/grid_stamps.py',
            'rivet/grid_composition.py', 'rivet/grid_sampling.py',
            'rivet/grid_spatial.py',
            'rivet/grid_rearrange.py', 'rivet/grid_extensions.py', 'rivet/grid_clues.py',
            'rivet/grid_extension_lines.py', 'rivet/grid_extension_paths.py',
            'rivet/grid_extension_tiles.py', 'rivet/grid_legends.py',
            'rivet/grid_extension_copies.py', 'rivet/grid_extension_routes.py',
            'rivet/grid_extension_masks.py', 'rivet/grid_ranking.py',
            'rivet/grid_mixed.py', 'rivet/grid_mixed_frames.py',
            'rivet/grid_mixed_motion.py', 'rivet/grid_mixed_patterns.py',
            'rivet/grid_mixed_dynamics.py',
            'rivet/grid_rearrange_frames.py', 'rivet/grid_rearrange_motion.py',
            'bench/__init__.py', 'bench/study.py', 'bench/scorer.py', 'bench/metrics.py',
            'bench/gateway.py', 'bench/native.py', 'bench/driver.py', 'bench/corpus.py', 'bench/local.py',
            'bench/data/humaneval.json', 'bench/data/mbpp.json')


def _bytes(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(',', ':')).encode('utf-8')


def _digest(data):
    return hashlib.sha256(_bytes(data)).hexdigest()


def _seal(data):
    return dict(data, id=_digest(data))


def _read(path):
    data = json.loads(path.read_bytes())
    claimed = data.pop('id')
    if claimed != _digest(data):
        raise ValueError(f'Checksum mismatch: {path.name}')
    return dict(data, id=claimed)


def _write(path, data, *, replace=False):
    payload = data.encode('utf-8') if isinstance(data, str) else _bytes(data) + b'\n'
    if not replace:
        # Retain the sealed record across a failed link or process interruption.
        pending = path.with_suffix('.pending')
        with pending.open('xb') as temp:
            temp.write(payload)
            temp.flush()
            os.fsync(temp.fileno())
        os.link(pending, path)
        pending.unlink()
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(payload)
        temp.flush()
        os.fsync(temp.fileno())
    try:
        os.replace(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def _recover(root):
    for directory in ('attempts', 'scores'):
        for pending in (root / directory).glob('*.pending'):
            record = _read(pending)  # A partial record blocks resume, never silently reroll it.
            target = pending.with_suffix('.json')
            if not target.exists():
                os.link(pending, target)
            elif _read(target) != record:
                raise ValueError(f'Conflicting records: {target.name}')
            pending.unlink()


@contextmanager
def _writer(root):
    # OS locks disappear on process termination; the file itself can stay.
    with (root / '.lock').open('a+b') as handle:
        handle.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def cases():
    rows = local.tasks() + corpus.tasks()
    result = {row['id']: row for row in rows}
    if len(result) != len(rows) or Counter(t['suite'] for t in rows) != {
            'workshop': 8, 'humaneval': 164, 'mbpp': 427}:
        raise ValueError('Unexpected task inventory')
    return result


def schedule(kind, tasks):
    if kind in ('pilot', 'calibration'):
        groups = [(name, 1) for name in (_PILOT if kind == 'pilot' else _CALIBRATION)]
    elif kind == 'full':
        # Spread repetitions over the run. Interleave suites in proportion to their size.
        groups = []
        for suite, repeats in [('workshop', 4), ('humaneval', 1), ('mbpp', 1)]:
            names = [name for name, task in tasks.items() if task['suite'] == suite]
            names.sort(key=lambda name: _digest(['rivet-1', name]))
            items = [(name, i + 1) for i in range(repeats) for name in names]
            groups.extend((i / len(items), name, repeat) for i, (name, repeat) in enumerate(items))
        groups = [(name, repeat) for _, name, repeat in sorted(groups)]
    else:
        raise ValueError('Expected pilot, calibration or full')
    slots = []
    positions = Counter({'mbpp': 0, 'humaneval': 1, 'workshop': 2})
    for name, repeat in groups:
        suite = tasks[name]['suite']
        start = positions[suite] % len(_PRODUCTS)
        positions[suite] += 1
        for product in _PRODUCTS[start:] + _PRODUCTS[:start]:
            slots.append(dict(key=f'{name}-{repeat}-{product}', product=product,
                              task=name, repeat=repeat, suite=suite))
    return slots


def _sources(folder):
    return {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in _SOURCES}


def _plan(kind, jobs, tasks):
    if type(jobs) is not int or jobs not in (1, 2):
        raise ValueError('Use one or two simultaneous slots')
    if provider.MODEL != 'gpt-6.2-sol' or provider.EFFORT is not None:
        raise ValueError('Expected Hollow gpt-6.2-sol with provider-selected effort')
    slots = schedule(kind, tasks)
    return dict(schema=2, kind=kind, jobs=jobs, slots=slots, source=_sources(_ROOT),
                tasks={name: _digest(tasks[name]) for name in {s['task'] for s in slots}},
                provider=provider.DEFAULT_BASE_URL + '/responses', model=MODEL, sent_effort=None,
                observed_effort_required=None, store=False, stream=True,
                calls=_CALLS, seconds=_SECONDS, output=OUTPUT_TOKENS, score_seconds=_SCORE_SECONDS,
                score_hash_seed=_SCORE_HASH_SEED,
                rivet=__version__, python=platform.python_version(), platform=sys.platform,
                timing='process: configuration to exit, perf_counter',
                python_sha256=hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest())


def freeze(root, kind, jobs=1):
    root = Path(root)
    if root.exists():
        raise FileExistsError(root)
    plan = _plan(kind, jobs, cases())
    plan.update(peers=native.identity(), created=datetime.now(timezone.utc).isoformat())
    plan = _seal(plan)
    root.mkdir(parents=True)
    for folder in ('attempts', 'scores'):
        (root / folder).mkdir()
    for name in _SOURCES:
        path = root / 'frozen' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((_ROOT / name).read_bytes())
    if _sources(root / 'frozen') != plan['source']:
        raise ValueError('Sources changed during freeze')
    _write(root / 'plan.json', plan)
    _publish(root, plan, [])
    return plan


def _load(root, *, live):
    plan, tasks = _read(root / 'plan.json'), cases()
    current = _plan(plan['kind'], plan['jobs'], tasks)
    if any(plan[k] != v for k, v in current.items()) or _sources(root / 'frozen') != plan['source']:
        raise ValueError('Plan, code or tasks changed. Use the frozen version or create a new study.')
    if live and plan['peers'] != native.identity():
        raise ValueError('The installed peers differ from the plan')
    return plan, tasks


def load_key():
    # The sealed study records one specific endpoint. Reject configuration drift
    # before launching peers or invalidating the previous offline audit.
    return provider.load_key(require_default_endpoint=True)


def trial(product, prompt, initial, key):
    """The candidate gets only a fresh directory and the shared public prompt."""
    with tempfile.TemporaryDirectory(prefix='rivet-slot-', ignore_cleanup_errors=True) as directory:
        work = Path(directory) / 'work'
        work.mkdir()
        workspace = Workspace(work)
        for name, text in initial.items():
            workspace.write(name, text)
        workspace.apply()
        with (native.profile(work, Path(directory) / 'home') as env,
              Gateway(key, _CALLS, _SECONDS, OUTPUT_TOKENS) as gateway):
            started = time.perf_counter()
            client, elapsed = native.measured(product, work, env, gateway.base, prompt,
                                               started, started + _SECONDS, _CALLS)
        api = gateway.report()
        snapshot = {}
        try:
            size = 0
            for name in workspace.files(strict_io=True):
                text = workspace.read(name)
                size += len(text.encode('utf-8'))
                if size > 64 * 1024 * 1024 or len(snapshot) >= 8192:
                    raise ValueError('oversized submission')
                snapshot[name] = text
        except OSError:
            return dict(elapsed=elapsed, files=None, snapshot_error='snapshot_io', client=client, api=api)
        except ValueError:
            snapshot = None
        return dict(elapsed=elapsed, files=snapshot, client=client, api=api)


def _check_api(api, *, calls=_CALLS, output=OUTPUT_TOKENS):
    events = api['events']
    if type(api['calls']) is not int or api['calls'] != len(events) or len(events) > calls:
        raise ValueError('Inconsistent API call count')
    for i, event in enumerate(events):
        attempts = event['attempts']
        if (event['sent_effort'] is not None or type(event['max_output_tokens']) is not int
                or event['max_output_tokens'] != output or not provider.valid_observed_effort(event['effort'])
                or not 1 <= len(attempts) <= 2 or len(attempts) == 2 and not retryable(attempts[0])):
            raise ValueError('Inconsistent request evidence')
        usage = event['usage']
        for field in ('input_tokens', 'output_tokens'):
            n = usage.get(field, 0)
            if type(n) is not int or n < 0:
                raise ValueError('Invalid usage')
        if event['failure']:
            if (i != len(events) - 1 or (api['failure'], api['reason']) !=
                    (event['failure'], event['reason'])):
                raise ValueError('Invalid terminal failure')
        elif (type(attempts[-1]['http']) is not int or attempts[-1]['http'] != 200 or attempts[-1].get('failure')
              or event.get('completed', True) is not True or event['model'] != MODEL
              or not {'input_tokens', 'output_tokens'} <= usage.keys()
              or usage['output_tokens'] > output):
            raise ValueError('Mismatched response or usage')
        elif 'total_tokens' in usage and (type(usage['total_tokens']) is not int
                                         or usage['total_tokens'] != usage['input_tokens'] + usage['output_tokens']):
            raise ValueError('Inconsistent response token count')
    for field in ('input', 'output'):
        if type(api[field]) is not int or api[field] != sum(e['usage'].get(field + '_tokens', 0) for e in events):
            raise ValueError('Inconsistent token count')


def classify(row, *, calls=_CALLS, seconds=_SECONDS, allow_offline=False):
    """Return (status, reason); only 'score' can earn a pass from private tests."""
    api, client = row['api'], row['client']
    _check_api(api, calls=calls)
    if not math.isfinite(row['elapsed']) or row['elapsed'] < 0:
        raise ValueError('Invalid duration')
    kind, reason = api['failure'], api['reason']
    detail = client['detail']
    if reason == 'max_output_tokens' and api['events']:
        last = api['events'][-1]
        if last['model'] != MODEL:
            return 'infra', 'response_model'
    if kind == 'budget' or reason in ('deadline', 'output_limit_exceeded', 'max_output_tokens'):
        return 'budget', reason
    if kind:
        if kind == 'protocol' and (reason.startswith('http_4') or reason in (
                'invalid_length', 'invalid_request', 'invalid_reasoning', 'request_model')):
            return 'client', reason
        return 'infra', reason or kind
    if client['timeout'] or row['elapsed'] > seconds or detail in ('call_limit', 'deadline', 'budget'):
        return 'budget', 'call_limit' if detail in ('call_limit', 'budget') else 'deadline'
    if detail.startswith('native_os_error_') and not api['calls']:
        return 'infra', detail
    if client['code'] != 0 or client['final'] is not True or detail or (not api['calls'] and not allow_offline):
        return 'client', detail or 'missing_evidence'
    if row.get('snapshot_error') == 'snapshot_io':
        return 'infra', 'snapshot_io'
    if not isinstance(row['files'], dict):
        return 'fail', 'invalid_submission'
    return 'score', ''


def _judge(row, tests):
    status, reason = classify(row)
    if status == 'score':
        # Broken fixtures and interpreter failures must leave the raw submission intact.
        compile(tests, '<tests>', 'exec')
        try:
            result = scorer.score(row['files'], tests, timeout=_SCORE_SECONDS, hash_seed=_SCORE_HASH_SEED)
        except ValueError:
            return 'fail', 'invalid_submission'
        return ('pass' if result['passed'] else 'fail'), result['reason']
    return status, reason


def _evaluate(root, row, tests, *, replay=False):
    path = root / 'scores' / _filename(row['key'], row['attempt'])
    old = _read(path) if path.exists() else None
    if old and old['submission'] != row['id']:
        raise ValueError(f"Score refers to a different submission: {row['key']}")
    if replay or old is None:
        status, reason = _judge(row, tests)
        score = _seal(dict(submission=row['id'], status=status, reason=reason))
        if replay and old != score:
            raise ValueError(f"Replay mismatch: {row['key']} ({status}: {reason})")
        if old is None:
            _write(path, score)
    else:
        status, reason = old['status'], old['reason']
        actual = classify(row)
        if (actual[0] == 'score' and status not in ('pass', 'fail') or
                actual[0] != 'score' and actual != (status, reason)):
            raise ValueError(f"Invalid adjudication: {row['key']}")
    return dict(key=row['key'], attempt=row['attempt'], status=status, reason=reason,
                elapsed=row['elapsed'], api=row['api'])


def _filename(key, number):
    return f'{key}.{number:05d}.json'


def _restore(root, plan, tasks, *, replay=False):
    slots = {s['key']: s for s in plan['slots']}
    attempts = {p.name for p in (root / 'attempts').glob('*.json')}
    recorded = {p.name for p in (root / 'scores').glob('*.json')}
    if recorded - attempts or replay and attempts != recorded:
        raise ValueError('Missing submission or verdict')
    rows, done, counts = [], set(), Counter()
    for name in sorted(attempts):
        row = _read(root / 'attempts' / name)
        key = row['key']
        counts[key] += 1
        if (row['plan'] != plan['id'] or key not in slots or key in done or row['attempt'] != counts[key]
                or name != _filename(key, counts[key])):
            raise ValueError(f'Invalid attempt chain: {name}')
        result = _evaluate(root, row, tasks[slots[key]['task']]['tests'], replay=replay)
        rows.append(result)
        if result['status'] != 'infra':
            done.add(key)
    return rows, done, counts


def _publish(root, plan, rows):
    summary = metrics.summarize(plan, rows)
    _write(root / 'summary.json', summary, replace=True)
    _write(root / 'report.md', metrics.markdown(summary), replace=True)
    return summary


def _capture(root, plan_id, slot, number, prompt, initial, token):
    # The worker persists before returning, even if another worker's evaluation fails.
    started = datetime.now(timezone.utc).isoformat()
    view = trial(slot['product'], prompt, initial, token)
    row = _seal(dict(view, key=slot['key'], plan=plan_id, attempt=number, started=started))
    _write(root / 'attempts' / _filename(slot['key'], number), row)
    return row


def run(root, limit=None, *, progress=None):
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError('Limit must be positive')
    root = Path(root)
    with _writer(root):
        plan, tasks = _load(root, live=True)
        _recover(root)
        rows, done, counts = _restore(root, plan, tasks)
        queue = deque(s for s in plan['slots'] if s['key'] not in done)
        token = load_key() if queue else None
        if queue:
            (root / 'audit.json').unlink(missing_ok=True)
        active, sent, failures = {}, 0, 0
        halted = False
        with ThreadPoolExecutor(max_workers=plan['jobs']) as pool:
            while True:
                while (not halted and queue and len(active) < plan['jobs']
                       and (limit is None or sent < limit)):
                    slot = queue.popleft()
                    task = tasks[slot['task']]
                    counts[slot['key']] += 1
                    job = pool.submit(_capture, root, plan['id'], slot, counts[slot['key']],
                                      task['prompt'], task['files'], token)
                    active[job] = slot
                    sent += 1
                if not active:
                    break
                for job in wait(active, return_when=FIRST_COMPLETED).done:
                    slot = active.pop(job)
                    result = _evaluate(root, job.result(), tasks[slot['task']]['tests'])
                    rows.append(result)
                    if result['status'] == 'infra':
                        queue.append(slot)
                        failures += 1
                        if (failures >= _MAX_FAILURES or result['api']['failure'] in ('auth', 'config', 'quota')
                                or result['reason'] in ('response_effort', 'response_model', 'certificate')
                                or result['reason'].startswith('native_os_error_')):
                            halted = True
                    else:
                        done.add(slot['key'])
                        failures = 0
                    if progress:
                        progress(result, len(done), len(plan['slots']))
                    _publish(root, plan, rows)
        return _publish(root, plan, rows)


def audit(root):
    """Re-execute snapshots, recompute all pairings and compare with saved output, offline."""
    root = Path(root)
    with _writer(root):
        plan, tasks = _load(root, live=False)
        (root / 'audit.json').unlink(missing_ok=True)
        if any(any((root / folder).glob('*.pending')) for folder in ('attempts', 'scores')):
            raise ValueError('Incomplete publication: resume before audit')
        rows, _, _ = _restore(root, plan, tasks, replay=True)
        result = metrics.summarize(plan, rows)
        if result != json.loads((root / 'summary.json').read_bytes()):
            raise ValueError('Summary mismatch')
        if metrics.markdown(result) != (root / 'report.md').read_text(encoding='utf-8'):
            raise ValueError('Markdown mismatch')
        _write(root / 'audit.json', _seal(dict(plan=plan['id'], summary=_digest(result),
               valid=result['valid'], attempts=len(rows), at=datetime.now(timezone.utc).isoformat())),
               replace=True)
        return result


def _progress(row, valid, planned):
    print(f"{valid}/{planned} {row['key']} #{row['attempt']} {row['status']} {row['reason']} "
          f"{row['elapsed']:.2f}s {row['api']['input']}/{row['api']['output']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('freeze', 'start', 'run', 'audit'):
        command = commands.add_parser(name)
        command.add_argument('root', type=Path)
        if name in ('freeze', 'start'):
            command.add_argument('--kind', choices=['pilot', 'calibration', 'full'], required=True)
            command.add_argument('--jobs', type=int, choices=[1, 2], default=1)
        if name in ('start', 'run'):
            command.add_argument('--limit', type=int, help='maximum new attempts in this invocation')
    args = parser.parse_args()
    if args.command in ('start', 'freeze'):
        plan = freeze(args.root, args.kind, args.jobs)
        print(f"{plan['kind']} {plan['id']} · {len(plan['slots'])} slots", flush=True)
        if args.command == 'freeze':
            return 0
    if args.command != 'audit':
        summary = run(args.root, args.limit, progress=_progress)
        if not summary['complete'] and args.limit is None:
            print('Paused after infrastructure failures. Resume with run.', flush=True)
            return 3
    summary = audit(args.root)
    print(f"Replayed {summary['valid']}/{summary['planned']}, infra={summary['infra']}, "
          f"lead={summary['lead']}: {args.root / 'report.md'}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
