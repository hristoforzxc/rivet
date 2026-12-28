"""Replay --local-first with the model disconnected. Keep fallbacks in the denominator."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

from bench import study
from rivet import answer
from . import reasoning_eval as evaluation


class NeedsModel(Exception):
    """Stop at the first request, before transport, authentication or sampling."""


class Disconnected:
    def respond(self, body, timeout):
        raise NeedsModel


def route(prompt):
    response = answer.answer(prompt, local_first=True, client=Disconnected())
    usage = response['usage']
    if (response.get('model', True) is not None or response['format_warnings'] or
            not isinstance(response['answer'], str) or not response['answer'].strip() or
            usage != dict(calls=0, input_tokens=0, output_tokens=0, computations=0, local_checks=1)):
        raise ValueError('Unexpected result from local routing')
    return response['answer']


def measure(rows, grader, timings, *, run=route):
    records = []
    calls = Counter(dict.fromkeys(('correct', 'incorrect', 'needs_model', 'error'), 0))
    seen = set()
    with (patch('socket.socket.connect', side_effect=RuntimeError('Network disabled')),
          patch('subprocess.Popen', side_effect=RuntimeError('Subprocesses disabled')),
          patch.object(answer, 'Client', side_effect=RuntimeError('Provider disabled'))):
        for q in rows:
            if q.id in seen:
                raise ValueError('Repeated question')
            seen.add(q.id)
            started = perf_counter()
            try:
                prediction = run(q.prompt)
            except NeedsModel:
                outcome = 'needs_model'
            except Exception:
                outcome = 'error'
            else:
                timings.append(perf_counter() - started)
                passed = grader(prediction, q.reference)
                if type(passed) is not bool:
                    raise ValueError('Expected a boolean grade')
                outcome = 'correct' if passed else 'incorrect'
            calls[outcome] += 1
            records.append(dict(task=q.id, stratum=q.stratum, outcome=outcome))
    return dict(total=len(seen), local=calls['correct'] + calls['incorrect'], outcomes=dict(calls)), records


def report(data, group, lock, timings):
    if group not in ('development', 'offline', 'replication'):
        raise ValueError('The paired sample is reserved for live participants')
    engine = evaluation.manifest() if group == 'development' else evaluation.check_lock(lock)
    summary, records = measure(evaluation.inventory(data, group), evaluation.grader(data), timings)
    if engine != evaluation.manifest():
        raise ValueError('Software changed during routing')
    return study._seal(dict(schema=1, kind='local-first-routing-diagnostic', split_sha256=evaluation.LOCKED_SPLIT,
                            engine=engine['id'], group=group, summary=summary, records=records))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('group', choices=('development', 'offline', 'replication'))
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--lock', type=Path, default=evaluation.STUDY / 'engine.json')
    outputs = p.add_mutually_exclusive_group()
    outputs.add_argument('--out', type=Path)
    outputs.add_argument('--check', type=Path)
    args = p.parse_args(argv)
    timings = []
    item = report(args.data, args.group, args.lock, timings)
    if args.out:
        if args.out.exists():
            raise FileExistsError('Choose a new routing report file')
        study._write(args.out, item)
    if args.check and args.check.read_bytes() != study._bytes(item) + b'\n':
        raise ValueError('Routing results differ from the replay')
    latency = round(median(timings) * 1000, 3) if timings else None
    print(json.dumps(dict(id=item['id'], **item['summary'], local_median_ms=latency), sort_keys=True))
    return 2 if item['summary']['outcomes']['error'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
