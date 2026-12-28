"""Export an audited panel without prompts, answers, files, credentials or local paths."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import tempfile

from bench import panel, panel_plan, panel_trial, study
from bench.panel_journal import Journal
from .panel_data import read_panel
from .scorecard import require


def _usage(events):
    counters = panel.accounting(events)
    counters['effort'] = dict(Counter(e['effort'] or 'unknown' for e in events if e.get('completed')))
    counters['completed'] = sum(bool(e.get('completed')) for e in events)
    return counters


def _trial(journal, row):
    status, reason = panel_trial.classify(row)
    fields = ('seq', 'key', 'attempt', 'utc', 'id', 'reservation')
    item = {k: row[k] for k in fields}
    item.update(status=status, reason=reason, seconds=row.get('elapsed'),
                timeout=row.get('client', {}).get('timeout'), final=row.get('client', {}).get('final'),
                usage=_usage(row.get('api', {}).get('events', [])))
    if status == 'score' and row['suite'] in panel_plan.JUDGED:
        item['request'] = panel_trial.judge_sha(journal.inv, row)
    return item


def _judge(journal, row):
    fields = ('request', 'attempt', 'suite', 'id', 'reservation')
    item = {k: row[k] for k in fields}
    path = journal.root / 'judge-starts' / f"{row['request']}.{row['attempt']:02}.json"
    start = study._read(path)
    require(start['id'] == row['reservation'], 'Judge reservation changed')
    return dict(item, started=start['started'], seconds=row.get('elapsed'), failure=row.get('failure', 'interrupted'),
                reason=row.get('reason', 'interrupted'), verdict=row.get('verdict'),
                usage=_usage([] if row.get('interrupted') else [row['event']]))


def _lines(items):
    return b''.join(study._bytes(item) + b'\n' for item in items)


def records(journal, audit):
    """Only the pinned plan and strictly typed grading records are exported verbatim."""
    plan = journal.plan
    require(audit == journal.verify(replay=False) | {'id': audit['id'], 'replay': audit['replay']},
            'Audit differs from journal')
    require(audit['id'] == study._digest({k: v for k, v in audit.items() if k != 'id'}), 'Audit digest mismatch')
    files = {'plan.json': study._bytes(plan) + b'\n', 'audit.json': study._bytes(audit) + b'\n',
             'trials.jsonl': _lines(_trial(journal, row) for row in journal.rows),
             'judges.jsonl': _lines(_judge(journal, row) for row in journal.grader_calls),
             'scores.jsonl': _lines(journal.grades[key] for key in sorted(journal.grades))}
    for name, data in files.items():
        require(not re.search(rb'(?i)(?:[a-z]:[\\/]+users[\\/]|/home/|/users/|sk-[a-z0-9_-]{24,}|'
                              rb'github_pat_|gh[pousr]_[a-z0-9]{26,}|bearer\s+|data:image/)', data),
                'Private material detected in ' + name)
    manifest = study._seal(dict(schema=1, plan=plan['id'], audit=audit['id'],
                                files={name: sha256(buf).hexdigest() for name, buf in files.items()},
                                status=panel.status(journal)))
    files['manifest.json'] = study._bytes(manifest) + b'\n'
    return files


def publish(journal, audit, target, *, validate=read_panel):
    files = records(journal, audit)
    require(not target.exists(), 'Choose a new export directory')
    target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        staging = Path(folder) / 'export'
        staging.mkdir()
        for name, raw in files.items():
            (staging / name).write_bytes(raw)
        validate(staging)
        staging.rename(target)
    return json.loads(files['manifest.json'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='Private journal, including its local audit')
    parser.add_argument('dest', type=Path, help='New directory for the public records')
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--partial', action='store_true', help='Allow an incomplete but audited panel')
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    dest = args.dest.resolve()
    require(not dest.is_relative_to(root), 'Keep public and private records separate')
    with study._writer(root):
        plan, inv = panel_plan.load(root, args.data)
        actual = inv.protocol()
        require(set(plan) == {*actual, 'clients', 'created', 'id'} and
                study._bytes({k: plan[k] for k in actual}) == study._bytes(actual), 'Unexpected plan metadata')
        j = Journal(root, plan, inv)
        audit = study._read(root / 'audit.json')
        require(audit['replay'], 'Run bench.panel audit --replay first')
        require(args.partial or audit['complete'], 'An incomplete panel requires --partial')
        require((root / 'summary.json').read_bytes() == study._bytes(panel.status(j)) + b'\n', 'Stale status')
        summary = publish(j, audit, dest)['status']
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
