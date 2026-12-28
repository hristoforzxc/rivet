"""An append-only journal of starts, immutable submissions and independent verdicts."""

from __future__ import annotations

from collections import Counter
import os
from pathlib import Path
import re

from . import panel_trial as trial, study
from .panel_plan import FOLDERS, JUDGE, JUDGED, now


def _name(slot, number):
    stem = slot['key']
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', stem) or stem.startswith('.') or '..' in stem:
        raise ValueError('Unsafe slot identifier')
    return f'{stem}.{number:02}.json'


def _record(path):
    data = study._read(path)
    if path.read_bytes() != study._bytes(data) + b'\n':
        raise ValueError('Unexpected serialization or duplicate fields: ' + path.name)
    return data


def _read_all(folder, *, repair):
    if not folder.is_dir() or folder.is_symlink() or folder.is_junction():
        raise ValueError('Unexpected journal directory')
    for p in folder.iterdir():
        if not p.is_file() or p.is_symlink() or p.suffix not in ('.json', '.pending'):
            raise ValueError('Unexpected journal file')
        if p.suffix == '.pending':
            value = _record(p)  # A partial record always blocks further inference.
            if not repair:
                raise ValueError('Uncommitted record. Resume before audit.')
            target = p.with_suffix('.json')
            if not target.exists():
                os.link(p, target)
            elif _record(target) != value:
                raise ValueError('Conflicting pending record')
            p.unlink()
    return {p.name: _record(p) for p in sorted(folder.glob('*.json'))}


def _same(actual, expected, message):
    if study._bytes(actual) != study._bytes(expected):
        raise ValueError(message)


def _rounds(plan):
    """Retry infrastructure failures near their peers and rotate between blocks.

    Use only reservation counts and infrastructure status. The order never
    depends on scores. A long outage cannot use up all six attempts for one
    slot before the next block is sampled.
    """
    size = plan.get('retry_block_tasks', len(plan['slots']))
    attempts = plan['max_attempts']
    rounds = plan.get('attempts_per_block', attempts)
    if any(type(n) is not int or n <= 0 for n in (size, attempts, rounds)):
        raise ValueError('Invalid retry schedule')
    tasks = dict.fromkeys(s['task'] for s in plan['slots'])
    groups = {task: i // size for i, task in enumerate(tasks)}
    blocks = [[] for _ in range(1 + max(groups.values()))]
    for s in plan['slots']:
        blocks[groups[s['task']]].append(s)
    for start in range(0, attempts, rounds):
        for block in blocks:
            for count in range(start, min(attempts, start + rounds)):
                for slot in block:
                    yield count, slot


class Journal:
    def __init__(self, root: Path, plan, inv, *, repair=False):
        self.root, self.plan, self.inv = root, plan, inv
        self.slots = {s['key']: s for s in plan['slots']}
        if (len(self.slots) != len(plan['slots']) or not self.slots or
                any(_name(s, 1) != s['key'] + '.01.json' for s in self.slots.values())):
            raise ValueError('Invalid or duplicate slot')
        self.rows = []
        self.accepted = {}
        self.attempts = Counter()
        self._schedule = _rounds(plan)
        self._next = None
        self.grades = {}
        self.grader_calls = []
        self.judges = {}
        self.judge_counts = Counter()
        self.previous = plan['id']
        reservations, attempts, grades, judges, starts = [_read_all(root / f, repair=repair) for f in FOLDERS]
        for i, (path, reservation) in enumerate(sorted(reservations.items(), key=lambda x: x[1]['seq']), 1):
            slot = self.slots.get(reservation['key'])
            if not slot or slot['key'] in self.accepted:
                raise ValueError('Unplanned or duplicate scored slot')
            _same(slot, self.next_slot(), 'Reservation differs from frozen order')
            number = self.attempts[slot['key']] + 1
            if path != _name(slot, number) or number > self.plan['max_attempts']:
                raise ValueError('Invalid reservation number')
            expected = self._reservation(slot, i, number, reservation['utc'])
            _same(reservation, expected, 'Invalid reservation chain')
            row = attempts.pop(path, None)
            if row is None:
                if i != len(reservations) or slot['key'] + '.json' in grades:
                    raise ValueError('Missing historical submission')
                if not repair:
                    raise ValueError('Missing submission. Resume to record interruption.')
                row = self._write_attempt(reservation, dict(interrupted=True))
            self._accept(reservation, row)
        if attempts:
            raise ValueError('Attempt without a reservation')
        wanted = self.requests()
        for filename, start in sorted(starts.items()):
            key = start['request']
            if key not in wanted or filename != self._judge_name(key):
                raise ValueError('Unexpected judge request')
            expected = self._start_judge(key, wanted[key], start['started'])
            _same(start, expected, 'Judge reservation mismatch')
            record = judges.pop(filename, None)
            if record is None:
                if (f"{key}.{start['attempt'] + 1:02}.json" in starts or any(
                        g.get('result', {}).get('judge') and g['key'] in self.accepted
                        and trial.judge_sha(self.inv, self.accepted[g['key']]) == key for g in grades.values())):
                    raise ValueError('Missing historical judge response')
                if not repair:
                    raise ValueError('Missing judge response. Resume to record interruption.')
                record = self._write_judge(start, dict(interrupted=True))
            _same(record['reservation'], start['id'], 'Wrong judge reservation')
            _same(record['request'], key, 'Wrong judge request')
            self._accept_judge(wanted[key], record)
        if judges:
            raise ValueError('Judge response without reservation')
        for name, grade in grades.items():
            slot = grade['key']
            if slot not in self.accepted or name != slot + '.json':
                raise ValueError('Grade does not match plan')
            row = self.accepted[slot]
            _same(grade, self._score(row, grade['result']), 'Score bound to a different submission')
            trial.validate_grade(self.inv, row, grade['result'], self.judges)
            self.grades[slot] = grade

    def _reservation(self, slot, seq, number, utc):
        return study._seal(dict(**slot, plan=self.plan['id'], seq=seq, attempt=number,
                                previous=self.previous, utc=utc))

    def _write_attempt(self, reservation, result):
        fields = {k: v for k, v in reservation.items() if k not in ('id', 'previous')}
        row = study._seal(dict(**fields, reservation=reservation['id'], **result))
        study._write(self.root / 'attempts' / _name(row, row['attempt']), row)
        return row

    def _accept(self, reservation, row):
        _same(row.get('allow_offline'), reservation.get('allow_offline'), 'Unplanned offline policy')
        for k in ('plan', 'seq', 'key', 'suite', 'task', 'product', 'attempt', 'utc'):
            _same(row[k], reservation[k], 'Incorrect attempt metadata')
        if row['reservation'] != reservation['id']:
            raise ValueError('Submission does not match reservation')
        if 'interrupted' in row and (row['interrupted'] is not True or set(row) != (
                set(reservation) - {'previous'} | {'reservation', 'interrupted'})):
            raise ValueError('Invalid interruption record')
        status, reason = trial.classify(row)
        if status != 'infra':
            self.accepted[row['key']] = row
        self.attempts[row['key']] += 1
        self.previous = row['id']
        self.rows.append(row)
        return status, reason

    def next_slot(self):
        while True:
            if self._next is None:
                self._next = next(self._schedule, None)
                if self._next is None:
                    return None
            count, slot = self._next
            key = slot['key']
            if key not in self.accepted and self.attempts[key] == count:
                return slot
            self._next = None

    def sample(self, slot, token):
        _same(slot, self.next_slot(), 'Out-of-order capture')
        n = self.attempts[slot['key']] + 1
        reservation = self._reservation(slot, len(self.rows) + 1, n, now())
        study._write(self.root / 'reservations' / _name(slot, n), reservation)
        result = trial.capture(self.inv, slot, token)
        row = self._write_attempt(reservation, result)
        status, reason = self._accept(reservation, row)
        return row, status, reason

    def requests(self):
        pending = {}
        for row in self.accepted.values():
            if row['suite'] in JUDGED and trial.classify(row)[0] == 'score':
                fingerprint = trial.judge_sha(self.inv, row)
                pending[fingerprint] = row
        return dict(sorted(pending.items()))

    def _judge_name(self, key):
        return f'{key}.{self.judge_counts[key] + 1:02}.json'

    def _accept_judge(self, row, item):
        key = item['request']
        number = self.judge_counts[key] + 1
        if (item['plan'] != self.plan['id'] or item['suite'] != row['suite'] or type(item['attempt']) is not int
                or item['attempt'] != number or trial.judge_sha(self.inv, row) != key
                or key in self.judges or number > JUDGE['attempts']):
            raise ValueError('Invalid judge attempt')
        trial.judge_check(item)
        self.grader_calls.append(item)
        self.judge_counts[key] += 1
        if not item.get('interrupted') and not item['failure']:
            self.judges[key] = item

    def _start_judge(self, key, row, started):
        return study._seal(dict(plan=self.plan['id'], suite=row['suite'], request=key,
                                attempt=self.judge_counts[key] + 1, started=started))

    def _write_judge(self, start, result):
        fields = {k: start[k] for k in ('request', 'attempt', 'plan', 'suite')}
        item = study._seal(dict(**fields, reservation=start['id'], **result))
        study._write(self.root / 'judges' / self._judge_name(start['request']), item)
        return item

    def judge(self, key, row, token):
        if key not in self.requests() or row != self.accepted.get(row['key']):
            raise ValueError('Unplanned judge request')
        if key in self.judges or self.judge_counts[key] >= JUDGE['attempts']:
            raise ValueError('Grading already concluded')
        request = trial.judge_input(self.inv, self.inv.rows[row['task']], row['reply'])
        if study._digest(request) != key:
            raise ValueError('Judge input mismatch')
        start = self._start_judge(key, row, now())
        study._write(self.root / 'judge-starts' / self._judge_name(key), start)
        result = trial.call_judge(row['suite'], request, token)
        item = self._write_judge(start, result)
        self._accept_judge(row, item)
        return item

    def _score(self, row, result):
        return study._seal(dict(plan=self.plan['id'], submission=row['id'], key=row['key'], result=result))

    def score(self, row):
        _same(row, self.accepted.get(row['key']), 'Attempt is not the accepted submission')
        if row['key'] in self.grades:
            raise ValueError('Already graded')
        result = trial.grade(self.inv, row, self.judges)
        trial.validate_grade(self.inv, row, result, self.judges)
        grade = self._score(row, result)
        study._write(self.root / 'scores' / (row['key'] + '.json'), grade)
        self.grades[row['key']] = grade
        return result

    def verify(self, *, replay=False):
        for key, grade in self.grades.items():
            row = self.accepted[key]
            if row['suite'] in ('terminal', 'lcb') and not replay:
                continue
            replayed = trial.grade(self.inv, row, self.judges)
            _same(trial.comparable(grade['result']), trial.comparable(replayed), 'Verdict changed for ' + key)
        return study._seal(dict(plan=self.plan['id'], complete=len(self.grades) == len(self.slots),
                                replay=replay, chain=self.previous, attempts=len(self.rows),
                                grades={k: d['id'] for k, d in self.grades.items()},
                                judges=sorted(j['id'] for j in self.grader_calls)))
