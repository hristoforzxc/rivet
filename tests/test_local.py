"""Exercise workshop checks in fresh interpreters, with no bench imports in the work tree."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from textwrap import dedent
import unittest

from bench.local import tasks


# Independent solutions. Only these files replace or extend the public starters.
SOLUTIONS = {
    "workshop-picking": {
        "lots.py": '''
            def take(lots, sku, units, today):
                eligible = sorted((date, name, qty) for name, (item, date, qty) in lots.items()
                                  if item == sku and date >= today and qty)
                if sum(qty for _, _, qty in eligible) < units:
                    return None
                picked = []
                for date, name, qty in eligible:
                    n = min(qty, units)
                    lots[name] = (sku, date, qty - n)
                    picked.append((name, n))
                    units -= n
                    if not units:
                        break
                return picked
        ''',
        "packing.py": '''
            from collections import Counter
            from lots import take

            def pack(lots, orders):
                stock = lots.copy()
                seen, results = {}, {}
                for ticket, day, lines in orders:
                    demand = Counter()
                    for sku, qty in lines:
                        demand[sku] += qty
                    signature = day, demand
                    if ticket in seen:
                        if signature != seen[ticket]:
                            raise ValueError(ticket)
                        continue
                    seen[ticket] = signature
                    trial = stock.copy()
                    picks = []
                    for sku in sorted(demand):
                        rows = take(trial, sku, demand[sku], day)
                        if rows is None:
                            results[ticket] = None
                            break
                        picks.extend(rows)
                    else:
                        results[ticket] = picks
                        stock = trial
                return results, stock
        ''',
    },
    "workshop-grants": {
        "funding.py": '''
            from fractions import Fraction
            from itertools import groupby

            def allocate(budget, bids):
                paid = {b.code: 0 for b in bids}
                if budget < 0 or len(paid) != len(bids):
                    raise ValueError
                if any(b.weight <= 0 or b.cap < 0 or b.tier < 0 for b in bids):
                    raise ValueError
                key = lambda b: b.tier
                for _, group in groupby(sorted(bids, key=key), key):
                    active = list(group)
                    pool = min(budget, sum(b.cap for b in active))
                    budget -= pool
                    while active:
                        rate = Fraction(pool, sum(b.weight for b in active))
                        caps = [b for b in active if b.cap <= rate * b.weight]
                        if not caps:
                            break
                        for b in caps:
                            paid[b.code] = b.cap
                            pool -= b.cap
                            active.remove(b)
                    order = []
                    for b in active:
                        share = rate * b.weight
                        paid[b.code] = int(share)
                        pool -= int(share)
                        order.append((int(share) - share, b.code))
                    for _, code in sorted(order)[:pool]:
                        paid[code] += 1
                return paid, budget
        ''',
    },
    "workshop-rollout": {
        "manifest.py": '''
            def pending(graph, targets, installed):
                result, stack = set(), set()
                def visit(node):
                    if node in installed or node in result:
                        return
                    if node in stack or node not in graph:
                        raise ValueError(node)
                    stack.add(node)
                    for dep in graph[node]:
                        visit(dep)
                    stack.remove(node)
                    result.add(node)
                for target in targets:
                    visit(target)
                return result
        ''',
        "rollout.py": '''
            from manifest import pending

            def batches(graph, locks, targets, installed, width):
                if width < 1:
                    raise ValueError
                left = pending(graph, targets, installed)
                result = []
                while left:
                    used = set()
                    wave = []
                    for node in sorted(left):
                        if left.intersection(graph[node]):
                            continue
                        needed = locks.get(node, set())
                        if used.isdisjoint(needed):
                            wave.append(node)
                            used.update(needed)
                        if len(wave) == width:
                            break
                    result.append(wave)
                    left.difference_update(wave)
                return result
        ''',
    },
    "workshop-feed": {
        "feed_reader.py": r'''
            def decode(chunks):
                escapes = {'n': '\n', 'r': '\r', '\\': '\\', '|': '|'}
                line = 1
                row, field = [], []
                escaped = cr = False
                for chunk in chunks:
                    for c in chunk:
                        if cr and c != '\n':
                            raise ValueError(line)
                        if escaped:
                            if c not in escapes:
                                raise ValueError(line)
                            field.append(escapes[c])
                            escaped = False
                        elif c == '\\':
                            escaped = True
                        elif c == '\r':
                            cr = True
                        elif c in '|\n':
                            row.append(''.join(field))
                            field = []
                            if c == '\n':
                                yield row
                                line += 1
                                row, cr = [], False
                        else:
                            field.append(c)
                if cr or escaped:
                    raise ValueError(line)
                if row or field:
                    yield row + [''.join(field)]
        ''',
    },
    "workshop-sla": {
        "rota.py": '''
            from datetime import datetime, time, timedelta

            def windows(day, weekly, overrides):
                midnight = datetime.combine(day, time())
                spans = overrides.get(day, weekly.get(day.weekday(), []))
                result = []
                for start, stop in sorted(spans):
                    if stop <= start:
                        stop += 1440
                    a, b = midnight + timedelta(minutes=start), midnight + timedelta(minutes=stop)
                    if result and result[-1][1] >= a:
                        prev, end = result.pop()
                        a, b = prev, max(end, b)
                    result.append((a, b))
                return result
        ''',
        "service.py": '''
            from collections import defaultdict
            from datetime import timedelta
            from rota import windows

            def deadline(opened, minutes, weekly, overrides, pauses, until):
                if minutes < 0:
                    raise ValueError
                if minutes == 0:
                    return opened
                events = defaultdict(lambda: [0, 0])
                def add(a, b, column):
                    a, b = max(opened, a), min(until, b)
                    if a < b:
                        events[a][column] += 1
                        events[b][column] -= 1
                day = opened.date() - timedelta(days=1)
                while day <= until.date():
                    for a, b in windows(day, weekly, overrides):
                        add(a, b, 0)
                    day += timedelta(days=1)
                for a, b in pauses:
                    add(a, b, 1)
                previous = opened
                active = paused = 0
                for when, (shift, pause) in sorted(events.items()):
                    if active and not paused:
                        span = (when - previous) // timedelta(minutes=1)
                        if span >= minutes:
                            return previous + timedelta(minutes=minutes)
                        minutes -= span
                    active += shift
                    paused += pause
                    previous = when
                return None
        ''',
    },
    "workshop-interchange": {
        "journey.py": '''
            def best(rides, origin, destination, earliest, change, limit):
                if origin == destination:
                    return earliest, ()
                candidates = []
                previous = {origin: [(earliest, ())]}
                for count in range(1, limit + 1):
                    current = {}
                    wait = change if count > 1 else 0
                    for r in rides:
                        paths = [path for at, path in previous.get(r.origin, ())
                                 if at + wait <= r.leaves]
                        if paths:
                            codes = min(paths) + (r.code,)
                            current.setdefault(r.destination, []).append((r.arrives, codes))
                            if r.destination == destination:
                                candidates.append((r.arrives, count, codes))
                    previous = current
                if not candidates:
                    return None
                arrival, _, path = min(candidates)
                return arrival, path
        ''',
    },
    "workshop-reconcile": {
        "pointer.py": '''
            def child(path, key):
                return path + '/' + key.replace('~', '~0').replace('/', '~1')
        ''',
        "merge.py": '''
            from copy import deepcopy
            from json import dumps
            from pointer import child

            def reconcile(base, local, remote):
                absent = object()
                conflicts = []
                def same(a, b):
                    if a is absent or b is absent:
                        return a is b
                    return dumps(a, sort_keys=True) == dumps(b, sort_keys=True)
                def walk(old, ours, theirs, path):
                    if same(ours, theirs) or same(theirs, old):
                        return ours
                    if same(ours, old):
                        return theirs
                    if (isinstance(ours, dict) and isinstance(theirs, dict)
                            and (old is absent or isinstance(old, dict))):
                        prior = {} if old is absent else old
                        result = {}
                        for key in prior.keys() | ours.keys() | theirs.keys():
                            item = walk(prior.get(key, absent), ours.get(key, absent),
                                        theirs.get(key, absent), child(path, key))
                            if item is not absent:
                                result[key] = item
                        return result
                    conflicts.append(path)
                    return ours
                return deepcopy(walk(base, local, remote, '')), sorted(conflicts)
        ''',
    },
    "workshop-buffer": {
        "positions.py": r'''
            import re

            def offset(text, position):
                line, units = position
                if line < 0 or units < 0:
                    raise ValueError
                start = 0
                for number, end in enumerate(re.finditer(r'\r\n|[\r\n]|\Z', text)):
                    if number == line:
                        for index in range(start, end.start()):
                            if units == 0:
                                return index
                            units -= 1 + (ord(text[index]) > 0xffff)
                        if units == 0:
                            return end.start()
                        break
                    start = end.end()
                raise ValueError
        ''',
        "editor.py": '''
            from positions import offset

            def apply(text, edits):
                changes = []
                for i, (start, stop, value) in enumerate(edits):
                    a, b = offset(text, start), offset(text, stop)
                    changes.append((a, b, i, value))
                cursor = 0
                parts = []
                for a, b, i, value in sorted(changes):
                    if b < a or a < cursor:
                        raise ValueError
                    parts.extend((text[cursor:a], value))
                    cursor = b
                return ''.join(parts) + text[cursor:]
        ''',
    },
}


# Each substitution is one plausible regression, applied separately to a passing tree.
MUTATIONS = {
    "workshop-picking": [
        ("lots.py", "date >= today", "date > today"),
        ("packing.py", "trial = stock.copy()", "trial = stock"),
        ("packing.py", "signature = day, demand", "signature = demand"),
    ],
    "workshop-grants": [
        ("funding.py", "key = lambda b: b.tier", "key = lambda b: -b.tier"),
        ("funding.py", "int(share) - share", "share - int(share)"),
        ("funding.py", "Fraction(pool, sum(b.weight for b in active))",
         "pool / sum(b.weight for b in active)"),
    ],
    "workshop-rollout": [
        ("manifest.py", "node in installed or node in result", "node in result"),
        ("rollout.py", "used.isdisjoint(needed)", "True"),
        ("rollout.py", "len(wave) == width", "len(wave) > width"),
    ],
    "workshop-feed": [
        ("feed_reader.py", "for chunk in chunks:", "for chunk in list(chunks):"),
        ("feed_reader.py", "if row or field:", "if field:"),
        ("feed_reader.py", "line += 1", "line += len(row)"),
    ],
    "workshop-sla": [
        ("rota.py", "stop <= start", "stop < start"),
        ("service.py", "opened.date() - timedelta(days=1)", "opened.date()"),
        ("service.py", "if active and not paused:", "if active and paused != 1:"),
    ],
    "workshop-interchange": [
        ("journey.py", "at + wait <= r.leaves", "at + wait < r.leaves"),
        ("journey.py", "count > 1", "count == 2"),
        ("journey.py", "count > 1", "count > 1 and count != 5"),
        ("journey.py", "min(paths)", "max(paths)"),
        ("journey.py", "range(1, limit + 1)", "range(1, limit + 2)"),
    ],
    "workshop-reconcile": [
        ("pointer.py", "replace('~', '~0').replace('/', '~1')",
         "replace('/', '~1').replace('~', '~0')"),
        ("merge.py", "dumps(a, sort_keys=True) == dumps(b, sort_keys=True)", "a == b"),
        ("merge.py", "deepcopy(walk(base, local, remote, ''))", "walk(base, local, remote, '')"),
        ("merge.py", "sorted(conflicts)",
         "sorted(conflicts, key=lambda p: [k.replace('~1', '/').replace('~0', '~') "
         "for k in p.split('/')])"),
        ("merge.py", "sorted(conflicts)", "sorted(conflicts, key=lambda p: p.split('/'))"),
    ],
    "workshop-buffer": [
        ("positions.py", "1 + (ord(text[index]) > 0xffff)", "1"),
        ("editor.py", "a, b, i, value))", "a, b, -i, value))"),
        ("editor.py", "b < a or a < cursor", "b < a or (a < cursor and a != b)"),
    ],
}


def run_checks(task, solution):
    # The scorer supplies a module search path, not the answers or an imported package.
    runner = (
        "import os, sys\n"
        "sys.path.insert(0, os.getcwd())\n"
        "exec(compile(sys.stdin.read(), '<workshop>', 'exec'), {})\n"
    )
    with TemporaryDirectory(dir=Path(__file__).parent) as work:
        for name, source in (task["files"] | solution).items():
            Path(work, name).write_text(dedent(source), encoding="utf-8")
        return subprocess.run(
            [sys.executable, "-I", "-B", "-S", "-X", "utf8", "-c", runner],
            cwd=work, input=task["tests"], capture_output=True, encoding="utf-8", timeout=10,
        )


class WorkshopTests(unittest.TestCase):
    def test_freezable_fresh_cases(self):
        cases = tasks()
        self.assertEqual(len(cases), 8)
        self.assertEqual({t["id"] for t in cases}, SOLUTIONS.keys())
        self.assertEqual(MUTATIONS.keys(), SOLUTIONS.keys())
        self.assertEqual(json.loads(json.dumps(cases)), tasks())
        for case in cases:
            with self.subTest(case=case["id"]):
                self.assertEqual(set(case), {"id", "suite", "prompt", "files", "tests"})
                self.assertEqual(case["suite"], "workshop")
                self.assertRegex(case["id"], r"^workshop-[a-z0-9-]+$")
                self.assertTrue(case["prompt"].strip())
                self.assertTrue(case["files"])
                for name, source in case["files"].items():
                    self.assertRegex(name, r"^[a-z_]+\.py$")
                    compile(source, name, "exec")
        cases[0]["files"].clear()
        self.assertTrue(tasks()[0]["files"])

    def test_starters_do_not_pass(self):
        for task in tasks():
            with self.subTest(case=task["id"]):
                result = run_checks(task, {})
                self.assertNotEqual(result.returncode, 0)
                self.assertRegex(result.stderr, r"AssertionError|ModuleNotFoundError")

    def test_independent_solutions_pass(self):
        for task in tasks():
            with self.subTest(case=task["id"]):
                result = run_checks(task, SOLUTIONS[task["id"]])
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_semantic_mutations_fail(self):
        for task in tasks():
            for name, old, new in MUTATIONS[task["id"]]:
                with self.subTest(case=task["id"], mutant=new):
                    files = SOLUTIONS[task["id"]].copy()
                    self.assertEqual(files[name].count(old), 1)
                    files[name] = files[name].replace(old, new)
                    result = run_checks(task, files)
                    self.assertNotEqual(result.returncode, 0, f"accepted {name}: {new}")
                    self.assertIn("AssertionError", result.stderr, result.stderr)


if __name__ == "__main__":
    unittest.main()
