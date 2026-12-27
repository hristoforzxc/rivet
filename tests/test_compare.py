from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from bench import metrics
from tools import compare, paired


def seal(path, **data):
    data['id'] = paired._digest(data)
    path.write_text(json.dumps(data), encoding='utf-8')
    return data


def study(root, after=False, *, partial=False, reverse=False, sources=None, **changes):
    (root / 'attempts').mkdir(parents=True)
    (root / 'scores').mkdir()
    files = {'bench/study.py': b'fixed', 'rivet/agent.py': b'new' if after else b'old', **(sources or {})}
    hashes = {}
    for name, content in files.items():
        path = root / 'frozen' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        hashes[name] = hashlib.sha256(content).hexdigest()

    cases = [('workshop-cards', 1), ('workshop-cards', 2), ('mbpp-10', 1)]
    slots = [dict(task=t, suite=t.split('-')[0], repeat=r, product=p, key=f'{t}-{r}-{p}')
             for t, r in cases for p in paired.PRODUCTS]
    if reverse:
        slots.reverse()
    fields = dict(kind='calibration', schema=2, created='later' if after else 'earlier', rivet='0.2' if after else '0.1',
                  model='test', provider='offline', jobs=1, platform='win32', python='3.12', python_sha256='a' * 64,
                  store=False, stream=True, sent_effort=None, observed_effort_required='medium', score_hash_seed=42,
                  calls=10, seconds=240, output=8192, score_seconds=10, timing='process', source=hashes, slots=slots,
                  peers={'opencode': {'version': '2', 'sha256': 'b' * 64}, 'freehand': {'version': '1'}},
                  tasks={t: paired._digest(t) for t, _ in cases})
    fields.update(changes)
    plan = seal(root / 'plan.json', **fields)
    outcomes = ({'rivet': ('budget', 'pass', 'fail'), 'opencode': ('pass', 'pass', 'client'),
                 'freehand': ('fail', 'pass', 'pass')},
                {'rivet': ('pass', 'fail', 'pass'), 'opencode': ('budget', 'pass', 'fail'),
                 'freehand': ('pass', 'pass', 'pass')})[after]
    rows = []
    for slot in slots[:-1] if partial else slots:
        p, key = slot['product'], slot['key']
        i = cases.index((slot['task'], slot['repeat']))
        statuses = ['infra'] if after and i == 0 and p == 'rivet' else []
        statuses.append(outcomes[p][i])
        for number, status in enumerate(statuses, 1):
            name = f'{key}.{number:05d}.json'
            event = dict(attempts=[{'http': 200}], model=plan['model'], sent_effort=None, effort='medium',
                         max_output_tokens=plan['output'], failure=None, usage=dict(input_tokens=5, output_tokens=2))
            calls = 2 if status == 'infra' else 1
            api = dict(calls=calls, input=5 * calls, output=2 * calls, events=[event] * calls, failure=None, reason='')
            detail = {'budget': 'budget', 'client': 'missing_evidence'}.get(status, '')
            reason = {'fail': 'AssertionError', 'infra': 'snapshot_io', 'budget': 'call_limit'}.get(status, detail)
            elapsed = 60 if status == 'infra' else (2, 4, 8)[i] + after
            row = seal(root / 'attempts' / name, key=key, attempt=number, plan=plan['id'], elapsed=elapsed, api=api,
                       client=dict(code=0, final=True, timeout=False, detail=detail), files={'solution.py': 'PRIVATE'},
                       snapshot_error='snapshot_io' if status == 'infra' else '')
            seal(root / 'scores' / name, submission=row['id'], status=status, reason=reason)
            rows.append(dict(row, status=status, reason=reason))
    summary = metrics.summarize(plan, rows)
    (root / 'summary.json').write_text(json.dumps(summary), encoding='utf-8')
    seal(root / 'audit.json', plan=plan['id'], summary=paired._digest(summary), valid=summary['valid'], attempts=len(rows))
    return plan


class CompareTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1])
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.before, self.after = self.base / 'before', self.base / 'after'
        self.old = study(self.before)
        self.new = study(self.after, True)

    def cli(self, before=None, after=None, out=None, *, ok=True):
        args = [str(before or self.before), str(after or self.after)]
        if out:
            args += ['--out', str(out)]
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = compare.main(args)
        self.assertEqual(code, 0 if ok else 1, stderr.getvalue())
        self.assertEqual(bool(stderr.getvalue()), not ok)
        if not ok:
            self.assertEqual(stdout.getvalue(), '')
        return stdout.getvalue() if ok else stderr.getvalue()

    def test_transitions_by_repeat_and_suite_medians_exclude_infra_but_costs_include_it(self):
        report = self.cli()
        for text in (self.old['id'], self.new['id'], '0.1', '0.2',
                     '| workshop | Rivet | 1/2 → 1/2 | 1 | 1 | 0 | 3,00 → 4,00 |',
                     '| workshop | OpenCode | 2/2 → 1/2 | 0 | 1 | 1 |',
                     '| workshop | FreeHand | 1/2 → 2/2 | 1 | 0 | 1 |',
                     '| mbpp | Rivet | 0/1 → 1/1 | 1 | 0 | 0 | 8,00 → 9,00 |',
                     '| mbpp | OpenCode | 0/1 → 0/1 | 0 | 0 | 1 |',
                     '| Rivet | 3 → 4 | 3 → 5 | 15 → 25 | 6 → 10 | 14,00 → 77,00 |',
                     '`workshop-cards#1` (budget → pass)', '`workshop-cards#2` (pass → fail)',
                     '`mbpp-10#1` (fail → pass)'):
            self.assertIn(text, report)
        self.assertNotIn('PRIVATE', report)
        self.assertNotIn('2/3', report)

    def test_drift_in_audited_plans_including_types_paths_and_unknown_inputs(self):
        changes = [dict(jobs=2), dict(seconds=250), dict(output=4096), dict(calls=9), dict(platform='linux'),
                   dict(python_sha256='e' * 64), dict(provider='other'), dict(score_hash_seed=13), dict(store=0),
                   dict(peers={**self.old['peers'], 'opencode': {'version': '2', 'sha256': 'c' * 64}}),
                   dict(tasks={**self.old['tasks'], 'mbpp-10': 'd' * 64}), dict(reverse=True), dict(extra=False),
                   dict(sources={'bench/study.py': b'changed'}), dict(sources={'rivet/extra.py': b'new'})]
        for i, change in enumerate(changes):
            with self.subTest(change=change):
                root = self.base / str(i)
                study(root, True, **change)
                self.assertTrue(paired.verify(root)[0]['complete'])
                self.cli(after=root, ok=False)

    def test_same_id_pilot_and_audited_partial_are_refused(self):
        copy = self.base / 'copy'
        self.assertEqual(study(copy)['id'], self.old['id'])
        self.cli(after=copy, ok=False)
        a, b = self.base / 'a', self.base / 'b'
        study(a, kind='pilot')
        study(b, True, kind='pilot')
        self.cli(a, b, ok=False)
        cut = self.base / 'cut'
        study(cut, True, partial=True)
        self.assertFalse(paired.verify(cut)[0]['complete'])
        self.cli(after=cut, ok=False)
        self.cli(before=cut, ok=False)

    def test_full_requires_every_suite_and_cannot_be_mixed_with_calibration(self):
        a, b = self.base / 'full-a', self.base / 'full-b'
        study(a, kind='full')
        study(b, True, kind='full')
        self.cli(a, b, ok=False)
        # Scale only the expected inventory; use real audit, pair and source checks.
        sizes = {'workshop': (1, 2), 'mbpp': (1, 1)}
        with patch.dict(metrics._FULL, sizes, clear=True), patch.dict(paired.FULL, sizes, clear=True):
            a, b, c = self.base / 'a', self.base / 'b', self.base / 'c'
            study(a, kind='full')
            study(b, True, kind='full')
            study(c, True)
            self.assertIn('# Полный план', self.cli(a, b))
            self.assertIn('kind', self.cli(a, c, ok=False))

    def test_missing_pair_audit_or_changed_frozen_bytes_stop_export(self):
        out = self.base / 'new.md'
        for path in (self.before / 'frozen/rivet/agent.py', self.after / 'frozen/bench/study.py',
                     self.after / 'audit.json', next((self.before / 'scores').iterdir())):
            with self.subTest(path=path):
                original = path.read_bytes()
                if path.suffix == '.py':
                    path.write_bytes(b'changed')
                else:
                    path.unlink()
                self.cli(out=out, ok=False)
                self.assertFalse(out.exists())
                path.write_bytes(original)

    def test_exclusive_output_only_outside_both_studies(self):
        out = self.base / 'result.md'
        report = self.cli(out=out)
        self.assertEqual(out.read_text(encoding='utf-8'), report)
        out.write_bytes(b'keep')
        self.cli(out=out, ok=False)
        self.assertEqual(out.read_bytes(), b'keep')
        for root in self.before, self.after:
            for parent in [root, root / 'attempts', root / 'scores' / '..']:
                self.cli(out=parent / 'new.md', ok=False)
                self.assertFalse((parent / 'new.md').exists())
            if sys.platform == 'win32':
                self.cli(out=Path('\\\\?\\' + str(root)) / 'new.md', ok=False)
                self.assertFalse((root / 'new.md').exists())
