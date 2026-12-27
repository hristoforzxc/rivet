"""Round-trip an artificial journal in a temporary folder. No network or datasets."""

from datetime import datetime, timedelta, timezone
from hashlib import sha256
import itertools
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from bench import panel, panel_plan, panel_trial, study
from bench.panel_journal import Journal
from bench.questions import Question, Questions
from tests.test_panel import judge_result, response
from tools import panel_data as data, panel_export, panel_stats as stats


def _fixture():
    rows = {s: [Question(s, f'{s}-{i}', 'test', f'Private question {i}', 'B',
                         image=b'chart' if s == 'charxiv' else None, raw_question=f'Private question {i}')
                for i in range(n)] for s, n in dict(bbeh=23, mmlu=14, aime=12, charxiv=8, aa=12,
                                                    ifeval=18, lcb=6, terminal=4).items()}
    clients = {n: dict(version='0.0.0') for n in data.CLIENTS}
    for n in ('pi', 'deepseek'):
        clients[n].update(bundle_sha256='a'*64, entry_sha256='b'*64, runtime_sha256='c'*64)
    clients['opencode'].update(sha256='d'*64)
    clients['freehand'].update(sha256='e'*64, source_sha256='f'*64)
    questions = Questions.__new__(Questions)
    questions.aa_grader = '{question} {target} {predicted_answer}'
    questions.chart = SimpleNamespace(REASONING_GRADING_PREFIX='',
                                      REASONING_GRADING_INST={0: '<|question|><|ground_truth|><|response|>'})
    for i, q in enumerate(rows['charxiv']):
        rows['charxiv'][i] = Question(q.suite, q.id, '0', q.prompt, 'B', image=q.image, raw_question=q.raw_question)
    coding = [dict(id=q.id, prompt_sha256=q.fingerprint()['text_sha256'], public=1, private=3) for q in rows['lcb']]
    inv = panel_plan.Inventory.__new__(panel_plan.Inventory)
    inv.rows = {q.id: q for group in rows.values() for q in group}
    inv.groups = rows
    inv.questions = questions
    inv.count = 6
    inv.seed = 'offline-test'
    inv.inputs = dict(coding=dict(manifest=coding))
    with patch.object(panel_plan, 'version', return_value='0'), patch.object(panel_plan, 'sources', return_value={}):
        plan = inv.protocol()
    plan.update(clients=clients, created='2020-01-01T00:00:00+00:00')
    return study._seal(plan), inv


def _test_score(inv, row, judges):
    if row['suite'] in ('aa', 'charxiv'):
        return _grade(inv, row, judges)
    if row['suite'] == 'terminal':
        return dict(passed=True, points=1, reward=1.0, tests=3, tests_passed=3, tests_skipped=0, seconds=.25,
                    artifacts_sha256=panel_trial.terminal.artifact_digest({}), ctrf_sha256='b'*64, log_sha256='c'*64)
    if row['suite'] == 'lcb':
        return dict(passed=False, points=0, reason='wrong_answer', elapsed=1, tests=4, evaluated=3)
    if row['suite'] == 'ifeval':
        return dict(passed=False, points=0, checks=[True, False])
    return dict(passed=True, points=1)


_grade = panel_trial.grade


def _fill(journal):
    tick = itertools.count()

    def clock():
        return (datetime(2020, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=3*next(tick))).isoformat()

    def capture(inv, slot, token):
        result = response('not for export', failure=not journal.rows)
        if slot['suite'] in ('terminal', 'lcb'):
            result.update(reply='', files={'solution.py': 'private source'} if slot['suite'] == 'lcb' else {})
        if slot['suite'] == 'charxiv':
            result.update(images=1)
        return result

    def judge(suite, body, token):
        if not journal.grader_calls:
            return judge_result(None)
        if suite == 'aa':
            return judge_result('B')
        return dict(judge_result(), verdict=1, reply='{"extract_answer":"value","score":1}')

    with (patch('bench.panel_journal.now', side_effect=clock), patch.object(panel_trial, 'capture', capture),
          patch.object(panel_trial, 'call_judge', judge)):
        for _ in range(41):
            journal.sample(journal.next_slot(), 'unit')
        while req := next(panel._unjudged(journal), None):
            journal.judge(*req, 'unit')
        for row in journal.accepted.values():
            journal.score(row)


class PublicPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for name in panel_plan.FOLDERS:
            (root / name).mkdir()
        plan, inv = _fixture()
        journal = Journal(root, plan, inv)
        cls.export = root/'offline'
        with patch.object(panel_trial, 'grade', _test_score):
            _fill(journal)
            audit = journal.verify(replay=True)
            cls.manifest = panel_export.publish(journal, audit, cls.export)
        cls.data = data.read_panel(cls.export)

    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for p in self.export.iterdir():
            (self.path/p.name).write_bytes(p.read_bytes())

    def alter(self, name, edit, rehash=True):
        path = self.path/name
        items = [json.loads(line) for line in path.read_bytes().splitlines()]
        edit(items)
        if name.endswith('.json') or name == 'scores.jsonl':
            for row in items:
                row.pop('id')
                row['id'] = data.digest(row)
        path.write_bytes(panel_export._lines(items))
        if rehash and name != 'manifest.json':
            def rehash_manifest(rows):
                rows[0]['files'][name] = sha256(path.read_bytes()).hexdigest()
            self.alter('manifest.json', rehash_manifest)

    def test_read_and_redact(self):
        panel = data.read_panel(self.path, expected=self.manifest['id'])
        self.assertEqual(panel.status['attempts'], 41)
        self.assertEqual(panel.status['accepted'], 40)
        self.assertEqual(panel.status['matched_tasks'], 8)
        self.assertEqual(len(panel.calls), 3)
        self.assertEqual(panel.matched('lcb'), ['lcb-0'])
        for path in self.path.iterdir():
            for secret in (b'not for export', b'private source', b'Private question', b'extract_answer'):
                self.assertNotIn(secret, path.read_bytes())
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            data.read_panel(self.path, complete=True)
        with self.assertRaisesRegex(ValueError, 'Unexpected manifest'):
            data.read_panel(self.path, expected='0'*64)

    def test_tamper_even_with_updated_checksums(self):
        cases = [
            ('trials.jsonl', lambda a: a[0].update(attempt=2), 'sequence'),
            ('trials.jsonl', lambda a: a[1].update(reservation='f'*64), 'chain'),
            ('trials.jsonl', lambda a: a[0]['usage'].update(cached=21), 'call or token'),
            ('trials.jsonl', lambda a: a[1].update(reply='private'), 'field'),
            ('trials.jsonl', lambda a: a[0]['usage'].update(quarter_micro_usd=1), 'charge'),
            ('trials.jsonl', lambda a: a[0].update(seconds=4), 'Overlapping'),
            ('trials.jsonl', lambda a: a.pop(0), 'sequence'),
            ('judges.jsonl', lambda a: a[0].update(attempt=5), 'judge attempt'),
            ('judges.jsonl', lambda a: a.pop(), 'verdict'),
            ('judges.jsonl', lambda a: a[1].update(reservation='e'*64), 'reservation'),
            ('scores.jsonl', lambda a: a[0].update(submission='b'*64), 'Grade is'),
            ('scores.jsonl', lambda a: a[0]['result'].update(grade='D'), 'blind grade'),
            ('scores.jsonl', lambda a: a.pop(), 'Audit'),
            ('manifest.json', lambda a: a[0]['status'].update(complete=True), 'Totals')]
        for name, edit, error in cases:
            with self.subTest(name=name, error=error):
                for p in self.export.iterdir():
                    (self.path/p.name).write_bytes(p.read_bytes())
                self.alter(name, edit)
                with self.assertRaisesRegex(ValueError, error):
                    data.read_panel(self.path)

    def test_fail_closed_on_unexpected_files_or_bad_serialization(self):
        extra = self.path/'private.json'
        extra.touch()
        with self.assertRaisesRegex(ValueError, 'contents'):
            data.read_panel(self.path)
        extra.unlink()
        meta = self.path/'manifest.json'
        meta.write_bytes(b'{"schema":1,' + meta.read_bytes()[1:])
        with self.assertRaisesRegex(ValueError, 'repeated'):
            data.read_panel(self.path)

    def test_each_evaluator_requires_its_own_evidence(self):
        for prefix, change, message in [('lcb', dict(tests=3), 'test counts'),
                                        ('ifeval', dict(checks=[True, True]), 'instruction'),
                                        ('terminal', dict(tests_passed=2), 'Terminal-Bench'),
                                        ('charxiv', dict(judge='a'*64), 'blind verdict')]:
            with self.subTest(prefix=prefix):
                def edit(rows):
                    next(r for r in rows if r['key'].startswith(prefix))['result'].update(change)
                self.alter('scores.jsonl', edit)
                with self.assertRaisesRegex(ValueError, message):
                    data.read_panel(self.path)
                (self.path/'scores.jsonl').write_bytes((self.export/'scores.jsonl').read_bytes())

    def test_an_unmatched_slot_removes_the_whole_task_not_its_score(self):
        from dataclasses import replace
        p = self.data
        keep = {k: v for k, v in p.grades.items() if k != 'bbeh-0.pi'}
        changed = replace(p, grades=keep, status=dict(p.status, matched_tasks=7))
        report = stats.report(changed)
        self.assertFalse(report['matched']['bbeh'])
        for client in report['products'].values():
            self.assertIsNone(client['primary'])
            self.assertEqual(client['matched']['runs'], 7)
        self.assertIsNone(report['paired']['freehand']['p'])

    def test_signed_index_is_separate_and_retries_are_counted_once(self):
        report = stats.report(self.data)
        self.assertIn('Incomplete', stats.table(self.data, report))
        for client in report['products'].values():
            self.assertEqual(client['suites']['aa']['score'], -100)
            self.assertEqual(client['binary_passed'], 5)
            self.assertAlmostEqual(client['primary'], 100*5/7)
            self.assertEqual(client['matched']['runs'], 8)
            self.assertAlmostEqual(client['matched']['mean_usd'], (20*20-19*8+80*4)/4e6)
        self.assertEqual(sum(s['infra'] for s in report['products'].values()), 1)
        self.assertEqual(report['paired']['freehand']['holm_p'], 1)
        self.assertEqual(report['judge']['runs'], 3)


class PairedTests(unittest.TestCase):
    def test_sign_flip_matches_full_enumeration(self):
        for groups in ([[0], [0, 0]], [[1, 1], [1, -1, 0]], [[1, 0, -1], [1, 1], [1, 0, 0, 0]],
                       [[-1, 1, 2, 0, -2, -2]], [[-1]*5], [[1], [-1, -1, 0, -1]]):
            with self.subTest(groups=groups):
                scale = math.lcm(*map(len, groups))
                weights = [x * scale // len(g) for g in groups for x in g]
                scores = [sum(row) for row in itertools.product(*[(w, -w) for w in weights])]
                exact = sum(abs(s) >= abs(sum(weights)) for s in scores) / len(scores)
                self.assertEqual(stats.sign_flip(groups), exact)

    def test_average_is_not_pooled_and_interval_is_deterministic(self):
        groups = [[1]*4, [-1]*11 + [0]]
        result = stats.paired(groups, uncertainty=True)
        self.assertEqual((result['wins'], result['losses'], result['ties']), (4, 11, 1))
        self.assertAlmostEqual(result['delta_points'], 100/24)
        self.assertEqual(result, stats.paired(groups, uncertainty=True))
        self.assertEqual(result['interval95'][0], 0)
        self.assertIsNone(stats.paired([[1], [-1, 1]], uncertainty=True)['interval95'])
        self.assertIsNone(stats.paired([[0]*5], uncertainty=True)['interval95'])
        self.assertIsNone(stats.paired([[]])['p'])


if __name__ == '__main__':
    unittest.main()
