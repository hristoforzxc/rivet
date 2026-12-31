from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from bench import study
from tools import repair_audit as audit, repair_grade as grade, repair_plan as plan, repair_trial as trial


def seal(record):
    return study._seal({k: v for k, v in record.items() if k != 'id'})


def fixture(size):
    items = {}
    for i in range(size):
        key = f'Python/{i}'
        items[key] = plan.Input(key, f'def add(a, b): return a - b  # {i}',
                                'assert add(3, 4) == 7\nassert add(2, -1) == 1')
    split = dict(id=audit.PLAN, groups={'development': list(items)}, inputs=[t.manifest() for t in items.values()])
    return split, items


def request(folder, programs):
    return study._seal(dict(limit=grade.LIMIT, cases=[dict(key=k, programs=dict(
        original='original', control='control', plus_control='plus', **v)) for k, v in programs.items()]))


def verdict(guest, data):
    grades = {}
    for row in data['cases']:
        for key in row['programs']:
            grades[row['key'] + '.' + key] = ['assertion', 'assertion'] if key == 'original' else ['pass', 'pass']
    return dict(batch=data['id'], python=grade.PYTHON, numpy=grade.NUMPY, grades=grades)


class TrialTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.private = self.root / 'private'
        self.store = self.private / 'development'
        self.output = self.root / 'output'
        self.search_path = self.output / 'development-search.json'
        self.grade_path = self.output / 'development-grades.json'
        self.split, self.items = fixture(17)
        self.engine = dict(id='e' * 64)
        self.enterContext(patch.object(trial, 'locked', return_value=(self.split, self.engine)))
        self.enterContext(patch.object(plan, 'load', return_value=(self.split, self.items)))
        self.batch = self.enterContext(patch.object(grade, 'batch', side_effect=request))
        self.run_linux = self.enterContext(patch.object(grade, 'run', side_effect=verdict))

    def run_stage(self, action):
        return trial.trial(action, 'development', self.root, self.private, self.output,
                           self.root if action == 'grade' else None)

    def test_search_then_grade_then_verify_without_calling_search_again(self):
        result = self.run_stage('search')
        self.assertEqual(result['tasks'], 17)
        self.batch.assert_not_called()
        self.run_linux.assert_not_called()
        self.assertNotIn('def add', self.search_path.read_text())
        self.assertNotIn('assert add', self.search_path.read_text())
        with patch.object(trial, '_solve', side_effect=AssertionError):
            self.assertEqual(self.run_stage('search'), result)
            report = self.run_stage('grade')
            self.assertEqual([len(t.args[1]['cases']) for t in self.run_linux.call_args_list], [16, 1])
            self.assertEqual(report['guided']['both'], 17)
            self.assertEqual(report['simple']['both'], 17)
            self.assertEqual(report['paired']['p'], 1)
            self.assertEqual(self.run_stage('verify'), report)
            self.assertEqual(self.run_stage('grade'), report)
            self.assertEqual(self.run_linux.call_count, 2)
        self.assertNotIn('def add', self.grade_path.read_text())

    def test_partial_selection_cannot_be_graded_or_resampled(self):
        self.run_stage('search')
        (self.store / 'candidate-015.json').unlink()
        with patch.object(trial, '_solve', side_effect=AssertionError):
            for action in ('search', 'grade', 'verify'):
                with self.assertRaises(ValueError):
                    self.run_stage(action)
        self.run_linux.assert_not_called()
        self.batch.assert_not_called()

    def test_edited_private_source_does_not_reach_grader(self):
        self.run_stage('search')
        path = self.store / 'candidate-002.json'
        data = audit.read(path)
        data['programs']['guided'] += ' # changed'
        study._write(path, seal(data), replace=True)
        with self.assertRaises(ValueError):
            self.run_stage('grade')
        self.run_linux.assert_not_called()
        self.batch.assert_not_called()

    def test_full_replacement_requires_the_earlier_selection(self):
        self.run_stage('search')
        path = self.store / 'candidate-000.json'
        data = audit.read(path)
        data['programs']['simple'] += ' # changed'
        data['candidate']['simple']['source'] = plan.digest(data['programs']['simple'])
        study._write(path, seal(data), replace=True)
        with self.assertRaisesRegex(ValueError, 'Public selection'):
            self.run_stage('grade')
        self.run_linux.assert_not_called()

    def test_interruption_resumes_only_the_unfinished_guest(self):
        self.run_stage('search')
        calls = []

        def interrupt(guest, data):
            calls.append(data['id'])
            if len(calls) == 2:
                raise OSError
            return verdict(guest, data)

        self.run_linux.side_effect = interrupt
        with self.assertRaises(OSError):
            self.run_stage('grade')
        self.assertFalse(self.grade_path.exists())
        with self.assertRaises(ValueError):
            self.run_stage('verify')
        self.run_stage('grade')
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[1], calls[2])
        self.assertNotEqual(calls[0], calls[2])
        (self.store / 'batch-001.json').unlink()
        with self.assertRaises(ValueError):
            self.run_stage('grade')
        self.assertEqual(len(calls), 3)

    def test_swapped_or_resealed_results_fail_request_validation(self):
        self.run_stage('search')
        self.run_stage('grade')
        first, last = [self.store / f'batch-{i:03d}.json' for i in range(2)]
        data = audit.read(first)
        data['result']['batch'] = audit.read(last)['result']['batch']
        study._write(first, seal(data), replace=True)
        with self.assertRaisesRegex(ValueError, 'Wrong verdict'):
            self.run_stage('verify')

    def test_missing_selection_and_private_path_checks(self):
        self.store.mkdir(parents=True)
        self.output.mkdir()
        with self.assertRaises(ValueError):
            self.run_stage('grade')
        for private, output in ((trial.ROOT / 'private', self.output), (self.private, self.store),
                                (self.private, self.root), (self.private, self.private)):
            with self.assertRaisesRegex(ValueError, 'Separate'):
                trial.trial('search', 'development', self.root, private, output)
        self.batch.assert_not_called()

    def test_interrupted_write_with_and_without_finished_link(self):
        path = self.root / 'record.json'
        pending = path.with_suffix('.pending')
        data = study._seal(dict(a=3))
        pending.write_bytes(study._bytes(data) + b'\n')
        self.assertEqual(trial._read_saved(path), data)
        self.assertFalse(pending.exists())
        pending.hardlink_to(path)
        self.assertEqual(trial._read_saved(path), data)
        self.assertFalse(pending.exists())
        pending.write_bytes(study._bytes(study._seal(dict(a=2))) + b'\n')
        with self.assertRaises(ValueError):
            trial._read_saved(path)
        self.assertEqual(audit.read(path), data)
        pending.write_bytes(b'{')
        with self.assertRaises(json.JSONDecodeError):
            trial._read_saved(path)
        self.assertTrue(pending.exists())

    def test_manifest_covers_runtime_and_grading_settings(self):
        fields = trial.manifest()
        self.assertEqual(fields['search'], plan.SEARCH)
        self.assertEqual(fields['grader']['limit'], audit.LIMIT)
        self.assertEqual(fields['grader']['batch_size'], 16)
        self.assertEqual(fields['plan'], audit.PLAN)
        for path in ('tools/repair_grade.py', 'rivet/repair.py', 'rivet/repair_edits.py',
                     'tools/repair_plan.py', 'tools/repair_trial.py', 'tools/repair_audit.py',
                     'bench/terminal_verifier.py', 'rivet/skills/repair-python/SKILL.md'):
            self.assertTrue(audit.is_hash(fields['sources'][path]))
        with patch.object(trial.repair, 'MAX_CANDIDATES', 1024):
            with self.assertRaises(ValueError):
                trial.manifest()


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.split, self.items = fixture(8)
        self.engine = dict(id='e' * 64)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.chosen, programs = trial.collect(self.split, self.engine, self.items, 'development', self.root, search=True)
        self.guest = verdict(None, request(None, programs))

    def checked(self, selection):
        return audit.selection(seal(selection), self.split, self.engine, 'development')

    def graded(self, guest, chosen=None):
        chosen = chosen or self.chosen
        return audit.summary(chosen, study._seal(dict(selection=chosen['id'], parts=[guest])))

    def test_changed_public_record_order_count_id_and_assignment(self):
        for field in ('engine', 'plan', 'group'):
            with self.assertRaises(ValueError):
                self.checked({**self.chosen, field: 'changed'})
        rows = self.chosen['rows']
        for bad in (rows[1:], rows + rows[:1], list(reversed(rows)), [rows[1], *rows[1:]],
                    [dict(key=rows[0]['key'], simple=rows[0]['simple']), *rows[1:]]):
            with self.assertRaises(ValueError):
                self.checked({**self.chosen, 'rows': bad})
        with self.assertRaises(ValueError):
            audit.check({**self.chosen, 'rows': []})
        path = self.root / 'pretty.json'
        path.write_text(json.dumps(self.chosen, indent=1), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Noncanonical'):
            audit.read(path)

    def test_candidates_must_be_supported_by_checks_and_changes(self):
        original = self.split['inputs'][0]['source']
        for field, value in [('checked', True), ('tried', 513), ('source', original), ('operation', 'program!'),
                             ('elapsed_us', -1), ('status', 'no_match'), ('failed', []), ('failed', [2, 1]),
                             ('line', False), ('failed', [1])]:
            data = deepcopy(self.chosen)
            data['rows'][0]['guided'][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                self.checked(data)

    def test_unexpected_grades_and_inconsistent_duplicates(self):
        for field, outcome in (('control', None), ('plus_control', None), ('other', ['pass', 'pass']),
                               ('guided', ['pass', 'exception']), ('original', ['pass']),
                               ('simple', None), ('guided', ['pass', 'fake'])):
            data = deepcopy(self.guest)
            name = 'Python/0.' + field
            if outcome is None:
                del data['grades'][name]
            else:
                data['grades'][name] = outcome
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.graded(data)
        for field in ('batch', 'python', 'numpy'):
            with self.assertRaises(ValueError):
                self.graded({**self.guest, field: 'invalid'})
        with self.assertRaises(ValueError):
            audit.validate(study._seal(dict(selection=self.chosen['id'], parts=[])), self.chosen)
        with self.assertRaises(ValueError):
            audit.validate(study._seal(dict(selection='0' * 64, parts=[self.guest])), self.chosen)

    def test_unfixed_original_abstentions_timeout_and_exact_paired_test(self):
        data = deepcopy(self.chosen)
        guest = deepcopy(self.guest)
        for index, row in enumerate(data['rows']):
            row['guided']['source'] = plan.digest(str(index))
            if index < 4:
                guest['grades'][row['key'] + '.simple'] = ['pass', 'timeout']
            if index == 4:
                guest['grades'][row['key'] + '.guided'] = ['assertion', 'pass']
            if index == 5:
                guest['grades'][row['key'] + '.original'] = ['pass', 'pass']
            if index == 6:
                for method in audit.METHODS:
                    row[method].update(status='no_match', source=None, line=None, operation=None)
                    del guest['grades'][row['key'] + '.' + method]
        summary = self.graded(guest, self.checked(data))
        self.assertEqual(summary['paired'], dict(guided_only=4, simple_only=1, both=1, neither=2,
                                                 difference=3/8, p=0.375))
        self.assertEqual(summary['simple']['both'], 2)
        self.assertEqual(summary['guided']['both'], 5)
        self.assertEqual(summary['simple']['pack'], 6)
        self.assertEqual(summary['simple']['grade_timeouts'], 4)
        self.assertEqual(summary['guided']['precision'], 5/7)
        self.assertEqual(summary['controls']['original']['both'], 1)
        self.assertEqual(audit.exact(0, 0), 1)
        self.assertAlmostEqual(audit.exact(1, 8), 20/512)
        self.assertEqual(audit.exact(8, 1), audit.exact(1, 8))
