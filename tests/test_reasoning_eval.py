"""Local calculation accounting and repeatability on synthetic prompts."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from bench import study
from bench.questions import Question
from rivet.calculation import Calculation
from tools import reasoning_eval as evaluation, reasoning_split as split


def question(index):
    return Question('bbeh', f'task-{index}', 'first' if index < 3 else 'other',
                    f'private prompt {index}', f'private label {index}')


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.lock = self.root / 'engine.json'

    def test_every_outcome_counts_and_only_the_grader_gets_the_label(self):
        rows = [question(i) for i in range(5)]
        compute = Mock(side_effect=[Calculation('sum', {}, rows[0].reference),
                                    Calculation('sum', {}, 'private guess'),
                                    Calculation('sum', {'note': 'private facts'}), None,
                                    RuntimeError('private detail')])
        grade = Mock(side_effect=lambda a, b: a == b)
        records = list(evaluation.evaluate(rows, grade, compute))
        self.assertEqual([c.args for c in compute.call_args_list], [(q.prompt,) for q in rows])
        self.assertEqual([c.args for c in grade.call_args_list],
                         [(rows[0].reference, rows[0].reference), ('private guess', rows[1].reference)])
        totals = evaluation.summarize(records)
        self.assertEqual(totals['total'], 5)
        self.assertEqual(totals['outcomes'], dict.fromkeys(evaluation.OUTCOMES, 1))
        self.assertEqual(sum(totals['strata']['first'].values()), 3)
        self.assertEqual(totals['strata']['other']['error'], 1)
        self.assertNotIn('private', json.dumps([totals, records]))

    def test_malformed_calculations_cannot_pass(self):
        for item in (Calculation('a\nprivate', {}, 'x'), Calculation('sum', {}, 42), Calculation('sum', {}, ' ')):
            with self.subTest(item=item):
                record, = evaluation.evaluate([question(0)], self.fail, lambda _, output=item: output)
                self.assertEqual(record['outcome'], 'error')
                self.assertNotIn('private', json.dumps(record))
        with self.assertRaisesRegex(ValueError, 'non-boolean'):
            list(evaluation.evaluate([question(0)], lambda *_: 1, lambda _: Calculation('sum', {}, 'x')))

    def test_no_duplicates_or_hidden_denominators(self):
        row = {'task': 'item', 'stratum': 'one', 'outcome': 'incorrect'}
        for items in ([row, row], [dict(row, outcome='skip')]):
            with self.assertRaises(ValueError):
                evaluation.summarize(items)
        with self.assertRaisesRegex(ValueError, 'reserved'):
            evaluation.report(self.root, 'paired', self.lock)

    def test_a_change_to_code_or_grader_invalidates_a_lock(self):
        files = ('rivet/core.py', 'bench/question-sources.json', 'tools/panel_data.py', 'tools/panel_export.py',
                 'tools/reasoning_eval.py', 'tools/scorecard.py', 'rivet/skills/sum/SKILL.md')
        for name in files:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'original')
        engine = evaluation.manifest(self.root)
        study._write(self.lock, engine)
        self.assertEqual(evaluation.check_lock(self.lock, self.root), engine)
        self.assertEqual(set(engine['sources']), set(files))
        for name in files:
            path = self.root / name
            path.write_bytes(b'modified')
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'changed'):
                evaluation.check_lock(self.lock, self.root)
            path.write_bytes(b'original')

    def test_diagnostic_replay_and_no_overwrite(self):
        out = self.root / 'report.json'
        args = ['development', '--data', str(self.root)]
        log = io.StringIO()
        with (patch.object(evaluation, 'inventory', return_value=[question(0)]),
              patch.object(evaluation, 'grader', return_value=lambda *_: True), redirect_stdout(log)):
            self.assertEqual(evaluation.main([*args, '--out', str(out)]), 0)
            self.assertEqual(evaluation.main([*args, '--check', str(out)]), 0)
            with self.assertRaises(FileExistsError):
                evaluation.main([*args, '--out', str(out)])
            self.assertNotIn('private', log.getvalue() + out.read_text(encoding='utf-8'))
            out.write_bytes(out.read_bytes() + b' ')
            with self.assertRaisesRegex(ValueError, 'replay'):
                evaluation.main([*args, '--check', str(out)])

    def test_split_excludes_mini_and_reused_text_across_categories(self):
        items = [{'task': str(category), 'input': f'{category} row {i}' if i > 2 else f'intersection {i}',
                  'mini': i == 0} for category in range(23) for i in range(100)]
        raw = json.dumps(items).encode()
        (self.root / 'bbeh.json').write_bytes(raw)
        with patch.object(split.questions, '_check', return_value=raw):
            groups, corpus = split.select(self.root)
            self.assertEqual(groups, split.select(self.root)[0])
        seen = {r['input'] for r in corpus if r['mini']}
        for name, length in split.GROUPS.items():
            rows = [corpus[i] for i in groups[name]]
            self.assertEqual(len(rows), 23 * length)
            self.assertFalse(any(r['mini'] for r in rows))
            texts = {r['input'] for r in rows}
            self.assertFalse(seen & texts)
            if name != 'development':
                self.assertEqual(len(texts), len(rows))
            seen.update(texts)

    def test_invalid_split_is_rejected_before_opening_data(self):
        path = self.root / 'split.json'
        path.write_bytes(b'{}')
        with self.assertRaisesRegex(ValueError, 'predeclared'):
            evaluation.inventory(self.root, 'offline', path)
        with self.assertRaisesRegex(ValueError, 'predeclared'):
            evaluation.inventory(self.root, 'unregistered')
