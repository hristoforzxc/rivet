import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rivet import cli, repair


class RepairCommandTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / 'проект'
        self.root.mkdir()
        self.source = self.root / 'steps.py'
        self.tests = self.root / 'sample.py'
        self.before = '\ufeffdef steps(n):\r\n    return list(range(1, n))  # ступени\r\n'.encode()
        self.after = self.before.replace(b'1, n)', b'1, n + 1)')
        self.given = b'assert steps(3) == [1, 2, 3]\nassert steps(0) == []\n'
        self.source.write_bytes(self.before)
        self.tests.write_bytes(self.given)
        self.flags = ['--repair', self.source.name, '--examples', self.tests.name]

    def invoke(self, *flags, machine=True):
        out, err = io.StringIO(), io.StringIO()
        with patch('sys.stdout', out), patch('sys.stderr', err), patch.dict('sys.modules', {
                'rivet.agent': None, 'rivet.provider': None, 'rivet.answer': None}):
            code = cli.main(['-C', str(self.root), *flags] + (['--json'] if machine else []))
        self.assertEqual(err.getvalue(), '')
        return code, json.loads(out.getvalue()) if machine else out.getvalue()

    def test_preview_apply_and_second_run_offline(self):
        code, view = self.invoke(*self.flags, machine=False)
        self.assertEqual(code, 0)
        self.assertIn('Предпросмотр', view)
        self.assertIn('range(1, n + 1)', view)
        self.assertEqual(self.source.read_bytes(), self.before)
        code, info = self.invoke(*self.flags, '--apply')
        self.assertEqual((code, info['applied'], info['model'], info['usage']['calls']), (0, True, None, 0))
        self.assertEqual(info['repair']['failed'], [1])
        self.assertEqual(info['verification'], 'examples_only')
        self.assertFalse(info['verified'])
        self.assertEqual(self.source.read_bytes(), self.after)
        self.assertEqual(self.tests.read_bytes(), self.given)
        code, clean = self.invoke(*self.flags, '--apply')
        self.assertEqual((code, clean['changes'], clean['applied'], clean['repair']['status']), (0, [], False, 'passing'))

    def test_new_draft_then_restore_with_original_kept_intact(self):
        path = self.root.parent / 'fix.json'
        code, info = self.invoke(*self.flags, '--save-draft', str(path))
        self.assertEqual((code, info['applied']), (0, False))
        self.assertTrue(path.is_file())
        self.assertEqual(self.source.read_bytes(), self.before)
        code, info = self.invoke(*self.flags, '--save-draft', str(path), '--apply')
        self.assertEqual((code, info['kind'], info['applied']), (1, 'draft', False))
        self.assertEqual(self.source.read_bytes(), self.before)
        code, info = self.invoke('--restore', str(path), '--apply')
        self.assertEqual((code, info['applied']), (0, True))
        self.assertEqual(self.source.read_bytes(), self.after)

    def test_incompatible_modes_and_protected_paths(self):
        for flags in (self.flags[:2], self.flags[2:], [*self.flags, '--answer'], [*self.flags, '--suite'],
                      [*self.flags, '--ide'], [*self.flags, 'task'], [*self.flags, '--test'],
                      [*self.flags, '--check'], [*self.flags, '--restore', 'file'],
                      ['--examples', 'steps.py', '--repair', 'steps.py']):
            with self.subTest(flags=flags):
                code, info = self.invoke(*flags)
                self.assertEqual((code, info['applied'], info['kind']), (2, False, 'usage'))
        for path in ('../sample.py', 'secrets.py', 'missing.py'):
            code, info = self.invoke('--examples', path, '--repair', 'steps.py', '--apply')
            self.assertEqual((code, info['kind']), (1, 'workspace'))
        self.assertEqual(self.source.read_bytes(), self.before)

    def test_change_during_search_cannot_be_published(self):
        original = repair.suggest
        for path in (self.source, self.tests):
            self.source.write_bytes(self.before)
            self.tests.write_bytes(self.given)

            def concurrent(*args):
                path.write_bytes(b'# concurrent change')
                return original(*args)

            with patch.object(repair, 'suggest', concurrent):
                code, info = self.invoke(*self.flags, '--apply')
            self.assertEqual((code, info['kind'], info['applied']), (1, 'workspace', False))
            self.assertEqual(path.read_bytes(), b'# concurrent change')

    def test_no_examples_no_model_no_edit(self):
        self.tests.write_bytes(b'')
        code, info = self.invoke(*self.flags, '--apply')
        self.assertEqual((code, info['repair']['status'], info['changes']), (1, 'no_examples', []))
        self.assertEqual(self.source.read_bytes(), self.before)
