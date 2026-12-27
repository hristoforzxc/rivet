"""Drafts preserve bytes across process boundaries without publishing partial work."""

from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from rivet import cli, drafts
from rivet.agent import _Run, _tools, _outputs
from rivet.workspace import Workspace


class Drafts(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.home = Path(directory.name)
        self.root = self.home / 'project'
        self.root.mkdir()
        self.data = 'цвет = "синий"\r\n'
        self.path = self.root / 'a.py'
        self.path.write_bytes(self.data.encode())
        self.file = self.home / 'session.draft'
        self.work = Workspace(self.root)

    def invoke(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = cli.main(['-C', str(self.root), '--json', *args])
        return code, json.loads(out.getvalue())

    def staged(self):
        recorder = drafts.Recorder(self.work, self.file)
        self.work.write('a.py', 'x = 42')
        self.work.write('sub/файл.txt', '')
        recorder.save()
        return recorder

    def test_exact_roundtrip_apply_and_undo(self):
        self.staged()
        self.assertEqual(self.path.read_bytes(), self.data.encode())
        copy = drafts.restore(self.root, self.file)
        self.assertEqual(copy.changes(), self.work.changes())
        copy.apply()
        self.assertEqual(self.path.read_bytes(), b'x = 42')
        self.assertEqual((self.root / 'sub/файл.txt').read_bytes(), b'')
        copy.undo()
        self.assertEqual(self.path.read_bytes(), self.data.encode())
        self.assertFalse((self.root / 'sub').exists())

    def test_overwrite_same_path_revert_and_ignore_non_edit_events(self):
        rec = drafts.Recorder(self.work, self.file)
        initial = self.file.read_bytes()
        events = []
        send = rec.wrap(events.append)
        self.work.write('a.py', 'x = 2')
        send({'kind': 'observe'})
        self.assertEqual(self.file.read_bytes(), initial)
        for value in ('x = 2', 'x = 3', self.data):
            self.work.write('a.py', value)
            send({'kind': 'edit'})
            self.assertEqual(drafts.restore(self.root, self.file).changes(), self.work.changes())
        self.assertEqual(self.file.read_bytes(), initial)
        self.assertEqual(len(events), 4)

    def test_reject_existing_project_or_changed_destination(self):
        with self.assertRaises(ValueError):
            drafts.Recorder(self.work, self.root / 'hidden.draft')
        self.file.write_bytes(b'keep me')
        with self.assertRaises(FileExistsError):
            drafts.Recorder(self.work, self.file)
        self.assertEqual(self.file.read_bytes(), b'keep me')
        self.file.unlink()
        rec = self.staged()
        self.file.write_bytes(b'another session')
        with self.assertRaises(drafts.DraftError):
            rec.save()
        self.assertEqual(self.file.read_bytes(), b'another session')

    def test_atomic_replace_failure_preserves_previous(self):
        rec = self.staged()
        old = self.file.read_bytes()
        self.work.write('new.py', 'pass')
        with patch('rivet.drafts.os.replace', side_effect=PermissionError):
            with self.assertRaises(drafts.DraftError):
                rec.save()
        self.assertEqual(self.file.read_bytes(), old)
        self.assertEqual(set(self.home.iterdir()), {self.file, self.root})
        rec.save()
        self.assertEqual(drafts.restore(self.root, self.file).read('new.py'), 'pass')

    def test_model_cannot_swallow_checkpoint_error(self):
        rec = drafts.Recorder(self.work, self.file)
        self.file.write_text('external')
        run = _Run(self.work, True, rec.wrap(lambda _: None), None, time.monotonic()+10)
        spec = dict(edits=[dict(path='x.py', old=None, new='pass')], check=None)
        call = dict(name='edit', arguments=json.dumps(spec), call_id='e')
        with self.assertRaises(drafts.DraftError):
            run.tools([call], _tools(True, (), None))
        self.assertFalse((self.root / 'x.py').exists())

    def test_precondition_before_restore_and_again_on_apply(self):
        self.staged()
        restored = drafts.restore(self.root, self.file)
        self.path.write_bytes(self.data.replace('\r', '').encode())
        with self.assertRaisesRegex(ValueError, 'Base file changed'):
            drafts.restore(self.root, self.file)
        with self.assertRaises(ValueError):
            restored.apply()
        self.assertFalse((self.root / 'sub').exists())
        self.path.write_bytes(self.data.encode())
        (self.root / 'sub').mkdir()
        (self.root / 'sub/файл.txt').write_text('mine')
        with self.assertRaisesRegex(ValueError, 'Base file changed'):
            drafts.restore(self.root, self.file)
        self.assertEqual(self.path.read_bytes(), self.data.encode())

    def test_malformed_or_ambiguous_entries_fail_even_with_valid_checksum(self):
        self.staged()
        good = json.loads(self.file.read_bytes())
        a, b = good['edits']
        for rows in [[a, a], [a, dict(b, path='../other')], [dict(b, path='sub\\file')],
                     [dict(b, path='.env')], [dict(b, after=None)], [dict(b, after='\x00')],
                     [dict(a, after=self.data)], [dict(a, before_sha256=0)], [dict(a, extra=2)],
                     [dict(a, path=[])], [0]]:
            checked = dict(good, edits=rows, sha256=sha256(drafts._payload(rows)).hexdigest())
            self.file.write_bytes(drafts._payload(checked))
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                drafts.restore(self.root, self.file)
        for data in (b'', b'{}', b'[]', b'{"edits":[],' + drafts._payload(good)[1:],
                     drafts._payload(good).replace(b'42', b'41'), b'['*2500 + b']'*2500):
            self.file.write_bytes(data)
            with self.assertRaises(ValueError):
                drafts.restore(self.root, self.file)
        self.assertEqual(self.path.read_bytes(), self.data.encode())

    def test_hardlinks_and_oversize_are_rejected(self):
        self.staged()
        link = self.home / 'alias'
        link.hardlink_to(self.file)
        with self.assertRaises(ValueError):
            drafts.restore(self.root, link)
        link.unlink()
        with patch.object(drafts, '_COPY_LIMIT', 12), self.assertRaises(ValueError):
            drafts.restore(self.root, self.file)

    def test_preview_then_apply_offline_and_reject_conflict(self):
        self.staged()
        with patch('rivet.agent.solve', side_effect=AssertionError('unexpected inference')):
            code, preview = self.invoke('--restore', str(self.file))
            self.assertEqual(code, 0)
            self.assertFalse(preview['applied'])
            self.assertFalse(preview['verified'])
            self.assertEqual(preview['changes'], self.work.changes())
            self.assertEqual(self.path.read_bytes(), self.data.encode())
            code, saved = self.invoke('--restore', str(self.file), '--apply')
            self.assertEqual(code, 0)
            self.assertTrue(saved['applied'])
            self.assertEqual(self.path.read_bytes(), b'x = 42')
            code, failed = self.invoke('--restore', str(self.file), '--apply')
            self.assertEqual((code, failed['kind']), (1, 'draft'))

    def test_save_interrupted_edits_and_reject_options(self):
        def stop(work, task, *, emit, **kw):
            work.write('a.py', 'partial')
            emit({'kind': 'edit', 'text': 'edit'})
            raise KeyboardInterrupt
        with patch('rivet.agent.solve', side_effect=stop):
            code, _ = self.invoke('--save-draft', str(self.file), 'Edit a.py')
        self.assertEqual(code, 130)
        self.assertEqual(drafts.restore(self.root, self.file).read('a.py'), 'partial')
        self.assertEqual(self.path.read_bytes(), self.data.encode())
        for flags in [('--restore', 'a', '--check'), ('--restore', 'a', 'task'), ('--restore','a','--test'),
                      ('--save-draft', 'a', '--answer', 'task'), ('--restore','a','--save-draft','b')]:
            with self.subTest(flags=flags):
                self.assertEqual(self.invoke(*flags)[0], 2)

    def test_large_tabular_data_and_generated_nested_output(self):
        data = b'id,count\n' + b'example,7\n'*120000
        (self.root / 'input.csv').write_bytes(data)
        (self.root / 'large.py').write_bytes(data)
        self.assertEqual(self.work.files(), ['a.py', 'input.csv'])
        self.assertEqual(_outputs(self.work, 'Write output/totals.json locally.'), ('output/totals.json',))
        code = ('from pathlib import Path\nimport json\n'
                'n = len(Path("input.csv").read_bytes().splitlines()) - 1\n'
                'Path("output/totals.json").write_text(json.dumps([n]*n,indent=1))')
        result = self.work.check(code, verify=True, capture='output/totals.json')
        self.assertTrue(result['ok'], result)
        self.assertFalse((self.root / 'output').exists())
        self.assertGreater(len(result['artifact']), 1024**2)
        self.work.write('output/totals.json', result['artifact'])
        drafts.Recorder(self.work, self.file)
        restored = drafts.restore(self.root, self.file)
        self.assertEqual(len(json.loads(restored.read('output/totals.json'))), 120000)
        with self.assertRaises(ValueError):
            self.work.write('code.py', result['artifact'])
        with self.assertRaises(ValueError):
            self.work.write('data.json', 'a'*(16*1024**2+1))


@unittest.skipUnless(os.name == 'nt', 'native Windows job')
class DraftClient(unittest.TestCase):
    def test_real_process_saves_its_first_edit_through_the_gateway(self):
        from bench import panel_trial
        from tests import test_panel_clients
        source = 'def add(a, b):\n    return a+b\n'
        question = SimpleNamespace(suite='lcb', id='demo', image=None,
                                   prompt='Create solution.py with an add function.')
        command = ('edit', dict(edits=[dict(path='solution.py', old=None, new=source)], check=None))
        slot = dict(task='demo', product='rivet')
        with test_panel_clients.NativePanel().endpoint(command) as requests:
            row = panel_trial.capture(SimpleNamespace(rows={'demo': question}), slot, 'unit')
        self.assertGreaterEqual(len(requests), 1)
        self.assertNotIn('snapshot_error', row)
        self.assertEqual(row['files'], {'solution.py': source})

    def test_recover_after_deadline_without_running_the_solution(self):
        from bench import panel_trial
        def timeout(product, work, *args):
            ws = Workspace(work)
            rec = drafts.Recorder(ws, work.parent / 'rivet.draft')
            ws.write('solution.py', 'raise RuntimeError("never execute me")')
            rec.save()
            return dict(code=124, final=False, timeout=True, detail='deadline'), '', 240.
        q = SimpleNamespace(suite='lcb', id='demo', image=None, prompt='Create solution.py')
        with patch.object(panel_trial.panel_clients, 'measured', side_effect=timeout):
            row = panel_trial.capture(SimpleNamespace(rows={'demo': q}), dict(task='demo', product='rivet'), 'unit')
        self.assertTrue(row['client']['timeout'])
        self.assertIn('never execute me', row['files']['solution.py'])
