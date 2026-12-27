"""Conflict feedback must never make the editor less strict."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rivet.agent import solve
from rivet.workspace import EditMismatch, Workspace
from test_agent import Script, call, edit, outputs


class Recovery(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / 'tool.py'
        self.ws = Workspace(self.root)

    def reject(self, source, old, new):
        self.path.write_bytes(source.encode())
        with self.assertRaises(EditMismatch) as caught:
            self.ws.replace('tool.py', old, new)
        info = caught.exception.context
        self.assertLessEqual(len(info['excerpts']), 3)
        self.assertLessEqual(sum(len(e['text']) for e in info['excerpts']), 1050)
        for e in info['excerpts']:
            i = e['read_offset']
            self.assertEqual(source[i:i + len(e['text'])], e['text'])
        self.assertEqual(self.ws.changes(), [])
        self.assertEqual(self.path.read_bytes(), source.encode())
        return info

    def test_ambiguous_including_overlaps_and_non_ascii(self):
        record = self.reject('ю🙂\r\n' + 'aaa\n' * 500, 'aa', 'bb')
        self.assertEqual(record['reason'], 'ambiguous')
        self.assertEqual(record['matches_at_least'], 4)
        self.assertEqual(record['excerpts'][0]['line'], 2)

    def test_exact_nearby_lines_are_evidence_only(self):
        before = 'preamble\n' * 200
        content = 'def scale(x):\r\n\treturn x * 4\r\n'
        record = self.reject(before + content, 'def scale(x):\n    return x * 4', 'def scale(x): pass')
        self.assertEqual(record['reason'], 'missing')
        self.assertEqual(record['excerpts'][0]['line'], 201)
        self.assertIn(content, record['excerpts'][0]['text'])
        self.assertNotIn('preamble\n' * 150, record['excerpts'][0]['text'])

    def test_already_present_never_counts_as_applied(self):
        info = self.reject('return new_value\n', 'return old_value', 'return new_value')
        self.assertEqual(info['reason'], 'replacement_present')

    def test_no_unrelated_text_without_an_anchor(self):
        info = self.reject('unrelated data\n', 'missing string', 'x')
        self.assertEqual(info, dict(reason='missing', excerpts=[]))

    def test_concurrent_change_requires_explicit_read_even_after_failed_patch(self):
        self.path.write_bytes(b'factor = 1\n')
        self.ws.read('tool.py')
        self.path.write_bytes(b'factor = 2\n')
        for old in ('absent', 'factor'):
            with self.assertRaisesRegex(ValueError, 'changed since read'):
                self.ws.replace('tool.py', old, 'answer')
        with self.assertRaisesRegex(ValueError, 'changed since read'):
            self.ws.write('tool.py', 'factor = 3\n')
        self.assertEqual(self.ws.read('tool.py'), 'factor = 2\n')
        self.assertTrue(self.ws.replace('tool.py', '2', '5'))
        self.assertEqual(self.ws.read('tool.py'), 'factor = 5\n')

    def test_repair_in_one_more_call_from_staged_version(self):
        self.path.write_bytes(b'initial = 8\r\nanswer = 1\r\n')
        edits = [dict(path='tool.py', old='initial', new='seed'),
                 dict(path='tool.py', old='answer=1', new='answer=seed')]

        def retry(body):
            result = outputs(body)['call_1']
            self.assertEqual(result['failed_index'], 1)
            self.assertEqual(result['completed'], ['tool.py'])
            self.assertEqual(result['conflict']['reason'], 'missing')
            self.assertEqual(result['conflict']['excerpts'][0]['text'], 'seed = 8\r\nanswer = 1\r\n')
            self.assertFalse(outputs(body)['call_2']['ok'])
            return [edit(3, 'tool.py', 'answer = seed', 'answer = 1')]

        client = Script([call(1, 'edit', edits=edits), edit(2, 'unrelated.txt', 'x')], retry, 'Done')
        solve(self.ws, 'Update both assignments', client=client, limit=3)
        self.assertEqual(self.ws.read('tool.py'), 'seed = 8\r\nanswer = seed\r\n')
        self.assertEqual(self.path.read_bytes(), b'initial = 8\r\nanswer = 1\r\n')
        self.assertEqual(len(self.ws.changes()), 1)

    def test_no_excerpt_for_disallowed_or_missing_paths(self):
        (self.root / '.env').write_text('private content')
        for path in ('.env', 'missing.txt'):
            client = Script([edit(1, path, 'x', 'content')], 'Cannot read')
            solve(self.ws, 'Read', client=client, limit=2)
            output = outputs(client.requests[1])['call_1']
            self.assertNotIn('conflict', output)
            self.assertNotIn('private content', json.dumps(output))
            self.assertNotIn(str(self.root), output['error'])
