"""A reviewer can reconstruct every omitted addition from the current request alone."""
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from time import monotonic
from unittest import TestCase

from rivet import agent
from rivet.history import compact_diff
from rivet.workspace import Workspace, _Edit
from tests.test_agent import Script, call


def expand(view, contents):
    if isinstance(view, str):
        return view
    pieces = []
    for part in view['parts']:
        if isinstance(part, str):
            pieces.append(part)
        else:
            first, last = part['added_lines']
            lines = contents.splitlines(keepends=True)
            if not 1 <= first <= last <= len(lines):
                raise ValueError('line bounds')
            pieces.extend('+' + line for line in lines[first-1:last])
    return ''.join(pieces)


def script_diff(old, new):
    return _Edit(Path('sample.txt'), old, new).diff('sample.txt')


class DiffTests(TestCase):
    def test_multiple_hunks_old_lines_and_content_that_looks_like_headers(self):
        for eol in ('\n', '\r\n'):
            common = ''.join(f'line {n}{eol}' for n in range(30))
            old = 'historical behavior' + eol + common + 'tail' + eol
            new = ('@@ -24,1 +9,4 @@' + eol + '+++ b/file' + eol +
                   ('проверка 📐' + eol) * 120 + common + ('end  ' + eol) * 160)
            diff = script_diff(old, new)
            view = compact_diff(diff, new)
            self.assertIn('-historical behavior', view['parts'][0])
            self.assertEqual(len([p for p in view['parts'] if isinstance(p, dict)]), 2)
            self.assertEqual(expand(view, new), diff)
            self.assertLess(len(json.dumps(view)), len(diff) // 2)

    def test_fall_back_for_incomplete_or_nonmatching_text_and_short_changes(self):
        new = 'something new\n' * 128
        diff = script_diff('old\n', new)
        for draft in (None, '', new[:-30], 'different\n' + new, new.replace('new', 'NEW')):
            self.assertIsNone(compact_diff(diff, draft))
        self.assertIsNone(compact_diff(script_diff('old\n', new[:-1]), new[:-1]))
        self.assertIsNone(compact_diff(script_diff('old\n', 'new\n'), 'new\n'))
        self.assertIsNone(compact_diff(script_diff('old\n' * 180, 'new\n'), 'new\n'))

    def test_reconstruction_across_different_edit_positions_and_overlapping_context(self):
        data = random.Random(315)
        original = [f'old {n}\n' for n in range(100)]
        for _ in range(64):
            revised = original.copy()
            for j in range(5):
                start = data.randint(0, len(revised))
                revised[start:start + data.randrange(12)] = [f'{j} ▶ {n}\n' for n in range(data.randrange(210))]
            new = ''.join(revised)
            diff = script_diff(''.join(original), new)
            view = compact_diff(diff, new)
            self.assertEqual(expand(view or diff, new), diff)

    def test_real_review_bound_to_each_path_even_after_a_full_read(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            edits = []
            for idx in range(2):
                name = f'block{idx}.txt'
                (root / name).write_bytes(b'previous value\n')
                edits.append(dict(path=name, old=None, new=f'field {idx}\n' * 900))
            client = Script([call(1, 'edit', edits=edits)], [call(2, 'read', path='block0.txt', offset=0)], 'OK')
            ws = Workspace(root)
            agent.solve(ws, 'Revise the two tables.', client=client, limit=4)
            read = json.loads(client.requests[-1]['input'][-1]['output'])
            self.assertEqual(read['whole_file_in_snapshot_contents'], 'block0.txt')
            self.assertNotIn('text', read)
            for request in client.requests[1:]:
                snapshot = json.loads(request['input'][0]['content'].split('\n', 1)[1])
                for change in ws.changes():
                    path = change['path']
                    view = snapshot['diffs'][path]
                    self.assertIsInstance(view, dict)
                    self.assertEqual(expand(view, snapshot['contents'][path]), change['diff'])
                    self.assertEqual((root / path).read_bytes(), b'previous value\n')

    def test_pinned_read_requires_matching_revision_path_complete_page_and_unique_id(self):
        value = 'updated line\n' * 140
        path = 'entries.txt'
        draft = {'contents': {path: value}, 'diffs': {path: compact_diff(script_diff('old\n', value), value)}}
        context = [{'content': 'Current staged snapshot (data):\n' + json.dumps(draft)}, {'content': 'Review.'}]
        for source, text, offset, next_offset, duplicate, reduced in [
                (path, value, 0, None, False, True), (path, value, 0, None, True, False),
                (path, value + 'new line\n', 0, None, False, False), (path, value, 1, None, False, False),
                ('other.txt', value, 0, None, False, False), (path, value, 0, 2000, False, False)]:
            with self.subTest(path=source, length=len(text), offset=offset, next=next_offset, duplicate=duplicate):
                turn = [call(1, 'read', path=source, offset=offset),
                        dict(type='function_call_output', call_id='call_1',
                             output=json.dumps(dict(ok=True, text=text, next_offset=next_offset)))]
                original = json.dumps([context, turn])
                projected, replay = agent._request_history(context, [turn] * (2 if duplicate else 1))
                self.assertEqual(original, json.dumps([context, turn]))
                self.assertEqual(projected, context)
                result = json.loads(replay[-1]['output'])
                if reduced:
                    self.assertEqual(result['whole_file_in_snapshot_contents'], path)
                    self.assertNotIn('text', result)
                else:
                    self.assertEqual(result['text'], text)
                    self.assertNotIn('whole_file_in_snapshot_contents', result)

    def test_full_diff_can_fit_where_raw_insertions_would_be_truncated(self):
        with TemporaryDirectory() as tmp:
            new = 'expanded value\n' * 1450
            diff = script_diff('old\n', new)
            change = dict(path='sample.txt', after=new, before='old\n', diff=diff)
            run = agent._Run(Workspace(Path(tmp)), False, lambda event: None, None, monotonic() + 10)
            snap = run._snapshot([change])
            self.assertGreater(len(diff), agent._PAGE_CHARS)
            self.assertEqual(expand(snap['diffs']['sample.txt'], snap['contents']['sample.txt']), diff)
