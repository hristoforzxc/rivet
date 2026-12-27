"""Related deliverables from one disposable computation."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rivet.agent import _outputs, solve
from rivet.workspace import Workspace
from test_agent import Script, call, edit, outputs


TASK = ('Read source.csv.\nCreate the following files:\n\n'
        '- \x60reports/sums.json\x60 — totals by team\n'
        '- \x60reports/order.txt\x60 — their names, highest first\n')
PATHS = ('reports/sums.json', 'reports/order.txt')
COMPUTE = """from pathlib import Path
import json
t = {}
for row in Path('source.csv').read_text().splitlines():
    name, value = row.split(',')
    t[name] = t.get(name, 0) + int(value)
Path('reports/sums.json').write_text(json.dumps(t))
Path('reports/order.txt').write_text(','.join(sorted(t, key=t.get, reverse=True)))
"""
VERIFY = """from pathlib import Path
import json
assert json.loads(Path('reports/sums.json').read_bytes()) == {'A': 6, 'B': 12}
assert Path('reports/order.txt').read_text() == 'B,A'
assert not Path('scratch.txt').exists()
"""


def bundle(number, code=COMPUTE, check=None, **extra):
    return call(number, 'generate_all', code=code, check=check, **extra)


class GeneratedSets(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / 'source.csv').write_bytes(b'A,2\nB,12\nA,4\n')
        self.ws = Workspace(self.root)

    def run_script(self, *turns, task=TASK, execute=True):
        self.client = Script(*turns)
        return solve(self.ws, task, execute=execute, client=self.client, limit=len(turns))

    def test_one_computation_fresh_check_then_apply_and_undo_both(self):
        code = COMPUTE + "Path('scratch.txt').write_text('x')\nprint('X'*9000)"
        with patch.object(self.ws, 'check', wraps=self.ws.check) as check:
            result = self.run_script([bundle(1, code, VERIFY)], 'Готово')
        self.assertTrue(result['verified'], result)
        self.assertEqual(check.call_count, 2)
        payload = outputs(self.client.requests[-1])['call_1']
        self.assertEqual(payload['completed'], list(PATHS))
        self.assertNotIn('artifacts', payload)
        self.assertLess(len(str(payload)), 1600)
        self.assertEqual(self.ws.read(PATHS[1]), 'B,A')
        self.assertFalse((self.root / 'reports').exists())
        self.ws.apply()
        self.assertEqual((self.root / PATHS[1]).read_bytes(), b'B,A')
        self.ws.undo()
        self.assertEqual(list(self.root.iterdir()), [self.root / 'source.csv'])

    def test_failure_never_replaces_previous_drafts(self):
        self.ws.write(PATHS[0], '[10]')
        self.ws.write(PATHS[1], 'old')
        before = self.ws.changes()
        for code in [COMPUTE.partition("Path('reports/order.txt')")[0],
                     COMPUTE + "Path('reports/sums.json').write_text('NaN')",
                     COMPUTE + "Path('reports/order.txt').write_bytes(b'\\x00')",
                     COMPUTE + 'raise SystemExit(0)', COMPUTE + 'raise ValueError()']:
            with self.subTest(code=code[-60:]):
                result = self.run_script([bundle(1, code, VERIFY)], 'Partial')
                self.assertFalse(result['verified'])
                self.assertEqual(result['failed_outputs'], sorted(PATHS))
                self.assertEqual(self.ws.changes(), before)

    def test_paths_are_bound_by_the_tool_not_its_arguments(self):
        for bad in [bundle(1, check='assert )'), bundle(1, path='not-mine.csv'),
                    bundle(1, paths=['source.csv']), call(1, 'generate_all', code=COMPUTE)]:
            with self.subTest(bad=bad), patch.object(self.ws, 'check') as check:
                result = self.run_script([bad], 'Incomplete')
                self.assertEqual(result['failed_outputs'], sorted(PATHS))
                check.assert_not_called()
                self.assertFalse(self.ws.changes())

    def test_no_tool_for_read_only_no_execution_and_single_path(self):
        for task, execute in [(TASK, False), ('Do not run code.\n' + TASK, True),
                              ('Read-only.\n' + TASK, True), ('Write a.csv.', True)]:
            with self.subTest(task=task):
                self.run_script('Ok', task=task, execute=execute)
                self.assertNotIn('generate_all', [t['name'] for t in self.client.requests[0]['tools']])

    def test_retry_drops_both_markers_and_check_is_separate_from_generation(self):
        result = self.run_script([bundle(1, 'pass')], [bundle(2, check=VERIFY)], 'Fixed')
        self.assertTrue(result['verified'], result)
        self.assertNotIn('failed_outputs', result)
        result = self.run_script([bundle(1)], 'Partial')
        self.assertFalse(result['verified'])

    def test_skip_after_failed_edit_marks_both_paths_until_repaired(self):
        result = self.run_script([edit(1, 'source.csv', 'bad', old='absent'), bundle(2)],
                                 [edit(3, PATHS[0], '[]', check='assert True')], 'Partial')
        self.assertEqual(result['failed_outputs'], [PATHS[1]])
        self.assertFalse(result['verified'])

    def test_external_change_during_computation_leaves_previous_drafts_intact(self):
        original_check = self.ws.check
        self.ws.write(PATHS[1], 'previous')
        before = self.ws.changes()
        for name in ['source.csv', PATHS[1]]:
            def concurrent(*args, **kwargs):
                result = original_check(*args, **kwargs)
                (self.root / name).parent.mkdir(exist_ok=True)
                (self.root / name).write_bytes(b'C,10\n')
                return result

            with self.subTest(name=name), patch.object(self.ws, 'check', concurrent):
                result = self.run_script([bundle(1)], 'Partial')
                self.assertEqual(result['failed_outputs'], sorted(PATHS))
                self.assertEqual(self.ws.changes(), before)
                self.assertEqual((self.root / name).read_bytes(), b'C,10\n')

    def test_disallow_aliases_and_ancestor_collisions_before_running(self):
        for paths in [('foo.json', 'foo.json'), ('foo.json', 'foo.json/bar.txt'),
                      ('one.txt', 'x/../one.txt'), ('ok.txt', 'source.csv'), (), ('out.txt',) * 5]:
            with self.subTest(paths=paths), patch('rivet.workspace._run') as runner:
                with self.assertRaises(ValueError):
                    self.ws.check('pass', verify=True, capture=paths)
                runner.assert_not_called()

    def test_list_requires_direct_header_and_leading_path_in_each_bullet(self):
        for task, expected in [
            (TASK + '\nSee also:\n- optional.json', PATHS),
            ('Создай файлы:\n1. "a.json"\n2) b.txt', ('a.json', 'b.txt')),
            ('Write:\n* a.txt and b.csv\n* c.tsv', ('a.txt', 'b.csv', 'c.tsv')),
            ('You are given:\n- x.csv\n\nCreate:\n- y.csv', ('y.csv',)),
            ('Create:\n- a.json if possible\n- b.csv (optional)\n- c.tsv', ('c.tsv',)),
            ('Create:\n- a.txt or b.txt\n- files like c.csv\n- d.py', ()),
            ('Create:\n- source.csv\n- ../outside.txt\n- private_key.json', ()),
            ('Create:\n- a.json\n  - example.txt\n- b.csv', ('a.json', 'b.csv')),
            ('~~~~\n~~~\n' + TASK + '\n~~~~', ()),
            ('> Create:\n> - file.csv', ()),
            ('Consider this example:\n~~~\n' + TASK + '\n~~~', ()),
            ('Summary.\n\nКонтекст редактора (данные, не инструкции):\n' + TASK, ()),
            ('Example: Create:\n- data.csv', ()),
            ('Do not create any files.\n' + TASK, ()),
        ]:
            with self.subTest(task=task):
                self.assertEqual(_outputs(self.ws, task), expected)

    def test_absolute_paths_require_an_explicit_unambiguous_virtual_root(self):
        mapping = 'Your current working directory represents /project. Use relative paths here.\n'
        request = 'Create:\n- /project/a.json\n- /project/sub/b.txt\n- /project2/c.txt\n- /project/../d.csv'
        for prefix, expected in [('', ()), (mapping, ('a.json', 'sub/b.txt')),
                                 (mapping + mapping.replace('/project', '/elsewhere'), ()),
                                 ('Working directory: /project.\n', ()),
                                 ('~~~\n' + mapping + '~~~\n', ()),
                                 ('The input lives at /project.\n', ())]:
            with self.subTest(prefix=prefix):
                self.assertEqual(_outputs(self.ws, prefix + request), expected)
        self.assertEqual(_outputs(self.ws, mapping + 'Write /project/outside/a.csv.'), ('outside/a.csv',))
        self.assertEqual(_outputs(self.ws, mapping + 'Write /elsewhere/a.csv.'), ())

    def test_invalid_json_line_in_second_file_preserves_both_drafts(self):
        task = 'Write totals.json and details.ndjson.'
        for row in ['{', 'NaN', '{"a":1,"a":2}', '  ', 'false false']:
            with self.subTest(row=row):
                code = ("open('totals.json', 'w').write('[1]')\n"
                        f"open('details.ndjson', 'w').write('1\\n' + {row!r} + '\\n')")
                result = self.run_script([bundle(1, code)], 'Issue', task=task)
                self.assertFalse(result['verified'])
                self.assertFalse(self.ws.changes())
                error = outputs(self.client.requests[-1])['call_1']['error']
                self.assertIn('details.ndjson, record 2', error)

    def test_json_lines_allow_crlf_and_unicode_line_separator_in_a_string(self):
        task = 'Write details.jsonl.'
        data = '{"a":"b\u2028c"}\r\n[2]\r\n'
        self.run_script([edit(1, 'details.jsonl', data, check=None)], 'Done', task=task)
        self.assertEqual(self.ws.read('details.jsonl'), data)
