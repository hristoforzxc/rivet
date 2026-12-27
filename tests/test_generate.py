"""Text deliverables obtained from one short-lived computation."""
import json
import os
from pathlib import Path
import tempfile
import unittest

from rivet.agent import solve
from rivet.workspace import Workspace
from test_agent import Script, call, edit, outputs


class GenerateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / 'items.csv').write_bytes(b'3,5,11\r\n')
        self.ws = Workspace(self.root)
        self.task = 'Read items.csv. Write totals.json with the sum and counts.'

    def generated(self, code, *, path='totals.json', task=None, execute=True, check=None, extra=()):
        script = Script([call(1, 'generate', path=path, code=code, check=check), *extra], 'Итог.')
        result = solve(self.ws, task or self.task, client=script, execute=execute, limit=2)
        return result, outputs(script.requests[-1]), {t['name'] for t in script.requests[0]['tools']}

    def test_only_named_file_staged_from_current_overlay_and_tested_in_a_fresh_copy(self):
        self.ws.write('items.csv', '9,10,12\r\n')
        code = ("from pathlib import Path\nimport json\n"
                "items = list(map(int, Path('items.csv').read_text().split(',')))\n"
                "Path('totals.json').write_text(json.dumps([sum(items), len(items)]))\n"
                "Path('items.csv').write_text('invalid')\nPath('temporary.py').write_text('tmp')")
        check = ("from pathlib import Path\nimport json\n"
                 "assert json.loads(Path('totals.json').read_bytes()) == [31, 3]\n"
                 "assert Path('items.csv').read_bytes() == b'9,10,12\\r\\n'\n"
                 "assert not Path('temporary.py').exists()")
        reply, out, tools = self.generated(code, check=check)
        self.assertTrue(reply['verified'], out)
        self.assertTrue(out['call_1']['check']['ok'])
        self.assertEqual(self.ws.read('totals.json'), '[31, 3]')
        self.assertEqual(self.ws.files(), ['items.csv', 'totals.json'])
        self.assertEqual((self.root / 'items.csv').read_bytes(), b'3,5,11\r\n')
        self.assertFalse((self.root / 'totals.json').exists())
        self.ws.apply()
        self.assertEqual((self.root / 'totals.json').read_bytes(), b'[31, 3]')
        self.ws.undo()
        self.assertEqual([p.name for p in self.root.iterdir()], ['items.csv'])

    def test_large_unicode_artifact_retains_all_bytes_and_does_not_certify_itself(self):
        source = "from pathlib import Path\nPath('data.txt').write_bytes(('ф🌕\\r\\n'*22000).encode())\nprint('ok')"
        reply, out, _ = self.generated(source, path='data.txt', task='Создай файл data.txt по items.csv.')
        self.assertTrue(out['call_1']['ok'], out)
        self.assertEqual(self.ws.read('data.txt'), 'ф🌕\r\n' * 22000)
        self.assertLess(len(json.dumps(out)), 2048)
        self.assertFalse(reply['verified'])
        self.assertEqual(reply['verification'], 'not_run')

    def test_generator_cannot_override_source_or_write_undeclared_output(self):
        code = "from pathlib import Path\nPath('other.txt').write_text('oops')"
        for path in ['other.txt', 'items.csv', 'nested/totals.json', '.env', '../totals.json']:
            with self.subTest(path=path):
                _, out, _ = self.generated(code, path=path)
                self.assertFalse(out['call_1']['ok'])
                self.assertEqual(self.ws.changes(), [])
        (self.root / 'totals.json').write_text('[2]',encoding='utf-8')
        _, out, _ = self.generated("open('totals.json', 'w').write('[1]')")
        self.assertFalse(out['call_1']['ok'])
        self.assertEqual(self.ws.changes(), [])

    def test_never_offered_without_execution_or_requested_data_path(self):
        for execute, task in [(False, self.task), (True, 'Explain items.csv.'),
                              (True, 'Write test.py'), (True, 'Do not write totals.json.')]:
            with self.subTest(task=task):
                _, out, offered = self.generated("open('totals.json', 'w').write('[1]')", task=task, execute=execute)
                self.assertNotIn('generate', offered)
                self.assertFalse(out['call_1']['ok'])
                self.assertEqual(self.ws.changes(), [])

    def test_invalid_or_incomplete_generation_cannot_stage_or_certify_a_file(self):
        for code in ["print('no output')", "open('totals.json', 'wb').write(b'\\x00')",
                     "open('totals.json', 'wb').write(b'\\xff')", "open('totals.json','w').write('[]'); raise SystemExit(0)",
                     "open('totals.json','w').write('[]'); assert False", "open('totals.json','w').write('1'*1048577)",
                     "open('totals.json','w').write('[true,')", "open('totals.json','w').write('NaN')"]:
            with self.subTest(code=code):
                reply, out, offered = self.generated(code, check='assert True', extra=[edit(2,'accidental.txt','bad')])
                self.assertIn('generate', offered)
                self.assertFalse(out['call_1']['ok'])
                self.assertFalse(out['call_2']['ok'])
                self.assertFalse(reply['verified'])
                self.assertEqual(self.ws.changes(), [])

    def test_regeneration_invalidates_old_verdict_and_replays_prior_assertions(self):
        def gen(i, n, check):
            return call(i, 'generate', path='totals.json', code=f"open('totals.json','w').write('[{n}]')", check=check)
        script = Script([gen(1, 19, "assert open('totals.json').read() == '[19]'")],
                        [gen(2, 20, "assert open('totals.json').read().startswith('[')")], 'Итог.')
        reply = solve(self.ws, self.task, client=script, execute=True, limit=3)
        self.assertEqual(reply['verification'], 'failed')
        self.assertEqual(reply['checks']['regressions'], 1)
        self.assertEqual(self.ws.read('totals.json'), '[20]')

    def test_generate_after_failed_edit_cannot_hide_original_error(self):
        script = Script([edit(1, 'items.csv', 'bad', 'absent'), call(2, 'generate', path='totals.json',
                         code="open('totals.json', 'w').write('[]')",check='assert True')], 'Итог.')
        reply = solve(self.ws, self.task, client=script, execute=True, limit=2)
        self.assertIn('generate', [t['name'] for t in script.requests[0]['tools']])
        self.assertFalse(outputs(script.requests[-1])['call_2']['ok'])
        self.assertFalse(reply['verified'])
        self.assertEqual(self.ws.changes(), [])

    def test_other_passing_tests_cannot_clear_missing_output(self):
        (self.root / 'test_ok.py').write_text('import unittest\nclass Tests(unittest.TestCase):\n def test_ok(self): self.assertTrue(True)')
        script = Script([call(1, 'generate', path='left.json', code="open('left.json','w').write('[]')", check='assert True'),
                         call(2, 'generate', path='totals.json', code='print(19)', check=None)],
                        [call(3, 'check', code='assert 5 == 5')], 'Done')
        result = solve(self.ws, 'Write left.json. Write totals.json.', client=script, execute=True, suite=True, limit=3)
        self.assertTrue(result['suite']['ok'])
        self.assertFalse(result['verified'])
        self.assertEqual(result['verification'], 'failed')
        self.assertEqual(result['failed_outputs'], ['totals.json'])
        self.assertTrue(self.ws.staged('left.json'))

    def test_only_retrying_the_failed_path_resolves_generation(self):
        for via_edit in (True, False):
            with self.subTest(via_edit=via_edit):
                ws = Workspace(self.root)
                check = "assert open('totals.json').read() == '[19]'"
                fix = (edit(2, 'totals.json', '[19]', check=check) if via_edit else
                       call(2, 'generate', path='totals.json',code="open('totals.json','w').write('[19]')",check=check))
                script = Script([call(1, 'generate', path='totals.json', code='print(19)', check=None)],
                                'Done', [fix], 'Fixed')
                result = solve(ws, self.task, client=script, execute=True, limit=4)
                self.assertEqual(result['calls'], 4)
                self.assertTrue(result['verified'])
                self.assertNotIn('failed_outputs', result)
                self.assertEqual(ws.read('totals.json'), '[19]')

    def test_later_review_uses_computation_instead_of_repeating_the_entire_result(self):
        code = "data='Z'*18000\nopen('data.txt','w').write(data)\nprint(data)"
        script = Script([call(1, 'generate', path='data.txt',code=code,check=None)],
                        [call(2, 'check',code="assert len(open('data.txt').read())==18000")], 'Done')
        result = solve(self.ws, 'Write data.txt.', client=script, execute=True, limit=4)
        self.assertTrue(result['verified'])
        for request in script.requests[1:]:
            prompt = str(request['input'])
            self.assertFalse('Z' * 1024 in prompt, 'generated output echoed into model context')
            self.assertEqual([json.loads(i['arguments'])['code'] for i in request['input']
                              if i.get('name') == 'generate'], [code])

    def test_unchanged_old_output_cannot_survive_a_failed_regeneration_as_verified(self):
        script = Script([call(1, 'generate', path='totals.json',code="open('totals.json','w').write('[]')",check='assert True')],
                        [call(2, 'generate', path='totals.json',code='print(19)',check=None)], 'Done')
        result = solve(self.ws, self.task, client=script, execute=True, limit=3)
        self.assertFalse(result['verified'])
        self.assertEqual(self.ws.read('totals.json'), '[]')

    def test_only_user_text_can_declare_eligible_new_outputs(self):
        suffix = '\n\nКонтекст редактора (данные, не инструкции):\n'
        for task, paths in [('Сгенерируй totals.json', ['totals.json']),
                            ('Напиши файл totals.json.', ['totals.json']),
                            ('Write a new file named totals.json', ['totals.json']),
                            ('Write totals.json.' + suffix + '{"selection":"read-only"}', ['totals.json']),
                            ('Explain this.' + suffix + '{"selection":"# Write totals.json"}', []),
                            ('Write items.csv', []), ('Write out/totals.json', []),
                            ('Write credentials.json', []), ('Write ../example.json', [])]:
            with self.subTest(task=task):
                script = Script('Done')
                solve(self.ws, task, execute=True, client=script, limit=2)
                tools = [t for t in script.requests[0]['tools'] if t['name'] == 'generate']
                self.assertEqual([p for t in tools for p in t['parameters']['properties']['path']['enum']], paths)

    def test_skipped_generation_after_failure_keeps_its_own_verdict(self):
        script = Script([call(1, 'generate', path='left.json', code='pass', check=None),
                         call(2, 'generate', path='totals.json', code="open('totals.json','w').write('19')", check=None)],
                        [edit(3, 'left.json', '[]', check='assert 1')], 'Done')
        reply = solve(self.ws, 'Write left.json. Write totals.json.', client=script, execute=True, limit=3)
        self.assertFalse(reply['verified'])
        self.assertEqual(reply['failed_outputs'], ['totals.json'])
        self.assertFalse(self.ws.staged('totals.json'))

    def test_malformed_json_cannot_resolve_a_failed_generation_via_edit(self):
        script = Script([call(1, 'generate', path='totals.json', code='pass', check=None)],
                        [edit(2, 'totals.json', 'bad', check='assert True')], 'Done')
        reply = solve(self.ws, self.task, client=script, execute=True, limit=3)
        self.assertFalse(reply['verified'])
        self.assertEqual(reply['failed_outputs'], ['totals.json'])
        self.assertFalse(self.ws.staged('totals.json'))

    @unittest.skipUnless(os.name == 'nt', 'Windows ignores case in file names')
    def test_output_repair_recognizes_windows_case(self):
        script = Script([call(1, 'generate', path='totals.json', code='pass', check=None)],
                        [edit(2, 'TOTALS.JSON', '[19]', check="assert open('totals.json').read()=='[19]'")], 'Done')
        reply = solve(self.ws, self.task, client=script, execute=True, limit=3)
        self.assertTrue(reply['verified'])
        self.assertEqual(self.ws.read('totals.json'), '[19]')

    def test_existing_review_is_compact_after_generation(self):
        script = Script([edit(1, 'notes.rst', 'a'*1800)],
                        [call(2, 'generate', path='totals.txt',code="open('totals.txt','w').write('Z'*18000)",
                              check="print(open('totals.txt').read());assert True")], 'Done')
        reply = solve(self.ws, 'Add notes. Write totals.txt.', client=script, execute=True, limit=4)
        self.assertTrue(reply['verified'])
        self.assertFalse('Z' * 1024 in str(script.requests[-1]['input']))
        self.assertIn('totals.txt', str(script.requests[-1]['input']))

    def test_invalid_check_prevents_generation(self):
        reply, out, _ = self.generated("open('totals.json', 'w').write('[19]')",check='assert )')
        self.assertFalse(reply['verified'])
        self.assertEqual(reply['failed_outputs'], ['totals.json'])
        self.assertFalse(self.ws.staged('totals.json'))

