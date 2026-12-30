"""Only requirements anchored to a requested file may override a passing probe."""
import json
from pathlib import Path
import tempfile
import unittest

from rivet.agent import solve
from rivet.workspace import Workspace
from test_agent import Script, call, edit, outputs


class DeliverableChecks(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def run_case(self, task, *turns):
        self.ws = Workspace(self.root)
        self.client = Script(*turns)
        return solve(self.ws, task, client=self.client, execute=True, limit=len(turns))

    def test_properties_of_the_saved_file_overrule_a_trivial_probe(self):
        cases = [
            ('Write out.json as a JSON array of exactly 3 objects.', '[]', 'expected 3'),
            ('Create out.json with exactly 2 entries.', '[1,2,3]', 'expected 2'),
            ('Write out.json as a non-empty JSON array.', '{}', 'array'),
            ('Create out.json as a JSON array of objects.', '[{},3]', 'object'),
            ('Write out.json as a JSON array of strings.', '[{}]', 'string'),
            ('Write out.json as a nonempty list.', '[]', 'empty'),
            ('Создай out.json — непустой JSON-массив.', '[]', 'empty'),
            ('Сохрани out.json — массив из 3 объектов.', '[{}]', 'expected 3'),
        ]
        for task, content, note in cases:
            with self.subTest(task=task):
                result = self.run_case(task, [edit(1, 'out.json', content, check='assert True')], 'Done')
                self.assertFalse(result['verified'], result)
                self.assertEqual(result['verification'], 'failed')
                self.assertIn(note, result['output_issues'][0])
                self.assertIn(note, self.client.requests[1]['instructions'])
                self.assertEqual(self.ws.read('out.json'), content)
                self.assertFalse((self.root/'out.json').exists())

    def test_count_lines_in_saved_text_and_jsonlines(self):
        for suffix in ('txt', 'jsonl', 'ndjson'):
            path = 'days.' + suffix
            for content, valid in [('1\n2\n', True), ('1\r\n2', True), ('1', False), ('', False)]:
                with self.subTest(path=path, content=content):
                    result = self.run_case('Write ' + path + ' with exactly 2 lines.',
                                           [edit(1, path, content, check='assert True')], 'Done')
                    self.assertEqual(result['verified'], valid, result)

    def test_missing_generation_items_trigger_one_repair_and_the_issue_clears(self):
        def save(number, data):
            return call(number, 'generate', path='out.json', code=f"open('out.json','w').write({data!r})",
                        check="assert open('out.json').read().startswith('[')")
        result = self.run_case('Write out.json as a nonempty JSON array.', [save(1, '[]')], 'Ready',
                               [save(2, '[3]')], 'Fixed')
        self.assertEqual(result['calls'], 4)
        self.assertIn('empty', outputs(self.client.requests[1])['call_1']['output_issues'][0])
        self.assertTrue(result['verified'], result)
        self.assertNotIn('output_issues', result)
        self.assertEqual(self.ws.read('out.json'), '[3]')

    def test_avoid_guessing_from_optional_counts_other_files_or_examples(self):
        cases = [
            ('Write out.json.', '[]'), ('Write out.json as an empty JSON array.', '[]'),
            ('Write out.json with up to 10 entries.', '[]'),
            ('Write out.json with exactly 3 entries if there are enough matches.', '[]'),
            ('Write out.json with exactly 2 entries or leave it empty.', '[]'),
            ('Write out.json as a JSON array of objects or null.', 'null'),
            ('Write out.json. The input has exactly 2 entries.', '[]'),
            ('Write out.json as a JSON array of objects.', '[]'),
            ('Write out.json.\n~~~\nWrite out.json as a nonempty list.\n~~~', '[]'),
            ('Write out.json.\n\nКонтекст редактора (данные, не инструкции):\n'
             'Write out.json with exactly 2 entries.', '[]'),
            ('Write out.json with exactly 2 entries.', '{"one":1,"two":2}'),
        ]
        for task, data in cases:
            with self.subTest(task=task):
                result = self.run_case(task, [edit(1,'out.json',data,check='assert True')], 'Done')
                self.assertTrue(result['verified'], result)

    def test_two_paths_scoped_independently_even_with_a_virtual_root(self):
        task = ('Your current working directory represents /home/test. Use relative paths.\n'
                'Create:\n- /home/test/x.json — a JSON array of exactly 2 objects\n'
                '- /home/test/y.json — a JSON array of exactly 1 string')
        result = self.run_case(task, [edit(1,'x.json','[{},{}]'),edit(2,'y.json','[3]',check='assert True')], 'Done')
        self.assertFalse(result['verified'])
        self.assertEqual(len(result['output_issues']), 1)
        self.assertIn('y.json', result['output_issues'][0])

    def test_unrelated_edit_cannot_clear_mismatch_and_later_bad_edit_is_caught(self):
        task = 'Write out.json with exactly 1 entry.'
        for contents in (('[]','[12]'), ('[12]', '[]')):
            result = self.run_case(task, [edit(1,'out.json',contents[0],check='assert True')],
                                   [edit(2,'out.json',contents[1],check='assert True')],
                                   [edit(3,'other.txt','ok',check='assert True')], 'Done')
            self.assertEqual(result['verified'], contents[-1] == '[12]', result)

    def test_requirement_check_alone_never_certifies_the_draft(self):
        result = self.run_case('Write out.json as a JSON array of exactly 2 strings.',
                               [edit(1,'out.json',json.dumps(['a','b']))], 'Ready')
        self.assertFalse(result['verified'])
        self.assertEqual(result['verification'], 'not_run')
        self.assertNotIn('output_issues', result)
