"""The model may use fitted rules as data only in a new, explicitly requested artifact."""

import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rivet import rewrite_task, rewrites
from rivet.agent import solve
from rivet.workspace import Workspace
from test_agent import Script, call, outputs


TASK = ('Infer the ordered rules of the sound changes using the pairs in words.tsv. '
        'Any vowel (ae) belongs to class V. Use C for consonants.\n'
        'Create result.json and order.txt.')
GENERATE = """from pathlib import Path
import json
Path('result.json').write_text(json.dumps(inferred_rules))
Path('order.txt').write_text(' '.join(record['source'] for record in inferred_rules))
"""
CHECK = """from pathlib import Path
import json
assert 'inferred_rules' not in globals()
items = json.loads(Path('result.json').read_text())
assert Path('order.txt').read_text() == 'b'
assert items == [dict(source='b', target='d', left='V', right='V')], items
"""


class RewriteIntegration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.table = self.root / 'words.tsv'
        self.rows = []
        for a, b, c in itertools.product('abced', repeat=3):
            result = 'd' if a in 'ae' and b == 'b' and c in 'ae' else b
            self.rows.append((a+b+c, a+result+c))
        self.data = 'source\ttarget\r\n' + ''.join(a + '\t' + b + '\r\n' for a, b in self.rows)
        self.table.write_bytes(self.data.encode())
        self.ws = Workspace(self.root)

    def run_agent(self, *turns, task=TASK, execute=True, seconds=90):
        self.script = Script(*turns)
        self.events = []
        result = solve(self.ws, task, client=self.script, execute=execute, limit=len(turns),
                       seconds=seconds, emit=self.events.append)
        raw = self.script.requests[0]['input'][-2]['content'].split('\n', 1)[1]
        self.initial = json.loads(raw)
        return result

    def test_records_are_supplied_to_generation_and_never_to_its_check(self):
        result = self.run_agent([call(1, 'generate_all', code=GENERATE, check=CHECK)], 'Created both.')
        self.assertTrue(result['verified'], result)
        self.assertEqual(result['rewrite_proposal'], dict(exact=125, total=125, limited=False, rules=1))
        note = self.initial['rewrite_search']
        self.assertEqual(note['classes'], {'V': 'ae', 'C': 'bcd'})
        self.assertEqual(note['ordered_rows'], [['b', 'd', 'V', 'V']])
        self.assertEqual(note['columns'], ['source', 'target', 'left', 'right'])
        self.assertEqual(self.ws.read('order.txt'), 'b')
        self.assertEqual(list(self.root.iterdir()), [self.table])
        self.assertIn('inferred_rules', self.script.requests[0]['instructions'])
        self.assertIn('rewrite_fit', {e['kind'] for e in self.events})
        self.ws.apply()
        self.assertEqual(self.table.read_bytes(), self.data.encode())
        self.ws.undo()
        self.assertEqual(list(self.root.iterdir()), [self.table])

    def test_no_implicit_verification_or_writes_from_a_perfect_match(self):
        result = self.run_agent('Ok', 'No files')
        self.assertIn('rewrite_search', self.initial)
        self.assertFalse(result['verified'])
        self.assertFalse(self.ws.changes())
        result = self.run_agent([call(1, 'generate_all', code=GENERATE, check=None)], 'Ok')
        self.assertFalse(result['verified'])
        self.assertEqual(result['verification'], 'not_run')

    def test_budget_and_user_prohibitions_avoid_search(self):
        with patch.object(rewrites, 'learn') as search:
            for task, execute, budget in [
                (TASK, False, 90), ('Do not execute code.\n' + TASK, True, 90),
                ('Read-only.\n' + TASK, True, 90), (TASK, True, 5),
                ('Export words.tsv.\nCreate result.json.', True, 90),
                (TASK.replace('words.tsv', 'missing-words.tsv'), True, 90),
                (TASK.partition('Create')[0], True, 90),
            ]:
                with self.subTest(task=task, seconds=budget):
                    self.run_agent('Ok', 'Ok', task=task, execute=execute, seconds=budget)
                    self.assertNotIn('rewrite_search', self.initial)
            self.run_agent('Ok')
            search.assert_not_called()

    def test_changed_pair_table_blocks_use_of_the_old_rules(self):
        def response(_):
            self.table.write_bytes((self.data + 'x\tx\n').encode())
            return [call(1, 'generate_all', code=GENERATE, check=CHECK)]
        result = self.run_agent(response, 'Source changed')
        self.assertFalse(result['verified'])
        self.assertNotIn('rewrite_proposal', result)
        self.assertIn('changed', outputs(self.script.requests[1])['call_1']['error'])
        self.assertFalse(self.ws.changes())

    def test_table_must_still_match_when_copying_inputs(self):
        actual = self.ws.check
        def race(*a, **kwargs):
            self.table.write_bytes((self.data + 'xx\txx\n').encode())
            return actual(*a, **kwargs)
        with patch.object(self.ws, 'check', side_effect=race):
            result = self.run_agent([call(1, 'generate_all', code=GENERATE, check=CHECK)], 'Stale')
        self.assertFalse(result['verified'])
        self.assertFalse(self.ws.changes())
        self.assertIn('error', outputs(self.script.requests[1])['call_1'])

    def test_ambiguous_malformed_and_conflicting_pairs_fall_back_to_standard_tools(self):
        (self.root / 'second.csv').write_text(self.data.replace('\t', ','))
        self.run_agent('Ok', 'Ok', task=TASK.replace('words.tsv', 'words.tsv and second.csv'))
        self.assertNotIn('rewrite_search', self.initial)
        for content in (self.data+'aaa\txx\n', self.data+'xy\txzz\n', self.data+'a\tb\tc\n',
                        self.data+'"x\ty\n', 'x\ty\n'*30, self.data+'x'*130000):
            with self.subTest(size=len(content)):
                self.table.write_bytes(content.encode())
                self.run_agent('Ok', 'Ok')
                self.assertNotIn('rewrite_search', self.initial)

    def test_explicit_alphabet_and_bom_in_russian_request(self):
        (self.root / 'пары.csv').write_bytes(('\ufeff' + self.data.replace('\t', ',')).encode())
        task = 'Восстанови порядок замен по примерам из пары.csv. Гласные (ae).\nСоздай файл ключ.json.'
        self.run_agent('Ok', 'Ok', task=task)
        self.assertEqual(self.initial['rewrite_search']['exact'], 125)
        self.assertEqual(rewrite_task._classes('vowels (ae), vowels (xy)', self.rows), {})
        self.assertEqual(rewrite_task._classes('vowels (ae)', [('ab', 'aV')]), {})

    def test_generation_payload_is_data_and_unavailable_in_regular_checks(self):
        record = dict(source='"', target='\\', left='x\nraise Exception()', right='β')
        result = self.ws.check("import json\nopen('out.json', 'w').write(json.dumps(inferred_rules))",
                               inferred_rules=[record], capture='out.json', verify=True)
        self.assertTrue(result['ok'], result)
        self.assertEqual(json.loads(result['artifact']), [record])
        for options in [dict(), dict(capture='out.json', question='task'), dict(capture='out.json', verify=False)]:
            with self.assertRaises(ValueError):
                self.ws.check('pass', inferred_rules=[record], **options)
        for invalid in ([], {}, 'literal', [{}]*65, [dict(data='1'*40960)]):
            with self.assertRaises(ValueError):
                self.ws.check('pass', inferred_rules=invalid, capture='file', verify=True)
