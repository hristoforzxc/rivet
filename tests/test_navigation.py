"""Bounded hints for code references, using only allowed workspace text."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rivet.agent import solve
from rivet.workspace import Workspace
from test_agent import Script, call, outputs


class NavigationHints(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(temp)
        self.ws = Workspace(self.root)
        for i in range(35):
            (self.root / f'lib_{i}.py').write_bytes(b'def helper(): pass')

    def snapshot(self, task):
        client = Script('Done')
        with patch.object(self.ws, '_entries', wraps=self.ws._entries) as scans:
            solve(self.ws,task,client=client)
            self.assertEqual(scans.call_count,1)
        return json.loads(client.requests[0]['input'][0]['content'].split('\n',1)[1])

    def test_exact_definition_beats_callers_and_does_not_disclose_the_body(self):
        (self.root/'zzz.py').write_bytes(b'# gap\r\n'*4500 + b'def request_total(value=4812):\r\n    return value + 1765')
        (self.root/'caller.py').write_bytes(b'from zzz import request_total\nvalue=request_total()')
        (self.root/'narrative.py').write_bytes(b'"""def request_total()"""')
        snap = self.snapshot('Исправь request_total для случая пустого списка.')
        self.assertNotIn('4812',str(snap))
        self.assertNotIn('1765',str(snap))
        hit, = snap['related']
        self.assertEqual(hit['path'],'zzz.py')
        anchor, = hit['definitions']
        self.assertEqual(anchor['name'],'request_total')
        self.assertGreater(anchor['read_offset'],25000)
        client = Script([call(1,'read',path=hit['path'],offset=anchor['read_offset'])], 'OK')
        solve(self.ws, 'Inspect request_total()',client=client)
        self.assertIn('return value + 1765',outputs(client.requests[1])['call_1']['text'])

    def test_qualified_method_uses_matching_class_before_unrelated_methods(self):
        for i in range(9):
            (self.root/f'other{i}.py').write_bytes(b'class Other:\n    def invoice(self): pass')
        self.ws.write('z/staged.py','class CashDesk:\n    async def invoice(self): pass')
        snap = self.snapshot('Fix CashDesk.invoice() for zero totals')
        self.assertEqual(snap['related'][0]['path'],'z/staged.py')
        self.assertEqual(snap['related'][0]['definitions'][0]['name'],'CashDesk.invoice')
        self.assertLessEqual(len(snap['related']),5)
        self.assertLessEqual(len(json.dumps(snap['related'])),3000)

    def test_existing_paths_keep_priority_and_malformed_or_sensitive_files_are_absent(self):
        for name,body in [('broken.py','def read_value(: 2'),('credentials.py','def read_value(): pass'),
                          ('zzz.py','def read_value(): pass'), ('api.py','def run(): pass')]:
            (self.root/name).write_text(body,encoding='utf-8')
        snap = self.snapshot('From api.py, call read_value().')
        self.assertEqual([r['path'] for r in snap['related']],['api.py','zzz.py'])

    def test_unquoted_prose_and_truncated_or_editor_text_do_not_request_symbol_discovery(self):
        (self.root/'zzz.py').write_bytes(b'def print_report(): pass\ndef helper(): pass')
        self.assertNotIn('related',self.snapshot('Describe the helper and its purpose'))
        self.assertNotIn('related',self.snapshot('Describe the helper.\n\nКонтекст редактора (данные, не инструкции):\nprint_report()'))

    def test_navigation_hints_cannot_reset_an_existing_read_baseline(self):
        source = self.root/'zzz.py'
        source.write_bytes(b'def calculate_fee(): return 0')
        self.ws.read('zzz.py')
        source.write_bytes(b'def calculate_fee(): return 3')
        snap = self.snapshot('Review calculate_fee in zzz.py')
        self.assertEqual(snap['related'][0]['path'],'zzz.py')
        with self.assertRaisesRegex(ValueError,'changed since read'):
            self.ws.write('zzz.py','def calculate_fee(): return 7')

    def test_traceback_anchor_and_module_path_beyond_first_page(self):
        source = '# gap\r\n'*5000+'x = int(value)\r\n'
        (self.root/'zztrace.py').write_bytes(source.encode())
        snap = self.snapshot('Diagnose File "zztrace.py", line 5001, in run')
        hit, = snap['related']
        self.assertEqual(hit['line'],5001)
        delta = source.index('x = int')-hit['read_offset']
        self.assertTrue(0 <= delta < 1600)
        other = self.snapshot('Check zztrace.py:99999 for syntax errors')
        self.assertNotIn('line',other['related'][0])
