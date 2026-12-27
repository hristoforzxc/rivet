"""Check tabular previews against the bytes exposed by the real workspace."""

import json
from pathlib import Path
import tempfile
import unittest

from rivet import agent
from rivet.workspace import Workspace
from test_agent import call, edit, outputs, Script
from test_python_efficiency import snapshot


class TabularContext(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.ws = Workspace(self.root)
        self.data = 'id,quantity,comment\r\n' + ''.join(f'{i},1,"две\r\nстроки"\r\n' for i in range(800))
        self.name = 'a.csv'
        (self.root / self.name).write_bytes(self.data.encode())

    def test_full_script_instead_of_thousands_of_raw_cells(self):
        script = 'def load(): return 4\n' + '# details\n' * 1200
        (self.root / 'z.py').write_bytes(script.encode())
        client = Script([call(1, 'read', path=self.name, offset=0)], 'Checked')
        agent.solve(self.ws, 'Inspect this directory.', client=client, execute=True)
        first = snapshot(client.requests[0])
        self.assertEqual(first['contents'], {'z.py': script})
        preview = first['data_previews'][self.name]
        self.assertEqual(preview['total_chars'], len(self.data))
        self.assertEqual(preview['prefix'], self.data[:preview['next_offset']])
        self.assertEqual(len(preview['prefix'].splitlines()), 4)
        self.assertEqual(outputs(client.requests[1])['call_1']['text'], self.data[:agent._PAGE_CHARS])
        self.assertEqual(self.ws.read(self.name), self.data)

    def test_no_partial_preview_in_static_mode_or_small_table(self):
        client = Script('Checked')
        agent.solve(self.ws, 'Inspect this folder.', client=client)
        self.assertEqual(snapshot(client.requests[0])['contents'][self.name], self.data)
        (self.root / 'small.tsv').write_bytes(b'a\tb\n1\t2\n')
        client = Script('Checked')
        agent.solve(self.ws, 'Show tables.', client=client, execute=True)
        self.assertEqual(snapshot(client.requests[0])['contents']['small.tsv'], 'a\tb\n1\t2\n')

    def test_no_cut_off_record_is_used_for_an_actual_calculation(self):
        client = Script([edit(1, 'stats.py', 'from pathlib import Path\nimport csv\n'
                              'with Path("a.csv").open(encoding="utf8", newline="") as stream:\n'
                              '    total=sum(int(r["quantity"]) for r in csv.DictReader(stream))\n',
                              check='from stats import total\nassert total == 800')], 'Done')
        result = agent.solve(self.ws, 'Calculate the total in stats.py', execute=True, client=client, limit=2)
        self.assertTrue(result['verified'])
        self.assertEqual((self.root / self.name).read_bytes(), self.data.encode())

    def test_tall_and_wide_inputs_have_one_budget_and_no_pinned_background_reads(self):
        for i in range(7):
            (self.root / f'file{i}.jsonl').write_bytes(('"' + 'а'*11000 + '"\n').encode())
        (self.root / 'private-key.csv').write_bytes(self.data.encode())
        client = Script([edit(1, 'left.py', 'a = 4\n'), edit(2, 'right.py', 'b = 6\n')], 'Done')
        agent.solve(self.ws, 'Stage two files', client=client, execute=True, limit=3)
        for req in client.requests:
            src = snapshot(req)
            self.assertNotIn('private-key.csv', str(src))
            self.assertEqual(len(src['data_previews']), 4)
            self.assertLessEqual(len(agent._json(src['data_previews'])), 4000)
            self.assertLessEqual(max(len(p['prefix']) for p in src['data_previews'].values()), 800)
        self.assertIn('Current staged snapshot', client.requests[-1]['input'][0]['content'])

    def test_review_keeps_changed_data_and_does_not_authorize_a_concurrent_overwrite(self):
        client = Script([edit(1, self.name, 'id,quantity,comment\r\n0,5,ok\r\n'),
                         edit(2, 'new.py', 'x=6')], 'Staged')
        agent.solve(self.ws, 'Stage both files', execute=True, client=client, limit=3)
        current = snapshot(client.requests[-1])
        self.assertIn('0,5,ok', current['contents'][self.name])
        self.assertNotIn(self.name, current.get('data_previews', {}))
        self.assertEqual((self.root / self.name).read_bytes(), self.data.encode())
