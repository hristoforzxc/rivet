"""Replay the guide in a real CLI, replacing only the model transport."""
import csv
import io
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rivet import cli
from rivet.agent import _outputs
from rivet.workspace import Workspace
from tests.test_agent import Script, call, outputs


ROOT = Path(__file__).resolve().parents[1]
FILES = ('summary.json', 'summary.csv')
WINDOWS = [('Маяк', 4), ('Вега', 5), ('Луч', 3)]
COMPUTE = """import csv, json
from datetime import datetime
from main import PASSES, MIN_ANGLE, visible_windows
rows = []
for name, time, angles in PASSES:
    for window in visible_windows(datetime.strptime(time, '%H:%M'), angles, MIN_ANGLE):
        rows.append(dict(name=name, minutes=int((window.end - window.start).total_seconds() // 60)))
with open('summary.json', 'w', encoding='utf-8') as f:
    json.dump(rows, f, ensure_ascii=False)
with open('summary.csv', 'w', encoding='utf-8', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=['name', 'minutes'])
    writer.writeheader()
    writer.writerows(rows)
"""
VERIFY = """import csv, json
with open('summary.csv', encoding='utf-8', newline='') as f:
    table = [(r['name'], int(r['minutes'])) for r in csv.DictReader(f)]
with open('summary.json', encoding='utf-8') as f:
    assert table == [(r['name'], r['minutes']) for r in json.load(f)]
assert sum(duration for _, duration in table) == 12
"""


class OrbitGuideTest(unittest.TestCase):
    def test_multiline_example_writes_only_on_apply_and_undo_restores_original_project(self):
        guide = (ROOT / 'GUIDE.md').read_text(encoding='utf-8')
        example = guide.split('## Проверки и выходные файлы\n', 1)[1].split('~~~text\n', 1)[1].split('\n~~~', 1)[0]
        with TemporaryDirectory() as tmp:
            project = Path(tmp) / 'orbit'
            shutil.copytree(ROOT / 'examples' / 'orbit', project, ignore=shutil.ignore_patterns('__pycache__'))
            def files():
                return {p.relative_to(project).as_posix(): p.read_bytes() for p in project.rglob('*') if p.is_file()}

            before = files()
            self.assertEqual(_outputs(Workspace(project), example), FILES)
            stages = {}

            class Terminal(io.StringIO):
                def isatty(self):
                    return True

                def readline(self, *args):
                    value = super().readline(*args)
                    if value.strip() in ('/apply', '/undo', '/q'):
                        stages[value.strip()] = files()
                    return value

            source = Terminal('/mode check\n/multi\n' + example + '\n/send\n/diff\n/checks\n/apply\n/undo\n/q\n')
            model = Script([call(1, 'generate_all', code=COMPUTE, check=VERIFY)], 'Готово.')
            out, err = Terminal(), Terminal()
            with patch('rivet.agent.Client', return_value=model), patch.multiple(sys, stdin=source, stdout=out, stderr=err):
                result = cli.main(['-C', str(project)])
            self.assertEqual((result, err.getvalue()), (0, ''), out.getvalue())
            self.assertEqual(len(model.requests), 2, out.getvalue())
            self.assertIn('generate_all', [tool['name'] for tool in model.requests[0]['tools']])
            observation = outputs(model.requests[-1])['call_1']
            self.assertTrue(observation['ok'], observation)
            self.assertEqual(observation['completed'], list(FILES))
            self.assertEqual(stages['/apply'], before)
            saved = stages['/undo']
            self.assertEqual(set(saved) - set(before), set(FILES))
            self.assertEqual(json.loads(saved[FILES[0]]), [dict(name=n, minutes=t) for n, t in WINDOWS])
            lines = list(csv.reader(io.StringIO(saved[FILES[1]].decode())))
            self.assertEqual(lines, [['name', 'minutes'], *[[n, str(t)] for n, t in WINDOWS]])
            self.assertEqual(stages['/q'], before)
            self.assertEqual(files(), before)
            self.assertIn('Последняя запись отменена', out.getvalue())
