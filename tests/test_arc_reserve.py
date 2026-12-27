"""Metadata checks and synthetic trials only. Never open a real reserve puzzle."""

from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools import arc_reserve as reserve


class ReserveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.out = self.tmp / 'сборка'
        self.network = self.enterContext(patch.object(reserve.base, '_download', side_effect=AssertionError))
        _, self.index, self.manifest = reserve.metadata()

    def test_pins_disjoint_ids_and_rank(self):
        selected = reserve._check_selection(self.index, self.manifest)
        all_ids = {file[:-5] for file, _ in self.index['dev'] + self.index['reserve']}
        evaluated = json.loads((reserve.base._DATA / 'manifest.json').read_bytes())['population_ids']
        self.assertEqual((len(all_ids), len(evaluated)), (1000, 120))
        self.assertTrue(all_ids.isdisjoint(evaluated))
        ranked = sorted(all_ids, key=lambda k: sha256(('rivet-training-v1/' + k).encode()).digest())
        self.assertEqual(selected, ranked[800:824])
        for field in ('positions', 'ranking', 'commit', 'puzzles'):
            altered = deepcopy(self.manifest)
            altered[field] = altered[field][::-1]
            with self.subTest(field=field), self.assertRaises(ValueError):
                reserve._check_selection(self.index, altered)
        for field in ('dev', 'reserve'):
            altered = deepcopy(self.index)
            altered[field].reverse()
            with self.assertRaises(ValueError):
                reserve._check_selection(altered, self.manifest)

    def fixture(self):
        folder = self.tmp / 'synthetic'
        folder.mkdir()
        for i, record in enumerate(self.manifest['puzzles']):
            pair = {'input': [[i % 10]], 'output': [[9 - i % 10]]}
            payload = json.dumps({'train': [pair], 'test': [pair] * (1 + i % 3)}).encode()
            (folder / (record['id'] + '.json')).write_bytes(payload)
            record['sha256'] = sha256(payload).hexdigest()
            self.index['reserve'][i][1] = record['sha256']
        index_raw = json.dumps(self.index).encode()
        self.manifest['index_sha256'] = sha256(index_raw).hexdigest()
        raw = json.dumps(self.manifest).encode()
        meta = self.tmp / 'metadata'
        meta.mkdir()
        (meta / 'index.json').write_bytes(index_raw)
        (meta / 'manifest.json').write_bytes(raw)
        (meta / 'PROVENANCE.txt').write_bytes(b'Synthetic local examples')
        self.enterContext(patch.multiple(reserve, _DATA=meta, _INDEX=sha256(index_raw).hexdigest(),
                                         _MANIFEST=sha256(raw).hexdigest()))
        return folder

    def test_corrupt_metadata_and_last_blob_never_published(self):
        folder = self.fixture()
        for path in (reserve._DATA / 'index.json', reserve._DATA / 'manifest.json',
                     folder / (self.manifest['puzzles'][-1]['id'] + '.json')):
            data = path.read_bytes()
            path.write_bytes(data + b' ')
            with self.subTest(name=path.name), self.assertRaisesRegex(ValueError, 'SHA-256'):
                reserve.build(reserve.base._ROOT, self.out, training=folder)
            self.assertFalse(self.out.exists())
            path.write_bytes(data)
        self.network.assert_not_called()

    def test_freeze_balanced_72_slots_isolated_audit(self):
        folder = self.fixture()
        self.assertEqual(len(reserve.build(reserve.base._ROOT, self.out, training=folder)), 24)
        with self.assertRaises(FileExistsError):
            reserve.build(reserve.base._ROOT, self.out, training=folder)
        self.network.assert_not_called()
        for name in ['rivet/agent.py', 'rivet/grid_search.py', 'bench/driver.py', 'bench/gateway.py', 'bench/scorer.py']:
            self.assertEqual((self.out / name).read_bytes(), (reserve.base._ROOT / name).read_bytes())
        setup = '''
from pathlib import Path
from unittest.mock import patch
from itertools import combinations
import json, sys

def offline(event, args):
    if event.startswith('socket.'):
        raise AssertionError(event)

sys.addaudithook(offline)
sys.path.insert(0, '.')
from tools import arc_compare as c, holdout
'''
        freeze = '''
with patch.object(c.native, 'identity', return_value={p: {'version':'synthetic'} for p in c._PRODUCTS[1:]}):
    plan = c.freeze('../plan')
assert plan['kind'] == 'arc-training-reserve-24-v1'
assert (len(plan['slots']),len(plan['inputs']),sum(plan['inputs'].values())) == (72,24,48)
assert (plan['calls'],plan['seconds'],plan['output'],plan['sent_effort']) == (10,240,8192,None)
orders = [[s['product'] for s in plan['slots'] if s['task']==name] for name in plan['inputs']]
for a,b in combinations(plan['products'],2):
    assert sum(g.index(a)<g.index(b) for g in orders) == 12
clients = Path('../plan/frozen/clients/rivet')
assert {p.relative_to(clients).as_posix() for p in clients.rglob('*') if p.is_file()} == set(holdout._CLIENT)
assert not (clients / 'bench/data').exists()
for task in c._cases()[0].values():
    assert set(task['files']) == {'puzzle.json'}
    public = json.loads(task['files']['puzzle.json'])
    assert all(set(t) == {'input'} for t in public['test'])
assert '801–824' in Path('../plan/report.md').read_text('utf-8')
'''
        audit = '''
a = c.audit('..')
assert a['planned'] == 72 and a['planned_inputs'] == 48 and not a['complete'] and a['valid'] == 0
'''
        env = {k: os.environ[k] for k in ('SYSTEMROOT', 'WINDIR', 'TEMP', 'TMP') if k in os.environ}
        for cwd, code in [(self.out, freeze), (self.tmp / 'plan/frozen', audit)]:
            p = subprocess.run([sys.executable, '-I', '-S', '-B', '-X', 'utf8', '-c', setup + code],
                               cwd=cwd, env=env, capture_output=True, stdin=subprocess.DEVNULL,
                               encoding='utf-8', timeout=30)
            self.assertEqual(p.returncode, 0, p.stderr)


if __name__ == '__main__':
    unittest.main()
