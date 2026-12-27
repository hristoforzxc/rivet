"""Offline second-sample selection and synthetic ARC protocol tests."""

from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools import arc_holdout as builder


_IDS = ['5dbc8537', '97d7923e', '3a25b0d8', 'cb2d8a2c', 'b99e7126', 'de809cff', '7b3084d4', 'dfadab01']


def _digest_tree(root):
    return {p.relative_to(root).as_posix(): sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}


class ArcHoldoutTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.dest = self.folder / 'сборка'
        self.first = (builder._ROOT / 'bench/data/arc/manifest.json').read_bytes()
        self.manifest = json.loads((builder._DATA / 'manifest.json').read_bytes())
        self.fetch = self.enterContext(patch.object(builder, '_download', side_effect=AssertionError('No network')))

    def test_reproduce_rank_using_only_names_and_old_manifest(self):
        self.assertEqual(builder._selection(self.manifest, self.first), _IDS)
        ids = self.manifest['population_ids']
        self.assertEqual(len(ids), 120)
        first = {item['id'] for item in json.loads(self.first)['puzzles']}
        self.assertTrue(first.isdisjoint(_IDS))
        ordered = sorted(set(ids) - first, key=lambda name: sha256(name.encode('ascii')).digest())
        self.assertEqual(len(ordered), 112)
        self.assertEqual(ordered[:8], _IDS)
        self.assertEqual(builder._lines(ordered), '375e93ad662f810078e588e6748ba12f08cf91ec5ba77c1804c29924e9c13db9')
        for key in ('population_ids', 'excluded', 'puzzles'):
            altered = deepcopy(self.manifest)
            altered[key].reverse()
            with self.subTest(key=key), self.assertRaises(ValueError):
                builder._selection(altered, self.first)
        with self.assertRaises(ValueError):
            builder._selection(self.manifest, self.first + b' ')

    def test_third_sample_excludes_all_sixteen_without_looking_at_outcomes(self):
        m = json.loads((builder._CONFIRM_DATA / 'manifest.json').read_bytes())
        second = (builder._DATA / 'manifest.json').read_bytes()
        ids = builder._selection(m, self.first, second)
        self.assertEqual(len(ids), 8)
        self.assertTrue(set(ids).isdisjoint(_IDS))
        self.assertEqual(len(m['excluded']), 16)
        self.assertEqual(builder._lines(ids), '30ec6c2f088cb278ec64fc4647729fe49ac5e1ef30d3cd411f396c64e0a1b690')
        for old in (None,second+b' '):
            with self.assertRaises(ValueError):
                builder._selection(m, self.first, old)
        self.assertEqual(builder.build(builder._ROOT, self.dest, confirmation=True), ids)
        self.assertEqual(sha256((self.dest/'bench/data/arc/manifest.json').read_bytes()).hexdigest(),
                         builder._CONFIRM_MANIFEST)
        self.assertIn('arc-agi-2-public-confirmation-8', (self.dest/'tools/arc_compare.py').read_text('utf-8'))
        self.fetch.assert_not_called()

    def test_reproducible_minimal_source_does_not_overwrite(self):
        self.assertEqual(builder.build(builder._ROOT, self.dest), _IDS)
        second = self.folder / 'other'
        builder.build(builder._ROOT, second)
        files = _digest_tree(self.dest)
        self.assertEqual(files, _digest_tree(second))
        prefix = 'bench/data/arc/'
        self.assertEqual({k.removeprefix(prefix) for k in files if k.startswith(prefix)},
                         {'manifest.json', 'PROVENANCE.txt', 'LICENSE', *['evaluation/' + k + '.json' for k in _IDS]})
        self.assertEqual(files[prefix + 'manifest.json'], builder._MANIFEST)
        self.assertEqual({k.split('/')[0] for k in files}, {'bench', 'rivet', 'tools'})
        self.assertNotIn('tools/arc_holdout.py', files)
        for name in ('rivet/agent.py', 'rivet/__init__.py', 'bench/study.py', 'tools/holdout.py'):
            self.assertEqual(files[name], sha256((builder._ROOT / name).read_bytes()).hexdigest())
        with self.assertRaises(FileExistsError):
            builder.build(builder._ROOT, self.dest)
        self.assertEqual(files, _digest_tree(self.dest))
        self.fetch.assert_not_called()

    def test_corrupt_blobs_and_manifest_do_not_publish_any_output(self):
        cache = self.folder / 'data'
        shutil.copytree(builder._DATA, cache)
        with patch.object(builder, '_DATA', cache):
            for file in ('manifest.json', 'LICENSE', 'evaluation/' + _IDS[0] + '.json'):
                path = cache / file
                raw = path.read_bytes()
                path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
                with self.subTest(file=file), self.assertRaisesRegex(ValueError, 'SHA-256'):
                    builder.build(builder._ROOT, self.dest)
                self.assertFalse(self.dest.exists())
                path.write_bytes(raw)

    def test_rejects_wrong_revision_incomplete_tree_and_wrong_blob_metadata(self):
        m = self.manifest
        commit = {'sha': m['commit'], 'tree': {'sha': m['tree']}}
        entries = [dict(path='data/evaluation/' + id_ + '.json', type='blob') for id_ in m['population_ids']]
        entries.append(dict(path='LICENSE', sha='0' * 40, size=m['license_file']['size'], type='blob'))
        tree = dict(sha=m['tree'], truncated=False, tree=entries)
        for rev, info in [(dict(commit, sha='wrong'), tree), (commit, dict(tree, truncated=True)),
                          (commit, dict(tree, tree=entries[1:])), (commit, tree)]:
            self.fetch.side_effect = [json.dumps(rev), json.dumps(info)]
            with self.assertRaises(ValueError):
                builder.build(builder._ROOT, self.dest, upstream=True)
            self.assertFalse(self.dest.exists())

    def test_source_version_is_selected_without_importing_or_editing_checkout(self):
        checkout = self.folder / 'checkout'
        for name, _ in builder._sources(builder._ROOT, self.manifest):
            path = checkout / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(builder._ROOT / name, path)
        first = checkout / 'bench/data/arc/manifest.json'
        first.parent.mkdir(parents=True)
        first.write_bytes(self.first)
        version = checkout / 'rivet/__init__.py'
        version.write_text("__version__ = 'newer-test-version'", encoding='utf-8')
        (checkout / 'rivet/agent.py').write_text("raise AssertionError('must not import')", encoding='utf-8')
        before = _digest_tree(checkout)
        builder.build(checkout, self.dest)
        self.assertEqual((self.dest / 'rivet/__init__.py').read_bytes(), version.read_bytes())
        self.assertEqual(_digest_tree(checkout), before)
        (checkout / 'tools/arc_compare.py').write_text('# incompatible', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'ARC'):
            builder.build(checkout, self.folder / 'refused')
        self.assertFalse((self.folder / 'refused').exists())

    def test_generated_protocol_freezes_and_audits_synthetic_records_offline(self):
        builder.build(builder._ROOT, self.dest)
        # Replace the eight opaque blobs before running the protocol. No actual grids are parsed here.
        data = self.dest / 'bench/data/arc'
        for i, item in enumerate(self.manifest['puzzles']):
            pair = {'input': [[i]], 'output': [[9 - i]]}
            raw = json.dumps({'train': [pair], 'test': [pair] * (1 + i % 2)}).encode('ascii')
            (data / 'evaluation' / (item['id'] + '.json')).write_bytes(raw)
            item['sha256'] = sha256(raw).hexdigest()
        raw = json.dumps(self.manifest).encode('ascii')
        (data / 'manifest.json').write_bytes(raw)
        arc = self.dest / 'bench/arc.py'
        arc.write_bytes(arc.read_bytes().replace(builder._MANIFEST.encode(), sha256(raw).hexdigest().encode()))
        setup = '''
import json, sys
from pathlib import Path
from unittest.mock import patch

def offline(event, args):
    if event.startswith('socket.'):
        raise AssertionError(event)

sys.addaudithook(offline)
sys.path.insert(0, '.')
from tools import arc_compare as compare, holdout
'''
        freeze = '''
with patch.object(compare.native, 'identity', return_value={'freehand': {'version': 'fixture'},
                                                           'opencode': {'version': 'fixture'}}):
    plan = compare.freeze('../plan')
assert plan['kind'] == 'arc-agi-2-public-holdout-8'
assert len(plan['slots']) == 24 and len(plan['inputs']) == 8 and sum(plan['inputs'].values()) == 12
client = Path('../plan/frozen/clients/rivet')
assert {p.relative_to(client).as_posix() for p in client.rglob('*') if p.is_file()} == set(holdout._CLIENT)
assert not (client / 'bench/data').exists() and not (client / 'bench/arc.py').exists()
tasks, targets = compare._cases()
for case in tasks.values():
    assert set(case['files']) == {'puzzle.json'}
    assert all(set(pair) == {'input'} for pair in json.loads(case['files']['puzzle.json'])['test'])
assert 'SHA-256' in Path('../plan/report.md').read_text(encoding='utf-8')
'''
        audit = '''
result = compare.audit('..')
assert result['planned_inputs'] == 12 and result['planned'] == 24 and result['matched'] == 0
assert result['complete'] is False and result['valid'] == 0
'''
        env = {k: os.environ[k] for k in ('SYSTEMROOT', 'WINDIR', 'TEMP', 'TMP') if k in os.environ}
        for cwd, script in [(self.dest, freeze), (self.folder / 'plan/frozen', audit)]:
            child = subprocess.run([sys.executable, '-I', '-S', '-B', '-X', 'utf8', '-c', setup + script],
                                   cwd=cwd, env=env, capture_output=True, stdin=subprocess.DEVNULL,
                                   encoding='utf-8', timeout=30)
            self.assertEqual(child.returncode, 0, child.stderr)


if __name__ == '__main__':
    unittest.main()
