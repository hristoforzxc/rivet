"""Coverage of the retrieval boundary and denominator, without a Git cache."""

import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import placement_data as data, placement_trial as trial
from tools.panel_data import canonical, digest


class InputTests(unittest.TestCase):
    def test_frozen_split_has_no_root_overlap_or_repeated_issue(self):
        raw = (data.DATA / 'placement.json').read_bytes()
        plan = json.loads(raw)
        self.assertEqual(canonical(plan) + b'\n', raw)
        self.assertEqual(digest(plan), trial.PLAN)
        self.assertEqual(plan['baseline'], data.BASE)
        self.assertEqual(plan['sources'], {s: list(v) for s, v in data.SOURCES.items()})
        q = plan['groups']
        self.assertEqual({g: len(v) for g, v in q.items()}, dict(dev=73, science=112, data=99))
        for k in ('key', 'text_sha256'):
            self.assertEqual(len({i[k] for v in q.values() for i in v}), 284)
        for name, items in q.items():
            self.assertEqual({i['repo'] for i in items}, set(data.GROUPS[name][1]))
            self.assertTrue(all(set(i) == {'key', 'repo', 'revision', 'text_sha256'} for i in items))
        dev = {i['repo'] for i in q['dev']}
        self.assertFalse(dev & {i['repo'] for i in q['science'] + q['data']})

    def test_patch_uses_old_paths_without_hunk_content_or_new_files(self):
        patch_text = ('diff --git a/a file.py b/a file.py\n--- a/a file.py\n+++ b/a file.py\n@@ -1 +1 @@\n'
                      '--- a/fake\n+diff --git a/fake b/fake\n'
                      'diff --git a/new.py b/new.py\nnew file mode 100644\n--- /dev/null\n+++ b/new.py\n'
                      'diff --git a/old.py b/renamed.py\nsimilarity index 100%\nrename from old.py\nrename to renamed.py\n'
                      'diff --git a/removed.py b/removed.py\n--- a/removed.py\n+++ /dev/null\n')
        self.assertEqual(data.origins(patch_text), ['a file.py', 'old.py', 'removed.py'])
        self.assertEqual(data.origins('diff --git a/new b/new\n--- /dev/null\n+++ b/new\n'), [])
        for bad in ('', 'diff --git a/x b/x\n--- a/../oops', 'diff --git a/C:/bad b/a', 'diff --git x y'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                data.origins(bad)

    def test_table_filters_modes_sensitive_names_and_large_files(self):
        sha = b'a' * 40
        def item(path, mode=b'100644', size=b'3'):
            return mode + b' blob ' + sha + b' ' + size + b'\t' + path + b'\0'
        content = b''.join(item(str(i).encode() + b'.py') for i in range(13))
        content += item(b'credentials.py') + item(b'.private/x.py') + item(b'link', b'120000')
        content += item(b'big.py', size=b'1200000') + item(b'bin', b'100755')
        with patch.object(data, '_git', return_value=content):
            records = data._tree(None, 'b' * 40)
        self.assertEqual(len(records), 14)
        self.assertEqual(records[-1], ('bin', sha, 3))
        with self.assertRaises(ValueError):
            data._tree(None, '--help')
        with patch.object(data, '_git', return_value=item(b'../other')):
            with self.assertRaises(ValueError):
                data._tree(None, 'b' * 40)

    def test_git_blobs_are_verified_before_utf8_conversion(self):
        for raw, expected in ((b'x\ny', 'x\ny'), (b'\x00\xffa', None), (b'\xfe\xffa', None)):
            sha = hashlib.sha1(b'blob 3\0' + raw).hexdigest().encode()
            good = sha + b' blob 3\n' + raw + b'\n'
            with patch.object(data, '_git', return_value=good):
                self.assertEqual(list(data._blobs(None, {sha: 3})), [(sha, expected)])
            for bad in (good[:-4] + b'bad\n', good + b'extra', good.replace(b'blob 3', b'blob 4')):
                with patch.object(data, '_git', return_value=bad), self.assertRaises(ValueError):
                    list(data._blobs(None, {sha: 3}))

    def test_reject_modified_inputs_and_unknown_repositories(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (tmp / 'swe.parquet').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            list(data.issues(tmp, 'dev'))
        with self.assertRaises(ValueError):
            data.repo_path(tmp, '../other')
        with self.assertRaises(ValueError):
            trial.measure(tmp, 'science', 'dev')

    @unittest.skipUnless('RIVET_PLACEMENT_SOURCE' in os.environ, 'set RIVET_PLACEMENT_SOURCE for pinned data')
    def test_cached_source_and_first_tree(self):
        root = Path(os.environ['RIVET_PLACEMENT_SOURCE'])
        self.assertEqual(digest(data.protocol(root)), trial.PLAN)
        issue = next(data.issues(root, 'dev'))
        trees = data.Trees(root)
        files, key = trees.read(issue)
        self.assertEqual(len(files), 1503)
        self.assertEqual((files, key), trees.read(issue))
        self.assertEqual(len(data.targets(root, 'dev')), 73)


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.files = {f'src/{i}.py': 'pass\n' for i in range(32)}
        self.files['src/last.py'] = 'def post_invoice(): return 528746\n'

    def test_real_snapshot_with_single_scan_and_no_other_inputs(self):
        with patch.object(data, 'targets', side_effect=AssertionError), patch.object(trial.agent, 'Client', side_effect=AssertionError):
            r = trial.predict(self.files, 'Repair post_invoice()')
        self.assertEqual(r['paths'], ['src/last.py'])
        self.assertEqual((r['status'], r['scans'], r['ast_files']), ('ok', 1, 1))
        self.assertNotIn('528746', str(r))

    def test_deadline_and_crash_count_as_misses(self):
        ticks = iter([0, 10])
        timeout = trial.predict(self.files, 'Inspect src/last.py', lambda: next(ticks))
        self.assertEqual(timeout['status'], 'timeout')
        with patch.object(trial.agent, '_initial', side_effect=RuntimeError('sensitive')):
            error = trial.predict(self.files, 'Do work')
        self.assertEqual(error['status'], 'error:RuntimeError')
        rows = [dict(r, targets=['src/last.py']) for r in (timeout, error)]
        rows += [dict(status='ok', paths=['x', 'y'], targets=['y', 'z']), dict(status='ok', paths=['x'], targets=[])]
        self.assertEqual(trial.counts(rows), dict(total=4, hit1=0, hit3=1, hit5=1, mrr=.125, all5=0, empty=2, errors=2))

    def test_unknown_and_repeated_hints_or_source_content_are_rejected(self):
        valid = {'path': 'src/last.py'}
        for rows in ([valid, valid], [{'path': '../bad'}], [dict(valid, body='pass')], [dict(valid, line=0)],
                     [dict(valid, definitions=[{'name': 'post_invoice', 'read_offset': -1}])]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                trial._check_hints(dict(total_files=len(self.files), related=rows), self.files)

    def test_grader_does_not_drop_questions_or_make_new_only_targets_hits(self):
        result = dict(group='dev', records=[dict(key='a', paths=['a.py'], status='ok')])
        with patch.object(data, 'targets', return_value={'a': [], 'b': ['b.py']}):
            with self.assertRaises(ValueError):
                trial.grade(None, result)
        with patch.object(data, 'targets', return_value={'a': []}):
            scored = trial.grade(None, result)
            self.assertEqual(trial.counts(scored['records'])['all5'], 0)
        self.assertNotIn('targets', result['records'][0])
