import base64
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zlib

from bench import coding_eval as lcb


def compressed(data):
    return base64.b64encode(zlib.compress(data)).decode()


def encode(cases, framed=True):
    text = json.dumps(cases).encode()
    body = b'X' + len(text).to_bytes(4, 'little') + text + b'\x94.'
    frame = b'\x95' + len(body).to_bytes(8, 'little') if framed else b''
    return compressed(b'\x80\x04' + frame + body)


def sample(platform, difficulty, n):
    functional = platform == 'leetcode'
    kind = 'functional' if functional else 'stdin'
    public = [dict(testtype=kind, input='3', output='6')]
    private = [dict(testtype=kind, input='12778', output='25556')]
    return dict(platform=platform, difficulty=difficulty, question_id=str(n),
                question_content='Double the number.',
                starter_code='class Solution:\n    def double(self, n: int) -> int:' if functional else '',
                metadata=json.dumps({'func_name': 'double'} if functional else {}),
                public_test_cases=json.dumps(public), private_test_cases=encode(private, framed=functional))


class LiveCodeBenchTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.work = self.root / 'submission'
        self.work.mkdir()
        self.source = self.root / 'test6.jsonl'
        rows = [sample(platform, difficulty, n) for n, (platform, difficulty) in enumerate(lcb._ORDER * 4)]
        self.data = b'\n'.join(json.dumps(row).encode() for row in rows)
        self.source.write_bytes(self.data)
        self.enterContext(patch.object(lcb, 'SHA256', hashlib.sha256(self.data).hexdigest()))
        self.enterContext(patch.object(lcb, '_SIZE', len(self.data)))
        self.addCleanup(lcb._index.cache_clear)

    def test_seed_order_is_prefix_stable_and_balanced(self):
        full = lcb.jobs(self.source, count=24)
        for count in (6, 12, 18, 24):
            self.assertEqual(full[:count], lcb.jobs(self.source, count))
            rows = lcb.audit(self.source, count)
            groups = Counter((row['platform'], row['difficulty']) for row in rows)
            self.assertEqual(groups, dict.fromkeys(lcb._ORDER, count // 6))
            self.assertEqual([job['id'] for job in full[:count]], [row['id'] for row in rows])
            self.assertTrue(all(row['public'] == row['private'] == 1 for row in rows))
        self.assertEqual(len({job['id'] for job in full}), 24)
        self.assertNotEqual(full, lcb.jobs(self.source, 24, seed='alternate'))
        self.assertGreater(lcb._index.cache_info().hits, 0)
        for count in (True, -1, 0, 25, 1.0):
            with self.assertRaises(ValueError):
                lcb.jobs(self.source, count)
        with self.assertRaises(ValueError):
            lcb.jobs(self.source, seed='')

    def test_public_jobs_expose_full_statement_and_interface_only(self):
        for job in lcb.jobs(self.source):
            self.assertEqual(job.keys(), {'id', 'prompt', 'files'})
            self.assertEqual(job['files'], {})
            self.assertIn('solution.py', job['prompt'])
            self.assertIn('Double the number.', job['prompt'])
            if 'leetcode' in job['id']:
                self.assertIn('def double(self, n: int) -> int:', job['prompt'])
            else:
                self.assertIn('stdin', job['prompt'])
                self.assertIn('stdout', job['prompt'])
            self.assertNotIn('12778', str(job))
            self.assertNotIn('25556', str(job))
            job['files']['leak'] = 'changed'
        self.assertTrue(all(not job['files'] for job in lcb.jobs(self.source)))

    def test_download_is_explicit_atomic_and_hash_checked(self):
        path = self.root / 'copy' / 'shard'
        with patch('urllib.request.urlopen', return_value=io.BytesIO(self.data)) as connect:
            lcb.fetch(path)
            lcb.fetch(path)
            connect.assert_called_once_with(lcb.URL, timeout=90)
        self.assertEqual(path.read_bytes(), self.data)
        for damaged in (b'X' + self.data[1:], self.data + b'!'):
            destination = self.root / 'damaged'
            with patch('urllib.request.urlopen', return_value=io.BytesIO(damaged)), self.assertRaises(ValueError):
                lcb.fetch(destination)
            self.assertFalse(destination.exists())
        self.source.write_bytes(b'bad')
        with self.assertRaises(ValueError):
            lcb.fetch(self.source)
        self.assertEqual(self.source.read_bytes(), b'bad')

    def test_tamper_unknown_task_and_shared_workspace_are_not_agent_failures(self):
        with self.assertRaises(ValueError):
            lcb.grade(self.source, 'unknown', self.work)
        with self.assertRaises(ValueError):
            lcb.grade(self.source, 'lcb6-atcoder-0', self.root)
        item = lcb._entries(self.source)['lcb6-atcoder-0']
        self.source.write_bytes(b'x' + self.data[1:])
        with self.assertRaisesRegex(ValueError, 'record changed'):
            lcb._record(self.source, item)
        lcb._index.cache_clear()
        with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
            lcb.jobs(self.source)

    def test_decoder_only_accepts_the_pinned_string_envelope(self):
        data = [{'v': 'строка'}]
        for framed in (True, False):
            self.assertEqual(lcb._private(encode(data, framed)), data)
        valid = zlib.decompress(base64.b64decode(encode(data)))
        for invalid in (valid[:2] + b'c' + valid[3:], valid[:3] + b'\x00' * 8 + valid[11:],
                        valid[:-1], valid + b'!', valid[:11] + b'R' + valid[12:],
                        valid[:12] + b'\x00' * 4 + valid[16:]):
            with self.assertRaises(ValueError):
                lcb._private(compressed(invalid))
        with patch.object(lcb, '_MAX_UNPACKED', 32), self.assertRaises(ValueError):
            lcb._private(compressed(b'x' * 100_000))
        with self.assertRaises(ValueError):
            lcb._private('!')
        with self.assertRaises(ValueError):
            lcb._private(base64.b64encode(zlib.compress(valid) * 2))

    def test_private_tests_are_required_and_must_match_the_interface(self):
        for private in ([], [dict(input='1', output='2', testtype='functional')]):
            row = sample('atcoder', 'easy', 0)
            row['private_test_cases'] = encode(private)
            with self.assertRaises(ValueError):
                lcb._cases(row)
        row = sample('leetcode', 'easy', 0)
        row['public_test_cases'] = '[]'
        with self.assertRaises(ValueError):
            lcb._cases(row)

    def test_comparison_preserves_line_boundaries_and_decimal_precision(self):
        self.assertTrue(lcb._matches(' 2.00   1e3\n  text  \n', '2 1000\ntext', None))
        self.assertFalse(lcb._matches('1\n2', '1 2', None))
        self.assertFalse(lcb._matches('50000000000000000', '50000000000000001', None))
        self.assertFalse(lcb._matches('YES', 'yes', None))
        self.assertTrue(lcb._matches(' [1, 2] ', '[1,2]', 'double'))
        self.assertFalse(lcb._matches('"2"', '2', 'double'))
        self.assertFalse(lcb._matches('malformed', '2', 'double'))

    def test_grader_uses_clean_child_processes_only_and_requires_private_case(self):
        job_id = 'lcb6-atcoder-0'
        (self.work / 'ignored').write_text('folder state', encoding='utf-8')
        solution = self.work / 'solution.py'
        solution.write_text('''
import os, sys
assert sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode
assert 'RIVET_PARENT_ONLY' not in os.environ and 'PYTHONPATH' not in os.environ
assert os.listdir('.') == ['solution.py']
with open('ephemeral', 'x') as f:
    f.write('one execution')
print(int(sys.stdin.buffer.read()) * 2)
''', encoding='utf-8')
        with patch.dict(os.environ, RIVET_PARENT_ONLY='private', PYTHONPATH=str(self.root)):
            result = lcb.grade(self.source, job_id, self.work)
        self.assertTrue(result['passed'], result)
        self.assertEqual((result['evaluated'], result['tests']), (2, 2))
        self.assertEqual({f.name for f in self.work.iterdir()}, {'ignored', 'solution.py'})
        solution.write_text('print(6)', encoding='utf-8')
        result = lcb.grade(self.source, job_id, self.work)
        self.assertFalse(result['passed'])
        self.assertEqual((result['reason'], result['evaluated']), ('wrong_answer', 2))
        self.assertNotIn('25556', str(result))

    def test_functional_return_is_graded_even_with_diagnostic_prints(self):
        code = 'class Solution:\n    def double(self, n):\n        print(123)\n        return n * 2\n'
        (self.work / 'solution.py').write_text(code, encoding='utf-8')
        result = lcb.grade(self.source, 'lcb6-leetcode-1', self.work)
        self.assertTrue(result['passed'], result)
        self.assertEqual(result['evaluated'], 2)

    def test_missing_submission_and_early_exit_are_not_passes(self):
        task_id = 'lcb6-leetcode-1'
        result = lcb.grade(self.source, task_id, self.work)
        self.assertEqual((result['passed'], result['evaluated']), (False, 0))
        for code in ('import os\nos._exit(0)', 'raise ValueError("private text")', 'def broken(:'):
            (self.work / 'solution.py').write_text(code, encoding='utf-8')
            result = lcb.grade(self.source, task_id, self.work)
            self.assertFalse(result['passed'])
            self.assertEqual(result['evaluated'], 1)
            self.assertNotIn('private text', str(result))

    def test_bounds_and_failed_judge(self):
        with patch.object(lcb, '_MAX_OUTPUT', 128):
            self.assertEqual(lcb._trial('print("x" * 1000)', None, '', 5), ('output_limit', ''))
        self.assertEqual(lcb._trial('import time\ntime.sleep(15)', None, '', .3), ('timeout', ''))
        with patch.object(lcb, '_WORKER', 'raise SystemExit(1)'), self.assertRaises(OSError):
            lcb.grade(self.source, 'lcb6-atcoder-0', self.work)
        good = dict(passed=True, tests=2, evaluated=2, reason='')
        self.assertEqual(lcb._verdict(json.dumps(good)), good)
        for update in ({'evaluated': 1}, {'tests': 0}, {'tests': True}, {'passed': 1},
                       {'passed': False}, {'private': 'private text'}, {'reason': 'private text'}):
            with self.assertRaises(OSError):
                lcb._verdict(json.dumps(good | update))


@unittest.skipUnless(os.environ.get('RIVET_LCB_SOURCE'), 'Set RIVET_LCB_SOURCE to a local test6.jsonl')
class PinnedShardTests(unittest.TestCase):
    def test_pinned_sample_manifest(self):
        rows = lcb.audit(Path(os.environ['RIVET_LCB_SOURCE']), count=24)
        data = json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()
        self.assertEqual(hashlib.sha256(data).hexdigest(),
                         'cac275cd065201f876455acd68fb5643ebe862e5c6d02e19652110463bb6519f')
        self.assertEqual(sum(t['public'] for t in rows), 66)
        self.assertEqual(sum(t['private'] for t in rows), 885)


if __name__ == '__main__':
    unittest.main()
