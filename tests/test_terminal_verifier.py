"""Offline checks for the Terminal-Bench adapter, independent of QEMU or a checkout."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import stat
import subprocess
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from bench import terminal_verifier as tv


CARGO, SOUND, SESSION, TELECOM = tv.TASKS
ONTOLOGY = 'ontology-kg-querying'
WAL = 'wal-recovery-ordering'
DIGEST = 'f' * 64


def archive_entries(data):
    """Parse Linux newc headers independently of the writer."""
    pos = 0
    entries = {}
    while pos < len(data):
        if data[pos:pos + 6] != b'070701':
            raise ValueError('newc header')
        f = [int(data[i:i + 8], 16) for i in range(pos + 6, pos + 110, 8)]
        pos += 110
        size, namesize = f[6], f[11]
        name = data[pos:pos + namesize - 1].decode()
        pos = (pos + namesize + 3) & ~3
        entries[name] = (f[1], data[pos:pos + size])
        pos = (pos + size + 3) & ~3
    if pos != len(data) or 'TRAILER!!!' not in entries:
        raise ValueError('newc length')
    return entries


class TerminalWorkspaceTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.files = {
            'instruction.md': b'Repair /app/code.py.\n',
            'task.toml': b'artifacts = ["/app/code.py", "/app/extra/"]\n',
            'environment/Dockerfile': b'FROM local\n',
            'environment/uv.lock': b'private metadata',
            'environment/pyproject.toml': b'private metadata',
            'environment/code.py': b'print(42)\n',
            'environment/extra/data.csv': b'name,count\na,2\n',
            'tests/data/ref': b'untouched',
            'tests/test.sh': b'exit 5\n',
        }
        for rel, value in self.files.items():
            path = self.root / CARGO / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(value.replace(b'\n', b'\r\n'))
        mocked = patch.dict(tv._PINS, {CARGO: (tv._manifest(self.files), DIGEST)})
        mocked.start()
        self.addCleanup(mocked.stop)
        self.work = self.root / 'work'

    def test_source_digest_and_agent_visible_files(self):
        prompt = tv.prepare(self.root, CARGO, self.work)
        self.assertTrue(prompt.endswith('Repair /app/code.py.\n'))
        self.assertIn('No extra pip or apt packages can be installed', prompt)
        self.assertNotIn('untouched', prompt)
        self.assertEqual(tv._read(self.work, ['']), {'code.py': b'print(42)\n',
                                                   'extra/data.csv': b'name,count\na,2\n'})
        with self.assertRaisesRegex(tv.VerifierError, 'workspace_not_empty'):
            tv.prepare(self.root, CARGO, self.work)

    def test_telecom_keeps_private_data_out_and_slow_oracles_are_control_only(self):
        self.assertEqual(set(tv._PINS) - set(tv.TASKS), {WAL, ONTOLOGY})
        self.assertEqual(set(tv.CONTROL_ONLY), {WAL, ONTOLOGY})
        with patch.object(tv, '_source', return_value=self.files):
            prompt = tv.prepare(self.root, TELECOM, self.work)
        self.assertTrue((self.work / 'output').is_dir())
        self.assertFalse((self.work / 'tests').exists())
        self.assertIn('output/customer_clusters.json', prompt)
        stream = BytesIO()
        tv._payload(stream, TELECOM, self.files, {}, oracle={'solution/solve.py': b'pass'})
        entries = archive_entries(stream.getvalue())
        self.assertTrue(json.loads(entries['run/params.json'][1])['telecom'])
        self.assertNotIn('tests', entries)
        self.assertIn('solution/solve.py', entries)
        (self.root / CARGO / 'tests/test.sh').write_bytes(b'exit 2')
        with self.assertRaisesRegex(tv.VerifierError, 'task_digest'):
            tv.prepare(self.root, CARGO, self.root / 'other')
        self.assertFalse((self.root / 'other').exists())

    def test_wal_is_flat_but_session_keeps_package(self):
        source = {'environment/app/x.py': b'code', 'environment/Dockerfile': b'base'}
        self.assertEqual(tv._public(source, WAL), {'x.py': b'code'})
        self.assertEqual(tv._public(source, SESSION), {'app/x.py': b'code'})

    def test_submission_uses_task_artifacts_only(self):
        tv.prepare(self.root, CARGO, self.work)
        (self.work / 'private.txt').write_text('must not cross')
        (self.work / 'code.py').write_bytes(b'changed\r\n')
        (self.work / 'extra/row').write_bytes(b'data')
        received = tv._artifacts(self.files, self.work)
        self.assertEqual(set(received), {'code.py', 'extra/data.csv', 'extra/row'})
        self.assertEqual(received['code.py'], b'changed\r\n')
        (self.work / 'code.py').unlink()
        self.assertNotIn('code.py', tv._artifacts(self.files, self.work))
        with self.assertRaisesRegex(tv.VerifierError, 'artifact_paths'):
            tv._artifact_paths({'task.toml': b'artifacts = ["/tests/answer"]'})

    def test_plan_pins_source_without_needing_solution_or_runtime(self):
        pins = tv.source_digests(self.root, CARGO)
        self.assertEqual(pins['task_sha256'], tv._manifest(self.files))
        self.assertEqual(pins['revision'], tv.REVISION)
        self.assertEqual(pins['oracle_sha256'], DIGEST)
        self.assertEqual(set(pins), {'revision', 'task_sha256', 'oracle_sha256', 'kernel_sha256',
                                    'qemu_sha256', 'image_sha256', 'compressed_image_sha256'})
        (self.root / CARGO / 'instruction.md').write_bytes(b'changed')
        with self.assertRaisesRegex(tv.VerifierError, 'task_digest'):
            tv.source_digests(self.root, CARGO)

    def test_saved_artifacts_replay_without_reading_changed_workspace(self):
        tv.prepare(self.root, CARGO, self.work)
        snapshot = tv.collect_artifacts(self.root, CARGO, self.work)
        digest = tv.artifact_digest(snapshot)
        (self.work / 'code.py').write_bytes(b'different')
        verdict = dict(log_sha256=DIGEST, ctrf_sha256=DIGEST, code=0, reward='0',
                       reported=0, tests=2, tests_passed=1, infra=False)
        with patch.object(tv, '_boot', return_value=(verdict, 4.25)) as boot:
            replay = tv.verify_artifacts(self.root, CARGO, snapshot, self.root)
            self.assertEqual(boot.call_args.args[2], snapshot)
            self.assertIsNot(boot.call_args.args[2], snapshot)
            current = tv.verify(self.root, CARGO, self.work, self.root)
        self.assertEqual(replay['artifacts_sha256'], digest)
        self.assertNotEqual(current['artifacts_sha256'], digest)

    def test_replay_rejects_unlisted_paths_and_bad_bytes_before_boot(self):
        invalid = [None, [], {'code.py': 'text'}, {'private': b'out'}, {'extra': b'x'},
                   {'extra/../x': b''}, {'extra//x': b''}, {'extra/./x': b''},
                   {'extra/a': b'', 'extra/a/b': b''}, {'extra/a\0b': b''},
                   {'extra/a:b': b''}, {'extra/x\\y': b''}, {'/app/code.py': b''}]
        with patch.object(tv, '_boot') as boot:
            for files in invalid:
                with self.subTest(files=files), self.assertRaises(tv.VerifierError):
                    tv.verify_artifacts(self.root, CARGO, files, self.root)
            with patch.object(tv, '_MAX_BYTES', 4), self.assertRaisesRegex(tv.VerifierError, 'oversized'):
                tv.verify_artifacts(self.root, CARGO, {'code.py': b'large'}, self.root)
            with patch.object(tv, '_MAX_FILES', 0), self.assertRaisesRegex(tv.VerifierError, 'oversized'):
                tv.verify_artifacts(self.root, CARGO, {'extra/x': b''}, self.root)
            boot.assert_not_called()

    def test_rejects_links_escape_and_oversized_artifacts(self):
        self.work.mkdir()
        for rel in ('../outside', '/absolute', 'D:other', 's\\x'):
            with self.subTest(rel=rel), self.assertRaises(tv.VerifierError):
                tv._read(self.work, [rel])
        target = self.work / 'large'
        with target.open('wb') as stream:
            stream.truncate(16 * 1024 * 1024 + 1)
        with self.assertRaisesRegex(tv.VerifierError, 'oversized_submission'):
            tv._read(self.work, ['large'])
        target.unlink()
        (self.work / 'extra').hardlink_to(self.root / CARGO / 'instruction.md')
        with self.assertRaisesRegex(tv.VerifierError, 'invalid_artifact'):
            tv._read(self.work, ['extra'])
        with self.assertRaisesRegex(tv.VerifierError, 'unknown_task'):
            tv.prepare(self.root, '../other', self.work)

    def test_guest_payload_has_trusted_data_and_no_oracle(self):
        stream = BytesIO()
        tv._payload(stream, CARGO, self.files, {'x.py': b'a', 'nested/два': b'ghi'})
        data = stream.getvalue()
        entries = archive_entries(data)
        self.assertTrue(stat.S_ISDIR(entries['app/nested'][0]))
        self.assertEqual(entries['app/nested/два'][1], b'ghi')
        self.assertEqual(entries['app/data/ref'][1], b'untouched')
        self.assertEqual(entries['tests/test.sh'], (0o100755, b'exit 5\n'))
        self.assertNotIn('solution', entries)
        self.assertNotIn('environment', entries)
        self.assertNotIn('app/code.py', entries)
        self.assertEqual(json.loads(entries['run/params.json'][1])['cwd'], '/')
        with self.assertRaises(tv.VerifierError):
            tv._Archive(BytesIO()).entry('../not-allowed', b'data')

    def test_oracle_vm_has_no_tests(self):
        stream = BytesIO()
        tv._payload(stream, SESSION, self.files, {}, oracle={'solution/solve.sh': b'echo'})
        entries = archive_entries(stream.getvalue())
        self.assertNotIn('tests', entries)
        self.assertIn('solution/solve.sh', entries)
        self.assertEqual(json.loads(entries['run/params.json'][1])['cwd'], '/app')
        compile(entries['control.py'][1], '/control.py', 'exec')

    def test_verify_rejects_corrupt_source_before_qemu(self):
        tv.prepare(self.root, CARGO, self.work)
        (self.root / CARGO / 'environment/code.py').unlink()
        with patch.object(tv, '_boot') as boot, self.assertRaises(tv.VerifierError):
            tv.verify(self.root, CARGO, self.work, self.root)
        boot.assert_not_called()

    def test_manifest_does_not_depend_on_host_path_or_insertion_order(self):
        x = sha256(b'a').hexdigest()
        y = sha256(b'b').hexdigest()
        expected = sha256(f'{{"a":"{x}","b":"{y}"}}'.encode()).hexdigest()
        self.assertEqual(tv._manifest({'b': b'b', 'a': b'a'}), expected)

    def test_build_reads_tar_and_wheel_without_extracting_host_links(self):
        layer = self.root / 'example.tar.gz'
        with tarfile.open(layer, 'w:gz') as archive:
            binary = tarfile.TarInfo('usr/local/bin/python3')
            binary.mode, binary.size = 0o755, 3
            archive.addfile(binary, BytesIO(b'bin'))
            link = tarfile.TarInfo('usr/local/bin/python')
            link.type, link.linkname = tarfile.SYMTYPE, 'python3'
            archive.addfile(link)
        wheel = self.root / 'example.whl'
        with zipfile.ZipFile(wheel, 'w') as archive:
            archive.writestr('pkg/f.py', b'module')
            archive.writestr('pkg.data/scripts/tool', b'tool')
        stream = BytesIO()
        tv._Archive(stream).image([layer], '3.12', [wheel])
        entries = archive_entries(stream.getvalue())
        self.assertEqual(entries['usr/local/bin/python3'], (0o100755, b'bin'))
        self.assertEqual(entries['usr/local/bin/python'], (0o120777, b'python3'))
        self.assertEqual(entries['usr/local/bin/tool'], (0o100755, b'tool'))
        self.assertEqual(entries['usr/local/lib/python3.12/site-packages/pkg/f.py'][1], b'module')
        self.assertFalse((self.root / 'usr').exists())

    def test_cache_reuse_and_bad_download(self):
        path = self.root / 'cache'
        path.write_bytes(b'cached')
        with patch.object(tv.urllib.request, 'urlopen', return_value=BytesIO(b'wrong')) as get:
            self.assertEqual(tv._fetch('https://example.invalid/', path, tv._digest(path)), path)
            get.assert_not_called()
            with self.assertRaisesRegex(tv.VerifierError, 'download_digest'):
                tv._fetch('https://example.invalid/', path, DIGEST)
        self.assertEqual(path.read_bytes(), b'cached')


class TerminalGuestTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.exe = self.root / 'qemu/qemu-system-x86_64.exe'
        self.exe.parent.mkdir()
        self.kernel = self.root / 'linux'
        self.image = self.root / (SESSION + '.cpio')
        self.files = {'task.toml': b'[verifier]\ntimeout_sec = 12'}
        for path in (self.exe, self.kernel, self.image):
            path.write_bytes(path.name.encode())
        for mocked in (patch.object(tv, '_KERNEL', tv._digest(self.kernel)),
                       patch.object(tv, '_QEMU', tv._digest(self.exe)),
                       patch.dict(tv._BASE, {SESSION: tv._digest(self.image)})):
            mocked.start()
            self.addCleanup(mocked.stop)

    def _boot(self):
        return tv._boot(SESSION, self.files, {}, self.root)

    def test_runtime_integrity_is_checked_before_launch(self):
        with patch.object(tv.subprocess, 'run') as run:
            for path, error in ((self.kernel, 'kernel_digest'), (self.exe, 'qemu_digest'),
                                (self.image, 'image_digest')):
                path.write_bytes(b'corrupted')
                with self.subTest(path=path), self.assertRaisesRegex(tv.VerifierError, error):
                    self._boot()
                path.write_bytes(path.name.encode())
            compressed = self.image.with_suffix('.cpio.zst')
            compressed.write_bytes(b'bad')
            with self.assertRaisesRegex(tv.VerifierError, 'image_digest'):
                self._boot()
            self.exe.unlink()
            with self.assertRaisesRegex(tv.VerifierError, 'runtime_missing'):
                self._boot()
            run.assert_not_called()

    def test_timeout_cleans_guest_and_disables_host_access(self):
        with patch.object(tv.subprocess, 'run', side_effect=subprocess.TimeoutExpired('qemu', 156)) as run:
            with self.assertRaisesRegex(tv.VerifierError, 'guest_timeout'):
                self._boot()
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[cmd.index('-nic') + 1], 'none')
        self.assertEqual(cmd[cmd.index('-monitor') + 1], 'none')
        self.assertFalse({'-drive', '-virtfs', '-fsdev', '-netdev'} & set(cmd))
        self.assertEqual(run.call_args.kwargs['timeout'], 156)
        self.assertFalse(run.call_args.kwargs['cwd'].exists())

    def test_console_cannot_supply_a_verdict(self):
        def simulate(cmd, *, cwd, **kwargs):
            (cwd / 'console.log').write_text('{"reward":"1"}')
            (cwd / 'verdict.json').write_text(output)
            return subprocess.CompletedProcess(cmd, 0)

        with patch.object(tv.subprocess, 'run', side_effect=simulate):
            for output in ('', '{}{}', '[]', 'null'):
                with self.subTest(output=output), self.assertRaisesRegex(tv.VerifierError, 'guest_protocol'):
                    self._boot()
            output = '{"reward":"0"}'
            verdict, _ = self._boot()
            self.assertEqual(verdict, {'reward': '0'})


class TerminalVerdictTests(unittest.TestCase):
    def setUp(self):
        self.verdict = dict(log_sha256=DIGEST, ctrf_sha256=DIGEST, code=0, reward='1',
                            reported=1.0, tests=9, tests_passed=9, infra=False)

    def test_accepts_both_outcomes_and_retains_audit_fields(self):
        accepted = tv._score(SESSION, self.verdict, 1.25, {})
        self.assertIs(accepted['passed'], True)
        self.assertEqual(accepted['reward'], 1.0)
        self.assertEqual(accepted['tests_passed'], 9)
        self.assertEqual(accepted['artifacts_sha256'], sha256(b'{}').hexdigest())
        failed = dict(self.verdict, reward='0', tests_passed=6)
        del failed['reported']
        self.assertIs(tv._score(SESSION, failed, 5.1, {})['passed'], False)
        failed['code'] = 1
        self.assertFalse(tv._score(ONTOLOGY, failed, 5.1, {})['passed'])
        with self.assertRaisesRegex(tv.VerifierError, 'verifier_exit'):
            tv._score(SESSION, failed, 5.1, {})

    def test_rejects_incomplete_conflicting_or_malformed_rewards(self):
        for change in ({'reported': 0}, {'code': 2}, {'code': False}, {'infra': True},
                       {'tests_passed': 8}, {'tests_passed': 10}, {'reward': '0.9'},
                       {'tests': False}, {'tests_passed': True}, {'log_sha256': 'bad'},
                       {'ctrf_sha256': '0' * 63}, {'tests': 0}, {'unknown': 'untrusted'}):
            with self.subTest(change=change), self.assertRaises(tv.VerifierError):
                tv._score(WAL, dict(self.verdict, **change), 2.4, {})
        for missing in ('code', 'log_sha256', 'ctrf_sha256', 'reward', 'tests', 'tests_passed'):
            incomplete = self.verdict.copy()
            del incomplete[missing]
            with self.subTest(missing=missing), self.assertRaises(tv.VerifierError):
                tv._score(CARGO, incomplete, 1, {})

    def test_only_cargo_counts_skipped_tests_towards_a_pass(self):
        partial = dict(self.verdict, tests_skipped=2, tests_passed=7)
        result = tv._score(CARGO, partial, 1.1, {})
        self.assertEqual((result['tests_passed'], result['tests_skipped']), (7, 2))
        with self.assertRaisesRegex(tv.VerifierError, 'verifier_report'):
            tv._score(SESSION, partial, 1.1, {})
        for skipped in (-1, 3, False, '2'):
            with self.subTest(skipped=skipped), self.assertRaises(tv.VerifierError):
                tv._score(CARGO, dict(partial, tests_skipped=skipped), 1.1, {})
