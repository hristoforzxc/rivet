from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from bench import study
from tools import paired


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1])
        self.addCleanup(tmp.cleanup)
        self.src, self.dst = Path(tmp.name) / 'study', Path(tmp.name) / 'copy'
        with patch.object(study.native, 'identity', return_value={}):
            self.plan = study.freeze(self.src, 'pilot')

    def record(self, slot=0, number=1, *, infra=False, scored=True):
        key = self.plan['slots'][slot]['key']
        name = study._filename(key, number)
        api = dict(calls=0, input=0, output=0, events=[], failure='rate' if infra else None,
                   reason='http_429' if infra else '')
        row = study._seal(dict(key=key, attempt=number, plan=self.plan['id'], api=api, elapsed=1.5,
                               client=dict(detail='', code=1, final=False, timeout=False), files={}))
        study._write(self.src / 'attempts' / name, row)
        score = study._seal(dict(submission=row['id'], status='infra' if infra else 'client',
                                 reason='http_429' if infra else 'missing_evidence'))
        if scored:
            study._write(self.src / 'scores' / name, score)
        return name, score

    def test_cli_copies_only_scores_and_rebuilds_stale_reports_without_a_source_lock(self):
        first, retry = self.record(infra=True), self.record(number=2)
        pending, _ = self.record(1, scored=False)
        (self.src / 'scores' / pending).with_suffix('.pending').write_bytes(b'{')
        (self.src / 'attempts/other.pending').write_bytes(b'{')
        (self.src / '.lock').mkdir()
        for name in ('summary.json', 'report.md', 'audit.json', 'frozen/extra.py'):
            (self.src / name).write_bytes(b'not a report')

        def contents():
            return {p: p.read_bytes() for p in self.src.rglob('*') if p.is_file()}

        before = contents()
        cli = subprocess.run([sys.executable, '-B', '-X', 'utf8', '-m', 'tools.checkpoint',
                              self.src, self.dst], capture_output=True)
        self.assertEqual(cli.returncode, 0, cli.stderr.decode('utf-8'))
        self.assertEqual(contents(), before)
        self.assertFalse((self.dst / 'frozen/extra.py').exists())
        expected = {n: dict(attempt=s['submission'], score=s['id']) for n, s in (first, retry)}
        cut = study._read(self.dst / 'checkpoint.json')
        self.assertEqual((cut['plan'], cut['records']), (self.plan['id'], expected))
        self.assertIn(cut['id'].encode(), cli.stdout)
        for folder in ('attempts', 'scores'):
            self.assertEqual({p.name for p in (self.dst / folder).iterdir()}, expected.keys())
            self.assertFalse((self.src / folder / first[0]).samefile(self.dst / folder / first[0]))
        result, _ = paired.verify(self.dst)
        self.assertEqual((result['valid'], result['infra'], result['complete']), (1, 1, False))

    def test_score_published_during_copy_waits_for_next_checkpoint(self):
        from tools import checkpoint
        first, _ = self.record()
        name, score = self.record(1, scored=False)
        copy = shutil.copyfile

        def publish(src, dst):
            if not (self.src / 'scores' / name).exists():
                study._write(self.src / 'scores' / name, score)
            return copy(src, dst)

        with patch.object(shutil, 'copyfile', publish):
            checkpoint.checkpoint(self.src, self.dst)
        self.assertTrue((self.src / 'scores' / name).is_file())
        self.assertEqual(list(study._read(self.dst / 'checkpoint.json')['records']), [first])
        self.assertEqual(paired.verify(self.dst)[0]['valid'], 1)

    def test_tamper_gap_or_missing_attempt_fails_before_replay(self):
        from tools import checkpoint
        name, _ = self.record(number=2)
        with patch.object(subprocess, 'run', side_effect=AssertionError('unexpected replay')):
            with self.assertRaises(ValueError):
                checkpoint.checkpoint(self.src, self.dst)
            self.record(infra=True)
            row = self.src / 'attempts' / name
            original = row.read_bytes()
            row.unlink()
            with self.assertRaises((OSError, ValueError)):
                checkpoint.checkpoint(self.src, self.dst)
            row.write_bytes(original.replace(b'1.5', b'1.6'))
            with self.assertRaises(ValueError):
                checkpoint.checkpoint(self.src, self.dst)
            row.write_bytes(original)
            (self.src / 'frozen/bench/study.py').write_bytes(b'raise SystemExit()')
            with self.assertRaises(ValueError):
                checkpoint.checkpoint(self.src, self.dst)
        self.assertFalse(self.dst.exists())

    def test_failed_verification_or_bad_destination_never_publishes(self):
        from tools import checkpoint
        with patch.object(paired, 'verify', side_effect=ValueError('independent check')):
            with self.assertRaisesRegex(ValueError, 'independent check'):
                checkpoint.checkpoint(self.src, self.dst)
        self.assertEqual(list(self.src.parent.iterdir()), [self.src])
        self.dst.mkdir()
        for target in (self.dst, self.src / 'nested' / 'copy'):
            with self.assertRaises((OSError, ValueError)):
                checkpoint.checkpoint(self.src, target)
        self.assertFalse((self.src / 'nested').exists())
        self.assertEqual(list(self.dst.iterdir()), [])

    @unittest.skipUnless(sys.platform == 'win32', 'Windows path aliases')
    def test_extended_path_alias_cannot_reach_mkdir_in_source(self):
        from tools import checkpoint
        alias = Path('\\\\?\\' + str(self.src))
        self.assertTrue(alias.samefile(self.src))
        for src, parent in ((self.src, alias), (alias, self.src)):
            with self.subTest(src=src), patch.object(Path, 'mkdir', side_effect=AssertionError('mkdir')):
                with self.assertRaises(ValueError):
                    checkpoint.checkpoint(src, parent / 'attempts' / 'nested' / 'copy')

    def test_reverify_rejects_resealed_pair_with_same_metrics(self):
        from tools import checkpoint, diagnose
        name, _ = self.record()
        checkpoint.checkpoint(self.src, self.dst)
        command = [sys.executable, '-B', '-X', 'utf8', '-m', 'tools.checkpoint', '--verify', self.dst]
        good = subprocess.run(command, capture_output=True)
        self.assertEqual(good.returncode, 0, good.stderr.decode('utf-8'))

        def reseal(folder, **changes):
            path = self.dst / folder / name
            data = study._read(path)
            del data['id']
            record = study._seal(dict(data, **changes))
            study._write(path, record, replace=True)
            return record['id']

        changed = reseal('attempts', started='2026-12-20T10:00:00+00:00')
        reseal('scores', submission=changed)
        bad = subprocess.run(command, capture_output=True)
        self.assertEqual(bad.returncode, 1, bad.stderr.decode('utf-8'))
        with self.subTest(tool='paired'), self.assertRaisesRegex(ValueError, 'checkpoint.json'):
            paired.verify(self.dst)
        with self.subTest(tool='diagnose'), redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()):
            self.assertEqual(diagnose.main([str(self.dst)]), 1)
            self.assertEqual(out.getvalue(), '')

    def test_inventory_requires_exact_membership_and_both_ids(self):
        from tools import checkpoint
        name, _ = self.record()
        cut, result = checkpoint.checkpoint(self.src, self.dst)
        marker = self.dst / 'checkpoint.json'
        pair = cut['records'][name]
        for records in ({}, {name: pair, 'extra.json': pair}, {name: dict(pair, score='0' * 64)},
                        {name: dict(pair, attempt='0' * 64)}):
            study._write(marker, study._seal(dict(plan=cut['plan'], records=records)), replace=True)
            with self.subTest(records=records), self.assertRaisesRegex(ValueError, 'checkpoint.json'):
                paired.verify(self.dst)
        marker.unlink()
        self.assertEqual(paired.verify(self.dst)[0], result)
        with self.assertRaisesRegex(ValueError, 'checkpoint.json'):
            checkpoint.verify(self.dst)

    def test_reverify_rejects_changed_or_missing_frozen_source(self):
        from tools import checkpoint
        self.record()
        checkpoint.checkpoint(self.src, self.dst)
        source = self.dst / 'frozen/bench/metrics.py'
        source.write_bytes(b'# changed')
        for state in ('changed', 'missing'):
            if state == 'missing':
                source.unlink()
            for verify in (paired.verify, checkpoint.verify):
                with self.subTest(state=state, tool=verify.__module__), self.assertRaises((ValueError, OSError)):
                    verify(self.dst)

    def test_sealed_pass_for_empty_submission_fails_frozen_replay(self):
        from tools import checkpoint
        name, _ = self.record()
        path = self.src / 'attempts' / name
        row = study._read(path)
        del row['id']
        row['client'].update(code=0, final=True)
        event = dict(model=self.plan['model'], effort='medium', sent_effort=None, failure=None,
                     max_output_tokens=self.plan['output'], attempts=[{'http': 200}],
                     usage=dict(input_tokens=1, output_tokens=1))
        row['api'].update(calls=1, input=1, output=1, events=[event])
        row = study._seal(row)
        study._write(path, row, replace=True)
        score = study._seal(dict(submission=row['id'], status='pass', reason=''))
        study._write(self.src / 'scores' / name, score, replace=True)
        with self.assertRaisesRegex(ValueError, 'Replay mismatch'):
            checkpoint.checkpoint(self.src, self.dst)
        self.assertFalse(self.dst.exists())
