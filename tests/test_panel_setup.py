"""The panel installer checks the private workspace before importing any new data."""

from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch, call

from tools import panel_setup as setup


class SetupTests(unittest.TestCase):
    def setUp(self):
        self.data = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

    def test_reject_checkout_and_invalid_flag_combinations_before_network_or_build(self):
        for opts in (['fetch', str(setup.panel_plan.ROOT / 'data')], ['check', str(setup.panel_plan.ROOT)],
                     ['fetch', str(self.data), '--clients'], ['build', str(self.data), '--reference', str(self.data)],
                     ['fetch', str(self.data), '--oracles', str(self.data)], ['controls', str(self.data), '--runtime']):
            with self.subTest(opts=opts), redirect_stderr(io.StringIO()), patch.object(setup, 'fetch') as fetch, \
                    patch.object(setup.linux, 'build') as build, self.assertRaises(SystemExit) as e:
                setup.main(opts)
            self.assertEqual(e.exception.code, 2)
            fetch.assert_not_called()
            build.assert_not_called()

    def test_fetch_stops_on_first_dataset_error(self):
        with patch.object(setup.questions, 'fetch', side_effect=ValueError('pin')) as questions, \
                patch.object(setup.coding_eval, 'fetch') as coding, patch.object(setup, '_tasks') as tasks:
            with self.assertRaisesRegex(ValueError, 'pin'):
                setup.fetch(self.data)
        questions.assert_called_once_with(self.data / 'public-sources')
        coding.assert_not_called()
        tasks.assert_not_called()

    def test_existing_task_directory_never_triggers_a_git_fetch(self):
        tree = self.data / 'public-sources/tb4/tasks'
        tree.mkdir(parents=True)
        with patch.object(setup.subprocess, 'run', side_effect=AssertionError), \
                patch.object(setup.linux, 'source_digests') as check:
            setup._tasks(self.data)
            self.assertEqual(check.call_args_list, [call(tree, name) for name in setup.linux.TASKS])
            check.side_effect = ValueError('modified input')
            with self.assertRaisesRegex(ValueError, 'modified input'):
                setup._tasks(self.data)

    def test_bad_sparse_checkout_leaves_no_partial_install(self):
        with patch.object(setup.subprocess, 'run', side_effect=subprocess.TimeoutExpired('git', 900)):
            with self.assertRaises(subprocess.TimeoutExpired):
                setup._tasks(self.data)
        self.assertEqual(list((self.data/'public-sources').iterdir()), [])

    def test_runtime_checks_each_pinned_binary_and_prefers_compressed_image(self):
        base = self.data / 'linux-runner'
        (base / 'qemu').mkdir(parents=True)
        paths = [base/'qemu/qemu-system-x86_64.exe', base/'linux', base/'one.cpio.zst', base/'two.cpio']
        for index, path in enumerate(paths):
            path.write_bytes(bytes([index]))
        digest = [sha256(p.read_bytes()).hexdigest() for p in paths]
        (base/'one.cpio').write_bytes(b'alternate')
        with patch.multiple(setup.linux, TASKS=('one', 'two'), _QEMU=digest[0], _KERNEL=digest[1],
                            _ZSTD={'one': digest[2]}, _BASE={'two': digest[3], 'one': '0'*64}):
            setup.verify_runtime(self.data)
            for p in paths:
                data = p.read_bytes()
                p.write_bytes(data + b'x')
                with self.assertRaisesRegex(ValueError, 'digest mismatch'):
                    setup.verify_runtime(self.data)
                p.write_bytes(data)
            paths[3].unlink()
            with self.assertRaisesRegex(ValueError, 'Missing runtime component'):
                setup.verify_runtime(self.data)

    def test_reference_selects_seed_and_count_and_rejects_changed_sources(self):
        plan = dict(seed='fresh', coding_count=12, slots=['a','b'], suites={'lcb': 12}, sources={'name': 'pin'})
        reference = SimpleNamespace(plan=dict(plan, id='run', clients={'x': 'one'}))
        with patch.object(setup, 'read_panel', return_value=reference), \
                patch.object(setup.panel_plan, 'Inventory') as inv, \
                patch.object(setup.panel_plan.clients, 'identity', return_value={'x': 'one'}) as clients, \
                patch.object(setup, 'verify_runtime') as runtime:
            inv.return_value.protocol.side_effect = lambda: dict(plan)
            result = setup.verify(self.data, reference=self.data, clients=True, runtime=True)
            self.assertEqual(result, dict(suites={'lcb': 12}, slots=2, seed='fresh', reference='run',
                                          checked_clients=True, checked_runtime=True))
            inv.assert_called_once_with(self.data, 12, 'fresh')
            runtime.assert_called_once_with(self.data)
            clients.return_value = {'x': 'two'}
            with self.assertRaisesRegex(ValueError, 'clients'):
                setup.verify(self.data, reference=self.data, clients=True)
            plan['sources'] = {'name': 'different'}
            with self.assertRaisesRegex(ValueError, 'sources'):
                setup.verify(self.data, reference=self.data)

    def test_controls_stop_before_execution_when_runtime_mismatches(self):
        with patch.object(setup, 'verify_runtime', side_effect=ValueError('wrong image')), \
                patch.object(setup.linux, 'control') as run:
            with self.assertRaisesRegex(ValueError, 'wrong image'):
                setup.main(['controls', str(self.data)])
            run.assert_not_called()

    def test_controls_use_the_pinned_order_and_keep_oracles_separate(self):
        output = io.StringIO()
        other = self.data / 'oracles'
        with patch.object(setup, 'verify_runtime'), redirect_stdout(output), \
                patch.object(setup.linux, 'control', return_value={'baseline': 0, 'oracle': 1}) as run:
            setup.main(['controls', str(self.data), '--oracles', str(other)])
        rows = [json.loads(s) for s in output.getvalue().splitlines()]
        self.assertEqual([r['task'] for r in rows], list(setup.linux.TASKS))
        self.assertEqual(run.call_args_list, [call(self.data / 'public-sources/tb4/tasks', name,
                                                  self.data / 'linux-runner', oracles=other)
                                             for name in setup.linux.TASKS])
