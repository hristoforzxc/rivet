"""Exercise the overlay, disk transactions and disposable interpreter together."""

from _thread import interrupt_main
import hashlib
import os
from pathlib import Path
import signal
import stat
import tempfile
import time
import unittest
from unittest.mock import patch

from rivet.workspace import Workspace


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.scratch = Path(self.enterContext(tempfile.TemporaryDirectory(
            dir=Path.cwd(), prefix=".rivet-workspace-tests-")))
        self.enterContext(patch.object(tempfile, "tempdir", str(self.scratch)))
        self.root = self.scratch / "project with spaces"
        self.root.mkdir()
        self.ws = Workspace(self.root)

    def put(self, name, data):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
        return path

    def test_overlay_coalesces_edits_and_reports_real_unified_diffs(self):
        disk = self.put("src/main.py", "x = 1")
        self.ws.write("текст.txt", "Привет\n")
        self.ws.replace("src/main.py", "1", "2")
        self.ws.replace("src/main.py", "x", "answer")
        self.assertEqual(self.ws.files(), ["src/main.py", "текст.txt"])
        self.assertEqual(self.ws.read("src/main.py"), "answer = 2")
        self.assertEqual(disk.read_bytes(), b"x = 1")
        self.assertFalse((self.root / "текст.txt").exists())
        changed, added = self.ws.changes()
        self.assertEqual(set(changed), {"path", "before", "after", "diff"})
        self.assertEqual((changed["path"], changed["before"], changed["after"]),
                         ("src/main.py", "x = 1", "answer = 2"))
        self.assertIn("@@ -1 +1 @@", changed["diff"])
        self.assertIn("-x = 1\n", changed["diff"])
        self.assertIn("+answer = 2\n", changed["diff"])
        self.assertIsNone(added["before"])
        self.assertIn("+Привет\n", added["diff"])
        self.ws.write("src/main.py", "x = 1")
        self.assertEqual(self.ws.changes(), [added])

    def test_replace_requires_one_nonempty_match_including_overlaps(self):
        self.put("message", "aaa")
        for old in ("", "missing", "a", "aa"):
            with self.subTest(old=old), self.assertRaises(ValueError):
                self.ws.replace("message", old, "new")
        self.assertEqual(self.ws.changes(), [])

    def test_conflicting_versions_for_one_path_cannot_overwrite_each_other(self):
        self.put('src/main.py', 'x=1')
        digest = hashlib.sha256(b'x=1').hexdigest()
        for names in (('src/main.py', 'src\\main.py'), ('src\\main.py', 'src/main.py')):
            with self.subTest(names=names), self.assertRaises(ValueError):
                self.ws.check('pass', expected_versions={names[0]: 'other', names[1]: digest})

    def test_undo_restores_exact_bytes_and_removes_only_created_empty_dirs(self):
        original = "\ufeffфайл\r\nline\r\n".encode()
        disk = self.put("existing/a.txt", original)
        self.ws.write("existing/a.txt", "modified\n")
        self.ws.write("existing/new/pkg/file.py", "")
        self.ws.write("other/file.txt", "text")
        self.ws.apply()
        self.assertEqual(self.ws.changes(), [])
        self.assertEqual(disk.read_bytes(), b"modified\n")
        self.assertEqual((self.root / "existing/new/pkg/file.py").read_bytes(), b"")
        unrelated = self.put("other/manual", "keep")
        self.ws.undo()
        self.assertEqual(disk.read_bytes(), original)
        self.assertFalse((self.root / "existing/new").exists())
        self.assertFalse((self.root / "other/file.txt").exists())
        self.assertEqual(unrelated.read_bytes(), b"keep")
        self.assertEqual(self.ws.changes(), [])

    def test_undo_is_one_level_and_empty_apply_preserves_history(self):
        self.ws.write("file", "one")
        self.ws.apply()
        self.ws.write("file", "two")
        self.ws.apply()
        self.ws.apply()
        self.ws.undo()
        self.assertEqual(self.ws.read("file"), "one")
        with self.assertRaises(ValueError):
            self.ws.undo()

    def test_apply_preflights_all_files_and_keeps_the_first_snapshot(self):
        first = self.put("a", "1")
        second = self.put("b", "2\r\n")
        self.ws.write("a", "new")
        self.ws.write("b", "next")
        self.ws.write("b", "final")
        second.write_bytes(b"2\n")
        with self.assertRaises((ValueError, OSError)):
            self.ws.apply()
        self.assertEqual(first.read_bytes(), b"1")
        self.assertEqual(second.read_bytes(), b"2\n")
        self.assertEqual(self.ws.read("b"), "final")
        self.assertEqual(len(self.ws.changes()), 2)

    def test_new_file_may_not_overwrite_a_concurrent_creation(self):
        self.ws.write("file", "ours")
        disk = self.put("file", "theirs")
        with self.assertRaises((ValueError, OSError)):
            self.ws.apply()
        self.assertEqual(disk.read_bytes(), b"theirs")

    def test_a_stale_read_cannot_become_a_blind_overwrite(self):
        disk = self.put("file", "one")
        self.assertEqual(self.ws.read("file"), "one")
        disk.write_bytes(b"two")
        with self.assertRaises(ValueError):
            self.ws.write("file", "from stale buffer")
        self.assertEqual(self.ws.read("file"), "two")
        self.ws.write("file", "from fresh buffer")
        self.ws.apply()
        self.assertEqual(disk.read_bytes(), b"from fresh buffer")

    def test_undo_preflights_even_new_files_before_touching_anything(self):
        existing = self.put("a", "old")
        self.ws.write("a", "applied")
        self.ws.write("b", "created")
        self.ws.apply()
        new = self.put("b", "external")
        with self.assertRaises((ValueError, OSError)):
            self.ws.undo()
        self.assertEqual(existing.read_bytes(), b"applied")
        self.assertEqual(new.read_bytes(), b"external")
        new.write_bytes(b"created")
        self.ws.undo()
        self.assertEqual(existing.read_bytes(), b"old")
        self.assertFalse(new.exists())

    def test_interrupted_publication_leaves_no_partial_file_or_temp(self):
        disk = self.put("a.txt", "old")
        self.ws.write("new/child", "temporary until whole apply succeeds")
        self.ws.write("a.txt", "new")
        with patch("os.replace", side_effect=PermissionError("locked")):
            with self.assertRaises(OSError):
                self.ws.apply()
        self.assertEqual(list(self.root.iterdir()), [disk])
        self.assertEqual(disk.read_bytes(), b"old")
        self.ws.apply()
        self.assertEqual(disk.read_bytes(), b"new")

    def test_keyboard_interrupt_on_second_publish_rolls_back_and_keeps_draft(self):
        disk = self.put("a.txt", "old")
        self.ws.write("new/child", "created")
        self.ws.write("a.txt", "new")
        draft = self.ws.changes()
        publish = self.ws._publish

        def interrupt_second(edit, journal):
            if edit.path == disk:
                raise KeyboardInterrupt
            publish(edit, journal)

        with patch.object(self.ws, "_publish", interrupt_second), self.assertRaises(KeyboardInterrupt):
            self.ws.apply()
        self.assertEqual(list(self.root.iterdir()), [disk])
        self.assertEqual(disk.read_bytes(), b"old")
        self.assertEqual(self.ws.changes(), draft)
        self.ws.apply()
        self.assertEqual(disk.read_bytes(), b"new")
        self.ws.undo()
        self.assertEqual(disk.read_bytes(), b"old")

    def test_interrupted_undo_restores_even_the_last_unlink_and_can_retry(self):
        disk = self.put("a.txt", "old")
        self.ws.write("new/child", "created")
        self.ws.write("a.txt", "new")
        self.ws.apply()
        publish = self.ws._publish

        def interrupt_after_delete(edit, journal):
            publish(edit, journal)
            if edit.after is None:
                raise KeyboardInterrupt

        with patch.object(self.ws, "_publish", interrupt_after_delete), self.assertRaises(KeyboardInterrupt):
            self.ws.undo()
        self.assertEqual(disk.read_bytes(), b"new")
        self.assertEqual((self.root / "new/child").read_bytes(), b"created")
        self.ws.undo()
        self.assertEqual(disk.read_bytes(), b"old")
        self.assertEqual(list(self.root.iterdir()), [disk])

    def test_ctrl_c_inside_replace_is_delivered_at_a_rollback_safe_point(self):
        disk = self.put("a.txt", "old")
        self.ws.write("a.txt", "new")
        replace = os.replace
        handler = signal.getsignal(signal.SIGINT)

        def interrupt_after_replace(source, target):
            replace(source, target)
            if disk.read_bytes() == b"new":
                interrupt_main()

        with patch("os.replace", interrupt_after_replace), self.assertRaises(KeyboardInterrupt):
            self.ws.apply()
        self.assertIs(signal.getsignal(signal.SIGINT), handler)
        self.assertEqual(disk.read_bytes(), b"old")
        self.assertEqual(list(self.root.iterdir()), [disk])
        self.ws.apply()
        self.assertEqual(disk.read_bytes(), b"new")

    @unittest.skipUnless(os.name == "nt", "Windows read-only destination semantics")
    def test_readonly_destination_does_not_leave_a_readonly_temp(self):
        disk = self.put("locked.txt", "old")
        disk.chmod(stat.S_IREAD)
        self.addCleanup(disk.chmod, stat.S_IWRITE)
        self.ws.write("locked.txt", "new")
        with self.assertRaises(PermissionError):
            self.ws.apply()
        self.assertEqual(disk.read_bytes(), b"old")
        self.assertEqual(list(self.root.iterdir()), [disk])

    def test_invalid_windows_paths_are_refused_even_on_other_platforms(self):
        for name in ("", ".", "..", "../outside", "a/../file", r"a\..\outside",
                     r"C:\outside", "D:outside", "//server/share/file", r"\rooted",
                     r"\\?\C:\file", "/absolute", "file:stream", "a/LPT2.txt", "nul",
                     "some./file", ".. /file", "a\x00b", "file "):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.ws.write(name, "new")
        self.assertEqual(self.ws.changes(), [])

    def test_ignored_paths_and_binary_files_are_not_readable_or_overwritable(self):
        forbidden = [".git/config", "src/.ENV.local", ".venv/bin/tool", "node_modules/x/a.js",
                     "__pycache__/file.pyc", "build/bundle.js", "keys/id_rsa", "x/credentials.json",
                     "secrets.yml", "server.PEM", "private.key", "binary", "invalid", "controls", "large"]
        for name in forbidden[:-4]:
            self.put(name, "placeholder")
        self.put("binary", b"a\x00b")
        self.put("invalid", b"\xff")
        self.put("controls", b"\x01\x02\x03")
        self.put("large", b"x" * (3 * 1024 * 1024))
        self.put("src/ok.py", "pass")
        self.assertEqual(self.ws.files(), ["src/ok.py"])
        for name in forbidden:
            with self.subTest(name=name):
                with self.assertRaises((ValueError, OSError)):
                    self.ws.read(name)
                with self.assertRaises((ValueError, OSError)):
                    self.ws.write(name, "new")
        with self.assertRaises(ValueError):
            self.ws.write("src/ok.py", "invalid\x00text")

    def test_reparse_points_are_rechecked_before_publication(self):
        outside = self.scratch / "elsewhere"
        outside.mkdir()
        (outside / "data").write_bytes(b"private")
        self.ws.write("sub/new", "staged")
        alias = self.root / "sub"
        if os.name == "nt":
            import _winapi
            _winapi.CreateJunction(str(outside), str(alias))
        else:
            alias.symlink_to(outside, target_is_directory=True)
        clean = Workspace(self.root)
        self.assertEqual(clean.files(), [])
        for operation in (lambda: clean.read("sub/data"), lambda: clean.write("sub/data", "bad"),
                          self.ws.apply, lambda: Workspace(alias)):
            with self.assertRaises((ValueError, OSError)):
                operation()
        self.assertFalse((outside / "new").exists())

    def test_hard_links_are_not_copied_or_modified(self):
        outside = self.scratch / "external"
        outside.write_bytes(b"outside")
        os.link(outside, self.root / "alias")
        self.assertEqual(self.ws.files(), [])
        with self.assertRaises((ValueError, OSError)):
            self.ws.write("alias", "bad")
        self.assertEqual(outside.read_bytes(), b"outside")

    def test_check_imports_overlay_in_disposable_cwd_with_clean_environment(self):
        disk = self.put("solution.py", "value = 1\n")
        self.put(".env", "placeholder")
        self.put("input.txt", "Привет")
        self.ws.write("solution.py", "value = 42\n")
        self.ws.write("pkg/message.py", "from solution import value\n")
        os.environ["RIVET_TEST_PARENT_ONLY"] = "marker"
        self.addCleanup(os.environ.pop, "RIVET_TEST_PARENT_ONLY")
        result = self.ws.check('''
from pathlib import Path
from pkg.message import value
import os
assert not Path('.env').exists()
assert 'RIVET_TEST_PARENT_ONLY' not in os.environ
print(Path('input.txt').read_text(), value)
Path('solution.py').write_text('disposable')
Path('made-by-check').touch()
''', timeout=5)
        self.assertTrue(result["ok"], result["output"])
        self.assertEqual(result["output"].strip(), "Привет 42")
        self.assertEqual(disk.read_bytes(), b"value = 1\n")
        self.assertEqual(self.ws.read("solution.py"), "value = 42\n")
        self.assertFalse((self.root / "made-by-check").exists())
        self.assertEqual(list(self.scratch.iterdir()), [self.root])

    def test_check_reports_errors_and_bounds_output_and_runtime(self):
        failure = self.ws.check("raise ValueError('diagnostic')")
        self.assertFalse(failure["ok"])
        self.assertIn("ValueError: diagnostic", failure["output"])
        noisy = self.ws.check("print('x' * 500_000)")
        self.assertTrue(noisy["ok"])
        self.assertLess(len(noisy["output"]), 32_768)
        self.assertIn("truncat", noisy["output"].lower())
        start = time.monotonic()
        slow = self.ws.check("import time; time.sleep(15)", timeout=0.3)
        self.assertFalse(slow["ok"])
        self.assertIn("timeout", slow["output"].lower())
        self.assertLess(time.monotonic() - start, 5)
        self.assertEqual(list(self.scratch.iterdir()), [self.root])

    def test_verification_checks_top_level_cases_and_runners(self):
        for call in ('Sample().run()', 'unittest.TextTestRunner().run(Sample())'):
            for body, expected in [('pass', True), ('self.fail()', False),
                                   ('with self.subTest(): self.skipTest("offline")', False)]:
                with self.subTest(call=call, body=body):
                    code = ('import unittest\nclass Sample(unittest.TestCase):\n'
                            f'    def runTest(self):\n        {body}\n{call}')
                    result = self.ws.check(code, verify=True)
                    self.assertIs(result['ok'], expected, result['output'])
                    if not expected:
                        self.assertIn('unittest:', result['output'])

    def test_successful_case_cannot_certify_an_early_exit(self):
        result = self.ws.check('import unittest\nunittest.FunctionTestCase(lambda: None).run()\n'
                               'raise SystemExit(0); assert False', verify=True)
        self.assertFalse(result['ok'])
        self.assertIn('check ended early', result['output'])

    def test_python_children_round_trip_utf8_when_output_is_redirected(self):
        self.ws.write('main.py', "print('Казань · Вега 72° — 星')\n")
        result = self.ws.check('''
import subprocess, sys
out = subprocess.check_output([sys.executable, 'main.py'], text=True)
assert out.strip() == 'Казань · Вега 72° — 星', repr(out)
print(out.strip())
''')
        self.assertTrue(result['ok'], result['output'])
        self.assertEqual(result['output'].strip(), 'Казань · Вега 72° — 星')

    def test_check_reaps_descendants_even_when_the_script_finishes(self):
        start = time.monotonic()
        result = self.ws.check('''
import subprocess, sys
child = subprocess.Popen([sys.executable, '-I', '-B', '-c', 'import time; time.sleep(8)'])
print('launched')
''', timeout=3)
        self.assertTrue(result["ok"], result["output"])
        self.assertIn("launched", result["output"])
        self.assertLess(time.monotonic() - start, 5)
        self.assertEqual(list(self.scratch.iterdir()), [self.root])


if __name__ == "__main__":
    unittest.main()
