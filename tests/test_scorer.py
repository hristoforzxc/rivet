import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from bench import corpus, local
from bench.scorer import score
from rivet.workspace import Workspace


class ScorerTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(
            dir=Path.cwd(), prefix=".rivet-scorer-tests-")))
        self.enterContext(patch.object(tempfile, "tempdir", str(self.root)))

    def test_snapshot_replays_in_a_clean_interpreter_and_throwaway_tree(self):
        workspace = Workspace(self.root)
        workspace.write("pkg/data.py", "value = 'чай'\n")
        workspace.write("note.txt", "чай")
        workspace.write("sitecustomize.py", "raise SystemExit(1)")
        files = {name: workspace.read(name) for name in workspace.files()}
        tests = """
assert __name__ == '__main__' and __debug__
assert 'os' not in globals() and 'sys' not in globals()
import os, sys
from pathlib import Path
assert sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode
assert 'PYTHONPATH' not in os.environ and 'RIVET_PARENT_ONLY' not in os.environ
assert sys.path[0] == os.getcwd()
assert set(os.listdir()) == {'pkg', 'note.txt', 'sitecustomize.py'}
from pkg.data import value
assert Path('note.txt').read_text() == value == 'чай'
Path('note.txt').unlink()
"""
        with patch.dict(os.environ, PYTHONPATH=str(self.root), RIVET_PARENT_ONLY="1"):
            for _ in range(2):
                result = score(files, tests)
                self.assertEqual(set(result), {"passed", "reason", "elapsed"})
                self.assertIs(result["passed"], True, result)
                self.assertIsInstance(result["reason"], str)
                self.assertIsInstance(result["elapsed"], float)
                self.assertGreater(result["elapsed"], 0)
        self.assertEqual(files, {name: workspace.read(name) for name in workspace.files()})
        self.assertEqual(list(self.root.iterdir()), [])

    def test_reports_innermost_test_line_without_disclosing_output_or_source(self):
        tests = "from nested.private_module import f\ndef check():\n    f()\ncheck()"
        for kind, expected in (("ValueError", "ValueError"), ("PrivateDetail", "Exception")):
            source = ("class PrivateDetail(Exception): pass\n"
                      "def f():\n    print('private output')\n"
                      f"    raise {kind}('private message')")
            with self.subTest(kind=kind):
                result = score({"nested/private_module.py": source}, tests)
                self.assertIs(result["passed"], False)
                self.assertRegex(result["reason"], rf"^{expected} at test line 3$")

    def test_output_volume_cannot_hide_the_verdict(self):
        files = {"solution.py": "import os\nfor fd in (1, 2): os.write(fd, b'x' * 100000)"}
        self.assertTrue(score(files, "import solution")["passed"])
        failure = score(files, "import solution\nassert False")
        self.assertFalse(failure["passed"])
        self.assertIn("AssertionError", failure["reason"])

    def test_requires_both_normal_completion_and_a_successful_exit(self):
        for source, reason in (("raise SystemExit(0)", "SystemExit"),
                               ("import os; print('PASS'); os._exit(0)", "exit"),
                               ("import atexit, os; atexit.register(os._exit, 5)", "exit"),
                               ("def broken(:", "SyntaxError")):
            with self.subTest(source=source):
                result = score({"solution.py": source}, "import solution")
                self.assertIs(result["passed"], False)
                self.assertIn(reason, result["reason"])

    def test_timeout_stops_execution_and_cleans_up(self):
        start = time.monotonic()
        result = score({"solution.py": "import time; time.sleep(15)"}, "import solution", 0.4)
        self.assertLess(time.monotonic() - start, 5)
        self.assertFalse(result["passed"])
        self.assertEqual(result["reason"], "timeout")
        self.assertEqual(list(self.root.iterdir()), [])

    def test_rejects_invalid_snapshots_and_harness_inputs(self):
        for path in ("", "../escape", "a//b", "./a", "a/../b", r"a\b", r"C:\outside",
                     "//server/share", "/root", "x:stream", "NUL.txt", "a. ", "x\0y", None):
            with self.subTest(path=path), self.assertRaises(ValueError):
                score({path: ""}, "assert True")
        for files in ([], {"x": None}, {"a": "", "a/b": ""}, {"a.py": "", "A.py": "pass"}):
            with self.subTest(files=files), self.assertRaises(ValueError):
                score(files, "assert True")
        for tests in (None, " \n", "if :"):
            with self.subTest(tests=tests), self.assertRaises(ValueError):
                score({}, tests)
        for timeout in (0, -1, float("nan"), float("inf")):
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                score({}, "assert True", timeout)

    def test_interpreter_startup_failures_are_not_scores(self):
        with patch("subprocess.Popen", side_effect=OSError("missing interpreter")):
            with self.assertRaises(OSError):
                score({}, "assert True")
        with patch("rivet.workspace._BOOTSTRAP", "raise RuntimeError('setup')"):
            with self.assertRaises(OSError):
                score({}, "assert True")

    def test_bundled_tasks_accept_working_submissions_and_detect_faults(self):
        rows = {row["id"]: row for row in corpus.tasks() + local.tasks()}
        examples = {
            "humaneval-8": "from math import prod\ndef sum_product(numbers): return sum(numbers), prod(numbers)",
            "mbpp-4": "def heap_queue_largest(nums, n): return sorted(nums, reverse=True)[:n]",
            "mbpp-6": "def differ_At_One_Bit_Pos(a, b): return (a ^ b).bit_count() == 1",
        }
        for name, source in examples.items():
            with self.subTest(task=name):
                tests = rows[name]["tests"]
                result = score({"solution.py": source}, tests)
                self.assertTrue(result["passed"], result)
                broken = source.partition("return")[0] + "return None"
                self.assertFalse(score({"solution.py": broken}, tests)["passed"])
        picking = rows["workshop-picking"]
        failure = score(picking["files"], picking["tests"])
        self.assertFalse(failure["passed"])
        self.assertIn("AssertionError", failure["reason"])
