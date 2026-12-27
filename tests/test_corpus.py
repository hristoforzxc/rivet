import ast
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from bench.corpus import tasks


class CorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = tasks()
        cls.by_id = {row["id"]: row for row in cls.rows}

    def test_complete_source_order_and_fresh_workspaces(self):
        self.assertEqual(len(self.rows), 164 + 427)
        self.assertEqual(len(self.by_id), len(self.rows))
        self.assertEqual([r["suite"] for r in self.rows], ["humaneval"] * 164 + ["mbpp"] * 427)
        self.assertEqual(list(self.by_id)[:164], [f"humaneval-{n}" for n in range(164)])
        mbpp = [int(r["id"].removeprefix("mbpp-")) for r in self.rows[164:]]
        self.assertEqual(mbpp, sorted(mbpp))
        self.assertEqual(mbpp[:5], [2, 3, 4, 6, 7])
        self.assertEqual(mbpp[-1], 809)
        copy = tasks()
        copy[0]["files"]["solution.py"] = ""
        self.assertEqual(self.rows[0]["files"], {})
        self.assertEqual(copy[1]["files"], {})

    def test_only_public_contracts_reach_candidates(self):
        counts = {"humaneval": 0, "mbpp": 0}
        for row in self.rows:
            with self.subTest(task=row["id"]):
                self.assertEqual(set(row), {"id", "suite", "prompt", "files", "tests"})
                self.assertEqual(row["files"], {})
                prompt = row["prompt"]
                self.assertIn("solution.py", prompt)
                self.assertNotRegex(prompt, r"check\(candidate\)|\bcanonical_solution\b")
                self.assertNotRegex(prompt, r"(?i)https?://|\bwww\.|\b[\w.-]+\.(?:org|com)\b")
                if row["suite"] == "mbpp":
                    self.assertNotRegex(prompt, r"\bassert\b")
                hidden = row["tests"]
                compile(hidden, row["id"], "exec")
                tree = ast.parse(hidden)
                names = [s.name for n in tree.body if isinstance(n, ast.ImportFrom)
                         and n.module == "solution" for s in n.names]
                self.assertEqual(len(names), 1)
                # A literal implementation of the API must import cleanly on 3.12,
                # independently of any helpers in the original public prompt.
                declaration = prompt.split("\n\n", 2)[1]
                self.assertIn(f"def {names[0]}(", declaration)
                namespace = {}
                exec(declaration + "\n    pass", namespace)
                self.assertIn(names[0], namespace)
                assertions = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
                self.assertTrue(assertions)
                counts[row["suite"]] += len(assertions)
        self.assertEqual(counts, {"humaneval": 1181, "mbpp": 1324})

    def test_humaneval_verbatim_public_prompts(self):
        # Digest of the pinned JSONL's prompt fields alone, in source order.
        # Includes docstring examples and public helpers, never test or canonical_solution.
        prompts = [r["prompt"].split("\n\n", 2)[2] for r in self.rows if r["suite"] == "humaneval"]
        data = json.dumps(prompts, ensure_ascii=False).encode("utf-8")
        self.assertEqual(sha256(data).hexdigest(),
                         "04a75f083504113bab47e3752df59b9762f8ee5820477e50956d26827c8a4f7f")

    def test_preserves_signatures_and_nonstandard_docstrings(self):
        def prompt(task):
            return self.by_id[task]["prompt"]

        self.assertIn("def has_close_elements(numbers: List[float], threshold: float) -> bool:", prompt("humaneval-0"))
        self.assertIn("grid of wells", prompt("humaneval-115"))  # import before the docstring
        self.assertIn("capacity <= 10", prompt("humaneval-115"))
        self.assertIn("[0,0,1,0]", prompt("humaneval-115"))
        self.assertIn("return string == string[::-1]", prompt("humaneval-10"))
        self.assertIn(">>> make_palindrome('cat')\n    'catac'", prompt("humaneval-10"))
        self.assertIn("assert list_sort(", prompt("humaneval-149"))  # public example
        self.assertNotIn("is_Power_Of_Two", prompt("mbpp-6"))
        self.assertIn("def differ_At_One_Bit_Pos(a, b):", prompt("mbpp-6"))
        self.assertIn("def sum(a, b):", prompt("mbpp-126"))
        self.assertIn("def find_First_Missing(array, start=0, end=None):", prompt("mbpp-627"))
        self.assertNotIn("171, 341", prompt("mbpp-752"))
        self.assertTrue(prompt("mbpp-765").endswith("Write a function to find nth polite number."))

    def run_submission(self, task, source, *, passes=True):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "solution.py").write_text(source, encoding="utf-8")
            run = subprocess.run(
                [sys.executable, "-I", "-B", "-S", "-X", "utf8", "-c",
                 "import os, sys\nsys.path.insert(0, os.getcwd())\nexec(sys.stdin.read(), {})"],
                input=self.by_id[task]["tests"], cwd=directory, capture_output=True,
                encoding="utf-8", timeout=10,
            )
        if passes:
            self.assertEqual(run.returncode, 0, run.stderr)
        else:
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("AssertionError", run.stderr)

    def test_distinct_candidate_and_check_namespaces(self):
        self.run_submission("humaneval-53", "def add(x, y): return x + y")
        self.run_submission("humaneval-53", "def add(x, y): return x - y", passes=False)
        self.run_submission("mbpp-126", """\
import builtins
def sum(a, b):
    return builtins.sum(d for d in range(1, min(a, b) + 1) if a % d == b % d == 0)
""")
        self.run_submission("mbpp-126", "def sum(a, b): return a + b", passes=False)
        self.run_submission("mbpp-596", "from sys import getsizeof as tuple_size")

    def test_checks_own_their_helpers(self):
        # A submission must not get to redefine the polynomial or the encoders.
        for task, source in {
            "humaneval-32": "def poly(xs, x): return 0\ndef find_zero(xs): return 0",
            "humaneval-38": "def encode_cyclic(s): return s\ndef decode_cyclic(s): return s",
            "humaneval-50": "def encode_shift(s): return s\ndef decode_shift(s): return s",
        }.items():
            with self.subTest(task=task):
                self.run_submission(task, source, passes=False)
