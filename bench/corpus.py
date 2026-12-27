"""Offline HumanEval and sanitized MBPP tasks. Rebuild: python -m bench.corpus --rebuild."""

import ast
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import warnings


_DATA = Path(__file__).with_name("data")
_UPSTREAM = {
    "humaneval": (
        "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz",
        "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef",
    ),
    "mbpp": (
        "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/sanitized-mbpp.json",
        "ca95deaa9a01ef0a6f439f88bcf0dd3db3563d22f22aad6cae04ebb9a8d8c8e9",
    ),
}
_BUNDLED = {
    "humaneval": "126998bda3f312907382ddd565d314356a844a034b35fdc15a91214e1eabd9e0",
    "mbpp": "dd0292087828e91621ed43ec6b740679bba8f3bba2398955a9c3072bef841b12",
}
_INSTRUCTIONS = (
    "Create a standalone solution.py in the project root using Python 3.12 and the standard library. "
    "Implement the following importable function with the exact name, parameter order and defaults. "
    "Return the result; do not read input or print on import.\n\n"
)


def _verify(data: bytes, expected: str, name: str) -> None:
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"{name}: SHA-256 mismatch")


def tasks() -> list[dict]:
    """Return fresh tasks in source order. Only prompt and files are public."""
    result = []
    for suite, digest in _BUNDLED.items():
        path = _DATA / f"{suite}.json"
        data = path.read_bytes().replace(b"\r\n", b"\n")
        _verify(data, digest, path.name)
        for row in json.loads(data):
            result.append({
                "id": f"{suite}-{row['number']}",
                "suite": suite,
                "prompt": _INSTRUCTIONS + row["signature"] + "\n\n" + row["description"],
                "files": {},
                "tests": row["tests"],
            })
    return result


# Dataset preparation is deliberately separate from the offline reader. Only
# these four fields are serialized, never a source row or a target function body.
def _record(number: int, fn: ast.FunctionDef, description: str, tests: str) -> dict:
    signature = f"def {fn.name}({ast.unparse(fn.args)})"
    if fn.returns is not None:
        signature += " -> " + ast.unparse(fn.returns)
    names = {n.id for part in (fn.args, fn.returns) if part is not None
             for n in ast.walk(part) if isinstance(n, ast.Name)}
    imports = sorted(names & {"Any", "List", "Optional", "Tuple"})
    if imports:
        signature = f"from typing import {', '.join(imports)}\n{signature}"
    return {"number": number, "signature": signature + ":", "description": description, "tests": tests}


def _humaneval(row: dict) -> dict:
    number = int(row["task_id"].removeprefix("HumanEval/"))
    module = ast.parse(row["prompt"])
    functions = {n.name: n for n in module.body if isinstance(n, ast.FunctionDef)}
    fn = functions[row["entry_point"]]
    setup = [f"from solution import {fn.name}"]
    # The original check refers to these public helpers as globals. Keep them
    # in the check namespace, independent of any helpers the submission defines.
    if number in (32, 38, 50):
        if number == 32:
            setup.append("import math")
        helper = {32: "poly", 38: "encode_cyclic", 50: "encode_shift"}[number]
        setup.append(ast.get_source_segment(row["prompt"], functions[helper]))
    if number in (38, 50, 53):
        setup.extend(["import random", "random.seed(42)"])
    tests = "\n".join([*setup, row["test"], f"check({fn.name})", ""])
    # HumanEval's public prompt includes examples and sometimes complete helpers.
    return _record(number, fn, row["prompt"], tests)


# In this release MBPP answer links and source annotations trail the task text.
_MBPP_LINK = re.compile(r"\b(?:https?://|www\.|geeksforgeeks\.org\b|w3resource\.com\b)", re.I)


def _mbpp(row: dict) -> dict:
    number = row["task_id"]
    assertions = "\n".join(row["test_list"])
    calls = {n.func.id for n in ast.walk(ast.parse(assertions))
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    # Intersect with definitions rather than removing builtins: MBPP/126 is sum.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "invalid escape sequence", SyntaxWarning)
        module = ast.parse(row["code"])
    fn, = (n for n in module.body if isinstance(n, ast.FunctionDef) and n.name in calls)
    setup = [*row["test_imports"], f"from solution import {fn.name}"]
    if number == 596:  # Upstream assumes sys from the submission is in scope.
        setup.append("import sys")
    description = _MBPP_LINK.split(row["prompt"], maxsplit=1)[0].strip()
    return _record(number, fn, description, "\n".join([*setup, assertions, ""]))


def _rebuild() -> None:
    from urllib.request import urlopen

    for suite, (url, digest) in _UPSTREAM.items():
        with urlopen(url, timeout=30) as response:
            raw = response.read()
        _verify(raw, digest, suite)
        if suite == "humaneval":
            records = [_humaneval(json.loads(line)) for line in gzip.decompress(raw).splitlines()]
        else:
            records = [_mbpp(row) for row in json.loads(raw)]
        data = (json.dumps(records, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        _verify(data, _BUNDLED[suite], f"generated {suite}.json")
        (_DATA / f"{suite}.json").write_bytes(data)
        print(suite, len(records), sha256(data).hexdigest())


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true", required=True)
    parser.parse_args()
    _rebuild()
