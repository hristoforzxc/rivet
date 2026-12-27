"""Replay a text snapshot with private checks in Workspace's bounded interpreter."""

import builtins
import os
from pathlib import Path
import tempfile
import time

from rivet.workspace import Workspace


# Sent over stdin, never saved in the project. Reserve the original pipe for
# verdicts so even native writes and large volumes of output cannot bury them.
_RUNNER = '''
def evaluate(source, marker):
    import builtins, os
    write, channel = os.write, os.dup(1)
    with open(os.devnull, 'wb') as sink:
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)
    try:
        checks = compile(source, '<tests>', 'exec', dont_inherit=True)
    except (SyntaxError, ValueError, OverflowError, RecursionError):
        write(channel, b'invalid')
        return

    write(channel, b'ready:')
    try:
        exec(checks, {'__name__': '__main__'})
    except BaseException as exc:
        line = 0
        tb = exc.__traceback__
        while tb:
            if tb.tb_frame.f_code.co_filename == '<tests>':
                line = tb.tb_lineno
            tb = tb.tb_next
        name = type(exc).__name__
        if getattr(builtins, name, None) is not type(exc):
            name = 'Exception'
        write(channel, f'{name}:{line}'.encode('ascii'))
    else:
        write(channel, marker)
'''


def _reason(result: dict, marker: str) -> str:
    output = result["output"]
    if output == "invalid":
        raise ValueError("Invalid benchmark tests")
    if not output.startswith("ready:"):
        raise OSError("Scorer interpreter failed to start checks")
    if not result["ok"]:
        return "timeout" if "\n[timeout after " in output else "exit"
    verdict = output.removeprefix("ready:")
    if verdict == marker:
        return ""
    # Treat the child channel as untrusted, including exception names.
    name, _, line = verdict.partition(":")
    kind = vars(builtins).get(name)
    if (isinstance(kind, type) and issubclass(kind, BaseException)
            and line.isascii() and line.isdigit() and len(line) <= 7):
        return f"{name} at test line {line}" if line != "0" else name
    return "exit"


def score(files: dict[str, str], tests: str, timeout: float = 10, *, hash_seed=None) -> dict:
    """Score only a started submission. Invalid fixtures and runner failures raise."""
    start = time.monotonic()
    if not isinstance(files, dict) or not isinstance(tests, str) or not tests.strip():
        raise ValueError("Expected a file snapshot and nonempty tests")
    marker = os.urandom(16).hex()
    code = _RUNNER + f"\nevaluate({tests!a}, b'{marker}')\n"
    with tempfile.TemporaryDirectory(prefix=".rivet-score-") as root:
        workspace = Workspace(Path(root))
        seen = set()
        for path, text in files.items():
            # Workspace validates components and content, but accepts Windows
            # aliases for edits. A replay must identify each file exactly once.
            if not isinstance(path, str) or "\\" in path or path.casefold() in seen:
                raise ValueError("Invalid or duplicate snapshot path")
            seen.add(path.casefold())
            workspace.write(path, text)
        reason = _reason(workspace.check(code, timeout, hash_seed=hash_seed), marker)
    return {"passed": not reason, "reason": reason, "elapsed": time.monotonic() - start}
