"""UTF-8 overlay, guarded publication and disposable Python checks."""

from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass, field
from difflib import unified_diff
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import signal
import stat
import subprocess
import sys
import tempfile
from threading import Thread, current_thread, main_thread


_FILE_LIMIT = 1024 * 1024
_DATA_LIMIT = 16 * 1024 * 1024
_COPY_LIMIT = 64 * 1024 * 1024
_COPY_FILES = 8192
_OUTPUT_LIMIT = 12_000
_MEMORY_LIMIT = 512 * 1024 * 1024
_IGNORED = {
    "__pycache__", "node_modules", "venv", "env", "vendor", "dist", "build", "target",
    "out", "coverage", "htmlcov", "runs", "opencode.json", "opencode.jsonc", "auth.json",
    "id_rsa", "id_dsa", "id_ed25519", "id_ecdsa", "package-lock.json", "yarn.lock",
}
_EXTENSIONS = (
    ".env", ".local", ".key", ".pem", ".p12", ".pfx", ".jks", ".keystore", ".crt", ".der",
    ".ppk", ".p8", ".kdbx", ".pyc", ".pyo", ".pyd", ".dll", ".so", ".exe", ".class",
    ".o", ".obj", ".bin", ".zip", ".gz", ".jar", ".png", ".gif", ".jpg", ".jpeg", ".pdf",
    ".db", ".sqlite", ".sqlite3", ".log", ".map", ".min.js", ".min.css", ".tmp", ".bak",
)
_SENSITIVE = re.compile(
    r"(?:^|[._-])(?:credentials?|secrets?|passwords?|passwd|tokens?|api[-_]?key|"
    r"private[-_]?key|service[-_]?account(?:[-_]?key)?)(?:$|[._-])"
)
_BINARY = re.compile(rb"[\x00-\x08\x0e-\x1f]")


def _allowed(name: str) -> bool:
    name = name.casefold()
    if name.startswith("."):
        return name in {".gitignore", ".gitattributes", ".editorconfig", ".github"}
    # Also reject device names, NTFS streams, DOS aliases and Win32 trimming on POSIX.
    return bool(name and name not in _IGNORED and not name.endswith((*_EXTENSIONS, " ", "."))
                and not _SENSITIVE.search(name) and not PureWindowsPath(name).is_reserved()
                and not re.search(r'[\x00-\x1f\ud800-\udfff<>:"/\\|?*]|~\d', name))


def _stat(path: Path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if (stat.S_ISLNK(info.st_mode) or
            getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError(f"Links are not allowed: {path.name}")
    return info


def _file_limit(path: Path) -> int:
    """Permit larger tabular files without lifting the bound on executable text."""
    if path.suffix.casefold() in ('.csv', '.tsv', '.json', '.jsonl', '.ndjson'):
        return _DATA_LIMIT
    return _FILE_LIMIT


def _validate(data: bytes, limit=_FILE_LIMIT):
    if len(data) > limit:
        raise ValueError("File too large")
    if _BINARY.search(data):
        raise ValueError("Binary data is not supported")


def _text(value: str, limit=_FILE_LIMIT) -> bytes:
    if not isinstance(value, str):
        raise ValueError("Expected UTF-8 text")
    data = value.encode("utf-8")
    _validate(data, limit)
    return data


@dataclass(frozen=True)
class _Edit:
    path: Path
    before: str | None
    after: str | None

    def inverse(self):
        return _Edit(self.path, self.after, self.before)

    def diff(self, name: str) -> str:
        source = "/dev/null" if self.before is None else f"a/{name}"
        lines = unified_diff((self.before or "").splitlines(True), (self.after or "").splitlines(True),
                             fromfile=source, tofile=f"b/{name}")
        # difflib emits unterminated lines verbatim; keep adjacent +/- lines distinct.
        return "".join(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
                       for line in lines) or f"--- {source}\n+++ b/{name}\n"


@dataclass
class _Journal:
    created: list[tuple[Path, os.stat_result]] = field(default_factory=list)
    published: list[_Edit] = field(default_factory=list)


@contextmanager
def _defer_ctrl_c():
    """Deliver SIGINT only after journaling a file or finishing transaction bookkeeping."""
    handler = signal.getsignal(signal.SIGINT)
    if current_thread() is not main_thread() or not callable(handler):
        yield lambda: None
        return

    pending = None

    def remember(signum, frame):
        nonlocal pending
        pending = (signum, frame)

    def checkpoint():
        nonlocal pending
        if pending is not None:
            args, pending = pending, None
            handler(*args)

    try:
        signal.signal(signal.SIGINT, remember)
        yield checkpoint
    finally:
        signal.signal(signal.SIGINT, handler)
        checkpoint()


class SnapshotChanged(ValueError):
    """An expected file was omitted or changed while preparing the working copy."""


def _positions(text, needle, limit=4):
    """Collect bounded exact starts, including overlapping matches."""
    starts = []
    offset = 0
    while len(starts) < limit:
        found = text.find(needle, offset)
        if found < 0:
            break
        starts.append(found)
        offset = found + 1
    return starts


def _edit_locations(text, old, new, exact):
    """Show what exists. Only an exact, unique match authorizes a replacement."""
    if exact:
        return 'ambiguous', exact
    if new and new != old and len(new.strip()) >= 8:
        positions = _positions(text, new)
        if len(positions) == 1:
            return 'replacement_present', positions
    if len(text) > _FILE_LIMIT or len(old) > 32_000:
        return 'missing', []
    lines = [line.strip() for line in old.splitlines() if len(line.strip()) >= 3]
    anchors = sorted(dict.fromkeys(lines), key=len, reverse=True)[:4]
    words = re.findall(r'[A-Za-z_][\w.-]{3,}', old[:2048])
    candidates = [a[:120] for a in anchors] + sorted(dict.fromkeys(words), key=len, reverse=True)[:3]
    best = []
    for anchor in candidates:
        positions = _positions(text, anchor)
        if positions and (not best or len(positions) < len(best)):
            best = positions
            if len(best) == 1:
                break
    return 'missing', best


class EditMismatch(ValueError):
    """Return exact slices of the bytes that rejected an edit, without a second read."""

    def __init__(self, text, old, new, starts):
        super().__init__('Expected exactly one match')
        kind, positions = _edit_locations(text, old, new, starts)
        slices = []
        for pos in positions[:3]:
            # Use character offsets just like read. Never normalize spaces or CRLF.
            width = 1050 // min(len(positions), 3)
            start = max(0, min(pos - width // 3, len(text) - width))
            excerpt = text[start:start + width]
            slices.append(dict(line=text.count('\n', 0, pos) + 1, read_offset=start, text=excerpt))
        self.context = dict(reason=kind, excerpts=slices)
        if starts:
            self.context['matches_at_least'] = len(starts)


class Workspace:
    def __init__(self, root: Path):
        self.root = Path(os.path.abspath(root))
        self._root_info = _stat(self.root)
        if not self._root_info or not stat.S_ISDIR(self._root_info.st_mode):
            raise NotADirectoryError(str(self.root))
        self._seen: dict[Path, str] = {}
        self._pending: dict[Path, _Edit] = {}
        self._undo: list[_Edit] = []
        self._created: list[tuple[Path, os.stat_result]] = []

    def _path(self, name: str) -> Path:
        if not isinstance(name, str):
            raise ValueError("Expected a relative file name")
        parts = name.replace("\\", "/").split("/")
        if not all(map(_allowed, parts)):
            raise ValueError("Invalid or excluded workspace path")
        return self.root.joinpath(*parts)

    def _inspect(self, path: Path):
        # Recheck ancestors even for previously staged paths: a directory may now be a junction.
        current = self.root
        info = _stat(current)
        if not info or not os.path.samestat(info, self._root_info):
            raise ValueError("Workspace root changed")
        for part in path.relative_to(self.root).parts:
            current /= part
            info = _stat(current)
            if not info:
                break
            if current != path and not stat.S_ISDIR(info.st_mode):
                raise NotADirectoryError(part)
        return info

    def _disk(self, path: Path) -> str | None:
        info = self._inspect(path)
        if info is None:
            return None
        limit = _file_limit(path)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > limit:
            raise ValueError(f"Not a supported text file: {path.name}")
        with path.open("rb") as stream:
            if not os.path.samestat(info, os.fstat(stream.fileno())):
                raise ValueError(f"File changed while opening: {path.name}")
            data = stream.read(limit + 1)
        _validate(data, limit)
        # No newline conversion: conflict detection and undo compare exact UTF-8 bytes.
        return data.decode("utf-8")

    def _entries(self, *, strict_io=False):
        for path, edit in self._pending.items():
            self._inspect(path)
            yield path, edit.after
        stack = [self.root]
        while stack:
            folder = stack.pop()
            if not self._inspect(folder):
                continue
            with os.scandir(folder) as entries:
                for entry in entries:
                    if not _allowed(entry.name):
                        continue
                    path = folder / entry.name
                    if path in self._pending:
                        continue
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            if _stat(path):
                                stack.append(path)
                            continue
                        text = self._disk(path)
                    except OSError:
                        if strict_io:
                            raise
                        continue
                    except ValueError:
                        continue
                    if text is not None:
                        yield path, text

    def files(self, *, strict_io=False) -> list[str]:
        return sorted(path.relative_to(self.root).as_posix() for path, _ in self._entries(strict_io=strict_io))

    def staged(self, name: str) -> bool:
        return self._path(name) in self._pending

    def can_create(self, name: str) -> bool:
        """Preflight a new draft path without reading an existing file or changing _seen."""
        try:
            path = self._path(name)
            return self._inspect(path) is None and not any(
                path in p.parents or p in path.parents for p in self._pending)
        except (ValueError, OSError):
            return False

    def _new_paths(self, names):
        """Resolve a bounded set of distinct leaf paths without creating anything."""
        if not isinstance(names, tuple) or not 1 <= len(names) <= 4:
            raise ValueError('Expected one to four new files')
        paths = {}
        for name in names:
            path = self._path(name)
            if path in paths or any(path in p.parents or p in path.parents for p in paths):
                raise ValueError('Output paths must name distinct files')
            if (not self.can_create(name) or path in self._seen or
                    path in self._pending and self._pending[path].before is not None):
                raise ValueError(f'Generation only creates new files: {name}')
            paths[path] = name
        return paths

    def stage_generated(self, files: dict[str, str]) -> list[str]:
        """Validate the entire group before exchanging the overlay in one step."""
        updates = {}
        changed = []
        for path, name in self._new_paths(tuple(files)).items():
            text = files[name]
            _text(text, _file_limit(path))
            if path not in self._pending or self._pending[path].after != text:
                updates[path] = _Edit(path, None, text)
                changed.append(name)
        if updates:
            self._pending = {**self._pending, **updates}
        return changed

    def small_draft(self, limit: int) -> dict[str, str]:
        """Return complete staged texts for review, or nothing if the overlay exceeds the limit."""
        result = {}
        for file, edit in self._pending.items():
            name = file.relative_to(self.root).as_posix()
            limit -= len(name) + len(edit.after)
            if limit < 0:
                return {}
            result[name] = edit.after
        return result

    def staged_versions(self) -> dict[str, str]:
        return {path.relative_to(self.root).as_posix(): hashlib.sha256(edit.after.encode('utf-8')).hexdigest()
                for path, edit in self._pending.items()}

    def matches_version(self, path: str, sha: str) -> bool:
        """Compare visible bytes without accepting concurrent disk changes as a new read."""
        file = self._path(path)
        if file in self._pending:
            self._inspect(file)
            text = self._pending[file].after
        else:
            text = self._disk(file)
        return text is not None and hashlib.sha256(text.encode('utf-8')).hexdigest() == sha

    def matches_snapshot(self, versions, remaining=None):
        """Compare the complete visible tree with the files copied for a check, without pinning reads."""
        try:
            for edit in self._pending.values():
                if remaining is not None:
                    remaining()
                self._verify(edit)
            count = 0
            for path, text in self._entries():
                if remaining is not None:
                    remaining()
                name = path.relative_to(self.root).as_posix()
                if versions.get(name) != hashlib.sha256(text.encode('utf-8')).hexdigest():
                    return False
                count += 1
            return count == len(versions)
        except (OSError, ValueError):
            return False

    def read_original(self, path: str) -> str | None:
        """Pin the pre-edit contents for conflict detection when restoring a draft."""
        file = self._path(path)
        if file in self._pending:
            return self._pending[file].before
        current = self._disk(file)
        if current is not None:
            self._seen[file] = current
        return current

    def read(self, path: str) -> str:
        file = self._path(path)
        if file in self._pending:
            self._inspect(file)
            return self._pending[file].after
        text = self._disk(file)
        if text is None:
            raise FileNotFoundError(path)
        self._seen[file] = text
        return text

    def write(self, path: str, text: str, *, new_only=False) -> bool:
        """Stage text, returning whether the visible bytes changed."""
        file = self._path(path)
        _text(text, _file_limit(file))
        if file in self._pending:
            self._inspect(file)
            before = self._pending[file].before
            current = self._pending[file].after
        else:
            if any(file in p.parents or p in file.parents for p in self._pending):
                raise ValueError("A staged file cannot also be a directory")
            before = self._disk(file)
            if file in self._seen and self._seen[file] != before:
                raise ValueError(f"File changed since read: {path}")
            current = before
        if new_only and before is not None:
            raise ValueError('Generation only creates new files')
        if current == text:
            return False
        if text == before:
            self._pending.pop(file, None)
        else:
            self._pending[file] = _Edit(file, before, text)
        return True

    def replace(self, path: str, old: str, new: str) -> bool:
        if not isinstance(old, str) or not old or not isinstance(new, str):
            raise ValueError("Expected a nonempty search string and a text replacement")
        file = self._path(path)
        if file in self._pending:
            text = self.read(path)
        else:
            # A failed search cannot silently refresh a stale full-write baseline.
            text = self._disk(file)
            if text is None:
                raise FileNotFoundError(path)
            if file in self._seen and self._seen[file] != text:
                raise ValueError(f'File changed since read: {path}. Read it again before editing.')
            self._seen[file] = text
        starts = _positions(text, old)
        if len(starts) != 1:
            raise EditMismatch(text, old, new, starts)
        return self.write(path, text.replace(old, new, 1))

    def changes(self) -> list[dict]:
        changes = []
        for edit in self._pending.values():
            name = edit.path.relative_to(self.root).as_posix()
            changes.append(dict(path=name, before=edit.before, after=edit.after, diff=edit.diff(name)))
        return sorted(changes, key=lambda item: item["path"])

    def _verify(self, edit: _Edit):
        if self._disk(edit.path) != edit.before:
            raise ValueError(f"File changed on disk: {edit.path.relative_to(self.root).as_posix()}")

    def _publish(self, edit: _Edit, journal: _Journal):
        path = edit.path
        if edit.after is None:
            self._verify(edit)
            path.unlink()
            journal.published.append(edit)
            return

        parent = self.root
        for part in path.parent.relative_to(self.root).parts:
            parent /= part
            if self._inspect(parent) is None:
                parent.mkdir()
                journal.created.append((parent, self._inspect(parent)))

        # Stage alongside the destination so the final operation stays on one volume.
        fd, name = tempfile.mkstemp(prefix=".rivet-", suffix=".tmp", dir=path.parent)
        temp = Path(name)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(edit.after.encode("utf-8"))
                stream.flush()
                os.fsync(stream.fileno())
            # On Windows chmod would copy a read-only flag onto the temporary file,
            # making cleanup fail precisely when the destination rejects replacement.
            if edit.before is not None and os.name == "posix":
                temp.chmod(stat.S_IMODE(path.lstat().st_mode))
            self._verify(edit)
            if edit.before is not None:
                os.replace(temp, path)
            elif os.name == "nt":
                os.rename(temp, path)  # Windows rename never overwrites a concurrent creation.
            else:
                os.link(temp, path)
            journal.published.append(edit)
        finally:
            temp.unlink(missing_ok=True)

    def _prune(self, created: list):
        for path, original in reversed(created):
            with suppress(OSError, ValueError):
                current = self._inspect(path)
                if current and original and os.path.samestat(current, original):
                    path.rmdir()  # Never remove a nonempty or pre-existing directory.

    @contextmanager
    def _commit(self, edits: list[_Edit]):
        for edit in edits:
            self._verify(edit)
        journal = _Journal()
        with _defer_ctrl_c() as checkpoint:
            try:
                for edit in edits:
                    self._publish(edit, journal)
                    checkpoint()
            except BaseException:
                # Try every inverse in reverse order even if one path has changed externally.
                with ExitStack() as rollback:
                    rollback.callback(self._prune, journal.created)
                    for edit in journal.published:
                        rollback.callback(self._publish, edit.inverse(), _Journal())
                raise
            self._seen.clear()
            yield journal.created

    def apply(self):
        if self._pending:
            edits = list(self._pending.values())
            undo = [edit.inverse() for edit in reversed(edits)]
            with self._commit(edits) as created:
                self._created = created
                self._undo = undo
                self._pending.clear()

    @property
    def can_undo(self) -> bool:
        """An apply committed and no newer edits are staged. Disk conflicts are checked on undo."""
        return bool(self._undo) and not self._pending

    def undo(self):
        if not self.can_undo:
            raise ValueError("Undo requires a previous apply and no staged changes")
        with self._commit(self._undo):
            self._prune(self._created)
            self._created.clear()
            self._undo.clear()

    def check(self, code: str, timeout: float = 10, *, hash_seed=None, verify=False, versions=None,
              expected_versions=None, capture=None, question=None, inferred_rules=None, group_ids=None) -> dict:
        """Run caller-approved code in a scratch copy, not an OS security sandbox."""
        if not isinstance(timeout, (float, int)) or not 0 < timeout < math.inf:
            raise ValueError("Expected a positive timeout")
        source = _text(code)
        if question is not None:
            if not isinstance(question, str) or len(question) > 500_000 or '\0' in question:
                raise ValueError('Invalid question data')
            # _text forbids NUL in Python. The remainder is UTF-8 data only.
            source += b'\0' + question.encode('utf-8')
        if inferred_rules is not None:
            if (question is not None or not capture or not isinstance(inferred_rules, list)
                    or not 1 <= len(inferred_rules) <= 64):
                raise ValueError('Expected bounded rule data for generation only')
            data = json.dumps(inferred_rules, allow_nan=False, ensure_ascii=True).encode('ascii')
            if len(data) > 32_768:
                raise ValueError('Rule data too large')
            source += b'\0\0' + data
        if group_ids is not None:
            if (question is not None or inferred_rules is not None or not capture or not expected_versions
                    or not isinstance(group_ids, dict) or not 2 <= len(group_ids) <= 8
                    or group_ids.keys() != expected_versions.keys()
                    or not all(isinstance(k, str) and len(k) <= 512 and isinstance(v, list) and v
                               for k, v in group_ids.items())
                    or sum(map(len, group_ids.values())) > 128_000
                    or not all(type(i) is int and 1 <= i <= 128_000 for rows in group_ids.values() for i in rows)):
                raise ValueError('Expected bounded group numbers for versioned inputs during generation only')
            source += b'\0\0' + json.dumps(group_ids, separators=(',', ':')).encode('ascii')
        capture_paths = {}
        if capture is not None:
            if not verify:
                raise ValueError('Generation requires a completed Python snippet')
            capture_paths = self._new_paths((capture,) if isinstance(capture, str) else capture)
        expected = {}
        for name, digest in (expected_versions or {}).items():
            if expected.setdefault(self._path(name), digest) != digest:
                raise SnapshotChanged('Conflicting versions for one file')
        with tempfile.TemporaryDirectory(prefix=".rivet-check-") as temp:
            home = Path(temp)
            work = home / "work"
            work.mkdir()
            # Pin the directory identity before execution. Reuse normal file,
            # link and UTF-8 checks when collecting the named outputs afterwards.
            generated = Workspace(work) if capture_paths else None
            total = 0
            for count, (path, text) in enumerate(self._entries(), 1):
                if path in capture_paths:
                    continue  # A previous draft must never look like a new result.
                data = text.encode("utf-8")
                total += len(data)
                if count > _COPY_FILES or total > _COPY_LIMIT:
                    raise ValueError("Workspace too large for a check")
                relative = path.relative_to(self.root)
                if versions is not None or path in expected:
                    # Compare the actual bytes passed to the interpreter, not a previous read.
                    digest = hashlib.sha256(data).hexdigest()
                    if path in expected and expected.pop(path) != digest:
                        raise SnapshotChanged(relative.as_posix())
                    if versions is not None:
                        versions[relative.as_posix()] = digest
                target = work / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
            if expected:
                raise SnapshotChanged('Missing file in working copy')
            for capture_path in capture_paths:
                # The file-only snapshot omits empty directories. Prepare the
                # target's parent in the disposable copy, never in the project.
                (work / capture_path.relative_to(self.root)).parent.mkdir(parents=True, exist_ok=True)
            result = _run(source, work, min(timeout, 60), hash_seed=hash_seed, verify=verify)
            # A successful process exit alone doesn't prove the snippet reached its end.
            if verify and result['ok'] and not (home / '.completed').is_file():
                result['ok'] = False
                result['output'] += '\n[check ended early: let the snippet run to completion]'
            if generated is not None and result['ok']:
                outputs = {}
                for name in capture_paths.values():
                    try:
                        outputs[name] = generated.read(name)
                    except FileNotFoundError:
                        raise ValueError('Python finished without creating the requested file: ' + name) from None
                if isinstance(capture, str):
                    result['artifact'] = outputs[capture]
                else:
                    result['artifacts'] = outputs
            return result


# The interpreter waits for stdin until it belongs to the job. Isolated mode omits cwd;
# add the staged import roots after loading the interpreter's own dependencies.
_BOOTSTRAP = f"""
import linecache, os, sys, traceback
if os.name == 'posix':
    import resource
    resource.setrlimit(resource.RLIMIT_AS, ({_MEMORY_LIMIT},) * 2)
    resource.setrlimit(resource.RLIMIT_FSIZE, ({_COPY_LIMIT},) * 2)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
source, _separator, _data = sys.stdin.buffer.read().partition(b'\\0')
if _separator and _data.startswith(b'\\0'):
    import json as _json
    _observations = _json.loads(_data[1:])
    if isinstance(_observations, dict):
        group_ids = _observations
    else:
        inferred_rules = _observations
    del _json, _observations
elif _separator:
    question = _data.decode('utf-8')
del _separator, _data
source = source.decode('utf-8')
linecache.cache['<check>'] = (len(source), None, source.splitlines(True), '<check>')
sys.excepthook = traceback.print_exception
def _workspace_path():
    root = os.getcwd()
    sys.path.insert(0, root)
    # A conventional src layout needs no installation. Keep root modules and
    # the standard library ahead of this fallback, as for an installed package.
    src = os.path.join(root, 'src')
    if os.path.isdir(src):
        sys.path.append(src)
"""


# Repeatable checks and manual test discovery use this runner. Observations,
# script previews and scoring retain their exit semantics. Don't infer failures from
# printed strings: a real TextTestRunner can return errors without exiting.
_VERIFY = '''
def _verify(source):
    # Resolve discovery's hashlib before a project module can shadow it.
    import ast, hashlib, os, sys, traceback, unittest
    _workspace_path()
    complete = os.path.abspath('../.completed')
    create = open
    failed = False
    ran = False
    completed_test = False
    expected_failure = False
    completed_results = None
    successful_part = None
    depth = 0
    # A test may run a TestCase of its own to inspect its result. Only the
    # outer case determines whether that assertion passed or was skipped.
    start = unittest.TestResult.startTest
    def started(self, test):
        nonlocal depth
        start(self, test)
        depth += 1
    unittest.TestResult.startTest = started
    def measured(run):
        def invoke(self, *args, **kwargs):
            nonlocal failed, ran, completed_test, completed_results
            if depth or completed_results is not None:
                return run(self, *args, **kwargs)
            # A directly invoked suite may record fixture errors after stopTest.
            # The private result used by debug() has no outcome to inspect.
            previous = 0
            if isinstance(self, unittest.BaseTestSuite):
                target = args[0] if args else kwargs.get('result')
                if not isinstance(target, unittest.TestResult):
                    return run(self, *args, **kwargs)
                previous = target.testsRun
            completed_results = {}
            try:
                result = run(self, *args, **kwargs)
                ran = True
                failed |= result.testsRun <= previous or result.shouldStop or not result.wasSuccessful()
                completed_test |= id(result) in completed_results
                return result
            finally:
                completed_results = None
        return invoke
    for runner in (unittest.TextTestRunner, unittest.TestSuite, unittest.BaseTestSuite):
        runner.run = measured(runner.run)
    # testsRun counts methods; skipped also counts individual subtests. A
    # partially skipped method can still contain successful subtests.
    subtest = unittest.TestResult.addSubTest
    def part(self, test, case, err):
        nonlocal successful_part
        if depth == 1 and err is None:
            successful_part = test
        subtest(self, test, case, err)
    unittest.TestResult.addSubTest = part
    stop = unittest.TestResult.stopTest
    def finished(self, test):
        nonlocal failed, ran, completed_test, successful_part, depth, expected_failure
        stop(self, test)
        depth -= 1
        if depth:
            return
        last_skip = self.skipped[-1][0] if self.skipped else None
        done = last_skip is not test and (getattr(last_skip, 'test_case', None) is not test or successful_part is test)
        # Expected failures are allowed alongside a real pass. On their own
        # they give no evidence of a working case on this revision.
        if self.expectedFailures and self.expectedFailures[-1][0] is test:
            done = False
            expected_failure = True
        successful_part = None
        if completed_results is None:  # Direct TestCase.run() without a runner.
            ran = True
            failed |= not self.wasSuccessful()
            completed_test |= done
        elif done:
            completed_results[id(self)] = self
    unittest.TestResult.stopTest = finished
    try:
        exec(compile(source, '<check>', 'exec'), globals())
    except SystemExit as exc:
        # A test runner may exit successfully only at the final statement.
        # Compare columns too: a later assertion can share its line.
        tb = exc.__traceback__.tb_next
        frame = traceback.extract_tb(tb, 1)[0]
        last = ast.parse(source).body[-1]
        if isinstance(last, ast.If) and not last.orelse:
            last = last.body[-1]
        if not (ran and exc.code in (None, 0) and (last.lineno, last.col_offset) == (frame.lineno, frame.colno)):
            raise
        direct_exit = tb.tb_next is None and isinstance(last, (ast.Expr, ast.Raise))
        while tb.tb_next:
            tb = tb.tb_next
        if not direct_exit and tb.tb_frame.f_code is not unittest.TestProgram.runTests.__code__:
            raise
    if failed:
        raise SystemExit('unittest: failed, stopped or no tests ran')
    if ran and not completed_test:
        if expected_failure:
            raise SystemExit('unittest: нет успешных тестов, только ожидаемые сбои или пропуски')
        raise SystemExit('unittest: все тесты пропущены')
    with create(complete, 'xb'):
        pass
_verify(source)
'''


@contextmanager
def _process_tree(process):
    if os.name != "nt":
        try:
            yield
        finally:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
        return

    import ctypes as ct
    from ctypes.wintypes import DWORD, HANDLE

    class ExtendedLimits(ct.Structure):
        # JOBOBJECT_EXTENDED_LIMIT_INFORMATION, including its nested basic limits.
        _fields_ = [("time_limits", ct.c_int64 * 2), ("flags", DWORD),
                    ("working_set", ct.c_size_t * 2), ("active", DWORD),
                    ("affinity", ct.c_size_t), ("priority", DWORD), ("scheduling", DWORD),
                    ("io", ct.c_uint64 * 6), ("process_memory", ct.c_size_t),
                    ("job_memory", ct.c_size_t), ("peaks", ct.c_size_t * 2)]

    kernel = ct.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = HANDLE
    job = HANDLE(kernel.CreateJobObjectW(None, None))
    if not job:
        raise ct.WinError(ct.get_last_error())
    try:
        limits = ExtendedLimits()
        limits.flags = 0x2000 | 0x200 | 0x8  # kill on close, aggregate memory, process count
        limits.job_memory = _MEMORY_LIMIT
        limits.active = 16
        if not kernel.SetInformationJobObject(job, 9, ct.byref(limits), ct.sizeof(limits)):
            raise ct.WinError(ct.get_last_error())
        if not kernel.AssignProcessToJobObject(job, HANDLE(int(process._handle))):
            raise ct.WinError(ct.get_last_error())
        yield
    finally:
        kernel.CloseHandle(job)


def _run(source: bytes, work: Path, timeout: float, *, hash_seed=None, verify=False) -> dict:
    home = str(work.parent)
    # -X utf8 applies only to this interpreter. A script's own redirected
    # Python children otherwise fall back to the Windows ANSI code page.
    env = dict(HOME=home, USERPROFILE=home, TEMP=home, TMP=home, TMPDIR=home,
               APPDATA=home, LOCALAPPDATA=home, PATH=os.defpath, PYTHONUTF8='1',
               PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1')
    if os.name == "nt":
        windows = os.environ["SystemRoot"]
        env.update(SystemRoot=windows, WINDIR=windows,
                   PATH=os.pathsep.join([str(Path(sys.executable).parent), str(Path(windows) / "System32")]))

    output = bytearray()
    truncated = False
    head = 2000 if verify else _OUTPUT_LIMIT
    timed_out = False
    flags = ['-I']
    if hash_seed is not None:
        if type(hash_seed) is not int or not 0 < hash_seed < 2**32:
            raise ValueError('Invalid Python hash seed')
        # -I ignores PYTHONHASHSEED. Keep safe paths, no user site and the
        # explicit clean environment when replaying reproducible evaluations.
        flags = ['-s', '-P']
        env['PYTHONHASHSEED'] = str(hash_seed)
    entry = _VERIFY if verify else "_workspace_path()\nexec(compile(source, '<check>', 'exec'))"
    command = [sys.executable, *flags, "-S", "-B", "-u", "-X", "utf8", "-c", _BOOTSTRAP + entry]
    with subprocess.Popen(command, cwd=work, env=env, start_new_session=os.name != "nt",
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
        def exchange():
            nonlocal truncated
            with suppress(BrokenPipeError), process.stdin:
                process.stdin.write(source)
            # Drain even after truncating so a verbose check can't block on a full pipe.
            while chunk := process.stdout.read1(65536):
                output.extend(chunk)
                if len(output) > _OUTPUT_LIMIT:
                    truncated = True
                    # Test runners usually put the traceback and verdict at the end.
                    del output[head:head + len(output) - _OUTPUT_LIMIT]

        reader = Thread(target=exchange, daemon=True)
        with _process_tree(process):
            reader.start()
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
        process.wait()
        reader.join()

    if truncated:
        output[head:head] = b'\n[output truncated]\n'
    text = output.decode("utf-8", "replace").replace("\r\n", "\n")
    if timed_out:
        text += f"\n[timeout after {timeout:g}s]"
    elif process.returncode and not text:
        text = f"[Python exited with code {process.returncode}]"
    return {"ok": not timed_out and process.returncode == 0, "output": text}
