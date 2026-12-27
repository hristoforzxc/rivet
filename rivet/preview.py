"""Explicit Python runs in a disposable copy of the supplied workspace."""

import json
from pathlib import Path
import secrets

from .workspace import Workspace


class ScriptPathError(ValueError):
    """A user-facing validation error distinguishing absent files from invalid paths."""

    def __init__(self, message: str, *, missing: bool = False):
        super().__init__(message)
        self.missing = missing


def _location(location, versions):
    if not isinstance(location, dict):
        return
    path, line = location.get('path'), location.get('line')
    if isinstance(path, str) and path not in versions:
        # Windows preserves the first spelling of a shared directory.
        # Return the workspace spelling so the editor reuses its tab.
        relative = Path(path)
        path = next((p for p in versions if Path(p) == relative), None)
    if (isinstance(path, str) and path in versions and location.get('version') == versions[path]
            and type(line) is int and line > 0):
        return dict(path=path, line=line, version=versions[path])


def run_tests(workspace: Workspace, *, expected_versions=None, timeout: float = 10, first_failure=None,
              versions=None) -> dict:
    """Run discovery once; optionally collect the first diagnostic separately from the grouped report."""
    # Keep diagnostics distinct from counters even if a test prints a runner's
    # summary of its own. Only Workspace.check decides whether the run passed.
    marker = 'rivet-' + secrets.token_hex(16) + ':'
    if versions is None:
        versions = {}
    else:
        versions.clear()
    if first_failure is not None:
        first_failure.clear()
    setup = f'marker = {marker!r}\ncollect_first = {first_failure is not None}\n'
    result = workspace.check(setup + _DISCOVER, timeout=timeout, verify=True,
                             versions=versions, expected_versions=expected_versions)
    output, sep, tail = result['output'].rpartition(marker)
    if sep and '\n' in tail:
        line, _, rest = tail.partition('\n')
        if first_failure is not None and marker in output:
            output, _, first_failure['output'] = output.rpartition(marker)
        result['output'] = output + rest
        try:
            metadata = json.loads(line)
        except (ValueError, RecursionError):
            return result  # Interrupted output cannot serve as navigation data.
        counts = metadata.get('summary') if isinstance(metadata, dict) else None
        if (isinstance(counts, dict) and counts.keys() == {'run', 'errors', 'failures', 'skipped',
                                                          'expected_failures', 'unexpected_successes'}
                and all(type(n) is int and n >= 0 for n in counts.values())):
            result['summary'] = counts
            if location := _location(metadata.get('location'), versions):
                result['location'] = location
                related = metadata.get('related')
                if first_failure is not None and isinstance(related, list):
                    for item in related[:2]:
                        if target := _location(item, versions):
                            name, offset = item.get('name'), item.get('read_offset')
                            if isinstance(name, str) and len(name) <= 160 and type(offset) is int and offset >= 0:
                                first_failure.setdefault('related', []).append(dict(
                                    path=target['path'], line=target['line'], name=name, read_offset=offset))
    return result


_DISCOVER = r'''
import ast
import json
import linecache
import os
import re
import sys
import traceback
import unittest
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from io import StringIO
from pathlib import Path
from types import FunctionType, MethodType, ModuleType

root = Path.cwd().resolve()
folder = root / 'tests'
package = (folder / '__init__.py').is_file()
report_stream = sys.stdout.buffer
import_locations = {}
compiled = {}

def remember_source(event, args):
    if event != 'compile':
        return
    source, filename = args
    if not isinstance(filename, str) or filename.startswith('<'):
        return
    # run_path can leave a relative filename in the traceback after chdir
    # unwinds. Capture both its directory and the bytes the compiler saw.
    origin = None
    try:
        name = Path(filename).resolve().relative_to(root).as_posix()
        if isinstance(source, bytes) and len(name.encode('utf-8')) <= 768:
            origin = (name, sha256(source).hexdigest())
    except (OSError, ValueError, RuntimeError):
        pass
    previous = compiled.setdefault(filename, origin)
    if previous != origin:
        compiled[filename] = None  # Multiple paths or versions share this traceback name.
    if origin or previous:
        # A test may restore cwd or overwrite an imported file before raising.
        # Pin lines to the bytes compiled, using Python's universal newlines.
        # Retain CRLF widths for the editor's character offsets.
        lines = StringIO(source.decode('utf-8-sig', 'replace'), newline='').readlines() if compiled[filename] else []
        linecache.cache[filename] = (len(source) if lines else 0, None, lines, filename)

sys.addaudithook(remember_source)

def source_location(exc, tb):
    # Start at the deepest project frame. The syntax error itself is not a
    # traceback frame, so its file takes precedence over its import site.
    frames = [(frame.f_code.co_filename, line) for frame, line in traceback.walk_tb(tb)]
    if isinstance(exc, SyntaxError) and exc.filename:
        frames.append((exc.filename, exc.lineno))
    for filename, line in reversed(frames):
        origin = compiled.get(filename)
        if origin and line:
            path, version = origin
            return dict(path=path, line=line, version=version)

def binding(expr, local, namespace):
    # Resolve aliases and re-exports in the failing frame without invoking a
    # project's properties, __getattr__, factories or the failed call again.
    if isinstance(expr, ast.Name):
        return local.get(expr.id, namespace.get(expr.id))
    if isinstance(expr, ast.Attribute):
        owner = binding(expr.value, local, namespace)
        if type(owner) is ModuleType or type(owner) is type:
            return vars(owner).get(expr.attr)
        if owner is not None and type(type(owner)) is type:
            return vars(type(owner)).get(expr.attr)

def relevant_expressions(tree, line):
    for scope in ast.walk(tree):
        body = getattr(scope, 'body', None)
        if not isinstance(body, list):
            continue
        for i, stmt in enumerate(body):
            if (isinstance(stmt, (ast.Expr, ast.Assert, ast.Return, ast.Assign, ast.AnnAssign))
                    and stmt.lineno <= line <= stmt.end_lineno):
                yield stmt
                # Also handle `actual = operation(...); self.assertEqual(actual, ...)`.
                previous = body[i-1] if i else None
                if isinstance(previous, ast.Assign) and len(previous.targets) == 1:
                    name = previous.targets[0]
                    if isinstance(name, ast.Name) and any(isinstance(n, ast.Name) and n.id == name.id
                                                         for n in ast.walk(stmt)):
                        yield previous.value
                return

def related_definitions(tb, location):
    # An ordinary assertion only points at the test: the call already returned.
    # Use actual code objects as hints, never infer a definition from stdout.
    for frame, line in traceback.walk_tb(tb):
        filename = frame.f_code.co_filename
        if line != location['line'] or compiled.get(filename) != (location['path'], location['version']):
            continue
        size, _, lines, _ = linecache.cache[filename]
        if size > 256000:
            return
        tree = ast.parse(''.join(lines))
        seen = set()
        for stmt in relevant_expressions(tree, line):
            for node in ast.walk(stmt):
                if not isinstance(node, ast.Call):
                    continue
                fn = binding(node.func, frame.f_locals, frame.f_globals)
                if type(fn) is MethodType or type(fn) is classmethod or type(fn) is staticmethod:
                    fn = fn.__func__
                if type(fn) is not FunctionType:
                    continue
                code = fn.__code__
                origin = compiled.get(code.co_filename)
                if not origin or origin[0] == location['path'] or code in seen:
                    continue
                seen.add(code)
                first = code.co_firstlineno
                source = linecache.cache[code.co_filename][2]
                offset = max(0, sum(map(len, source[:first-1])) - 1000)
                yield dict(path=origin[0], version=origin[1], name=code.co_name[:160], line=first, read_offset=offset)
                if len(seen) == 2:
                    return
        return

class ProjectLoader(unittest.TestLoader):
    def _find_test_path(self, full_path, pattern):
        self.import_error = None
        try:
            tests, recurse = super()._find_test_path(full_path, pattern)
            # unittest normally skips a subtree without __init__.py. Recurse
            # only below tests/, preserving package hooks and dotted names.
            if tests is None and not recurse:
                path = Path(full_path)
                if (folder in path.parents and path.is_dir() and '.' not in path.name
                        and not (path / '__init__.py').is_file()):
                    recurse = True
            # unittest replaces the original exception with a synthetic case.
            # Retain its real location, never parse filenames out of logs.
            if self.import_error and tests:
                for case in tests:
                    if isinstance(case, unittest.loader._FailedTest):
                        import_locations[id(case)] = self.import_error
            return tests, recurse
        finally:
            os.chdir(root)

    def _get_module_from_name(self, name):
        try:
            return self.load_module(name)
        except Exception as exc:
            self.import_error = source_location(exc, exc.__traceback__)
            raise

class RootLoader(ProjectLoader):
    # When both exist, Python imports the tests package instead of tests.py.
    # Give only the file a separate identity, keeping normal discovery hooks.
    def _get_name_from_path(self, path):
        name = super()._get_name_from_path(path)
        if package and name == 'tests' and Path(path).is_file():
            return '_rivet_root_tests'
        return name

    def load_module(self, name):
        if name != '_rivet_root_tests':
            return unittest.TestLoader._get_module_from_name(self, name)
        spec = spec_from_file_location(name, root / 'tests.py')
        module = module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

class PlainTestsLoader(ProjectLoader):
    # Discover from tests/ for bare helper imports, but keep test modules
    # distinct from files with the same name at the project root.
    def load_module(self, name):
        return unittest.TestLoader._get_module_from_name(self, 'tests.' + name)

class ProjectResult(unittest.TextTestResult):
    separator1 = '=' * 32
    separator2 = '-' * 32
    location = None
    first_group = None
    related = ()

    def getDescription(self, test):
        return test.id()

    def record(self, test, err, group):
        if self.errors or self.failures or self.unexpectedSuccesses:
            return
        # The next entry in this group is the first failing case in execution
        # order. Two different tests may have the very same deepest frame.
        self.first_group = group
        self.location = import_locations.get(id(test)) or source_location(err[1], err[2])
        if collect_first and self.location:
            try:
                self.related = list(related_definitions(err[2], self.location))
            except (KeyError, TypeError, ValueError, SyntaxError, RecursionError, OverflowError):
                pass  # Navigation is optional and can never decide the result.

    def addError(self, test, err):
        self.record(test, err, self.errors)
        super().addError(test, err)

    def addFailure(self, test, err):
        self.record(test, err, self.failures)
        super().addFailure(test, err)

    def addSubTest(self, test, subtest, err):
        if err is not None:
            group = self.failures if issubclass(err[0], test.failureException) else self.errors
            self.record(test, err, group)
        super().addSubTest(test, subtest, err)

suite = RootLoader().discover(str(root))
if folder.is_dir() and not package:
    # A root tests.py might already have been executed (or skipped) by discovery.
    # Never import it a second time to set up the namespace for plain tests/.
    namespace = sys.modules.setdefault('tests', ModuleType('tests'))
    namespace.__path__ = [str(folder.resolve())]
    suite.addTests(PlainTestsLoader().discover(str(folder)))
if not suite.countTestCases():
    raise SystemExit('Тесты не найдены. Проверьте файлы test*.py в корне проекта и в tests/.')
report = StringIO()
runner = unittest.TextTestRunner(stream=report, verbosity=0, resultclass=ProjectResult)
result = runner.run(suite)
# The retained tail is 10 KB even if the project writes directly to stdout.
summary = dict(run=result.testsRun, failures=len(result.failures), errors=len(result.errors),
               skipped=len(result.skipped), expected_failures=len(result.expectedFailures),
               unexpected_successes=len(result.unexpectedSuccesses))
footer = marker + json.dumps(dict(summary=summary, location=result.location, related=result.related), ensure_ascii=False)

def frame_header(match):
    origin = compiled.get(match[1])
    return f'  File "{origin[0]}"' if origin else match[0]

def render(text, side):
    text = re.sub(r'(?m)^  File "([^"\n]+)"(?=, line \d)', frame_header, text)
    text = text.replace('File "' + str(root) + os.sep, 'File "')
    data = text.encode('utf-8', 'backslashreplace')
    if len(data) > 2 * side:
        data = data[:side] + b'\n... [diagnostics truncated] ...\n' + data[-side:]
    return data.decode('utf-8', 'ignore').encode('utf-8')

suffix = footer.encode('utf-8') + b'\n'
if collect_first:
    diagnostic = None
    if result.first_group:
        test, detail = result.first_group[0]
        label = 'FAIL' if result.first_group is result.failures else 'ERROR'
        diagnostic = f'{label}: {result.getDescription(test)}\n{detail}'
    elif result.unexpectedSuccesses:
        diagnostic = 'UNEXPECTED SUCCESS: ' + result.getDescription(result.unexpectedSuccesses[0])
    if diagnostic:
        suffix = marker.encode('utf-8') + render(diagnostic, 730) + suffix
# Leave room for both marked records and the runner's terminal status in the
# retained tail. Manual discovery keeps the original 4100-byte ends.
side = min(4100, (9800 - len(suffix)) // 2)
report_stream.write(render(report.getvalue(), side) + suffix)
report_stream.flush()
if result.shouldStop:
    raise SystemExit('Запуск тестов прерван.')
'''


def run_python(workspace: Workspace, path: str) -> dict:
    """Run a literal relative script path with the workspace's staged dependencies."""
    if not isinstance(path, str) or Path(path).suffix.lower() != ".py":
        raise ScriptPathError("Для запуска выберите файл Python (.py).")
    try:
        workspace.read(path)
    except FileNotFoundError as exc:
        raise ScriptPathError("Файл не найден.", missing=True) from exc
    except (OSError, ValueError) as exc:
        raise ScriptPathError("Проверьте путь, содержимое файла и права доступа.") from exc

    return workspace.check(
        "import runpy, sys\n"
        "from pathlib import Path\n"
        f"script = Path({path!r}).resolve()\n"
        "sys.path.insert(0, str(script.parent))\n"
        "sys.argv = [str(script)]\n"
        "runpy.run_path(str(script), run_name='__main__')\n"
    )
