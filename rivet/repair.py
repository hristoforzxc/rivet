"""Find a single local change consistent with explicit example calls.

Programs and examples are data for the bounded Python tracer. Nothing here
imports a project, looks for a test file, calls a provider or writes a patch.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import math
from time import monotonic
import tokenize
import warnings

from . import calculation
from .python_trace import Scope, Trace, _checked_program
from .trace_calls import BUILTINS, Symbol
from .trace_values import DataKeyError, Unsupported, require
from .repair_edits import edits

MAX_CANDIDATES = 512
MAX_SECONDS = 8.0
MAX_INPUT = 16384
MAX_CHECKS = 64
_INVALID = (ArithmeticError, LookupError, TypeError, SyntaxError, ValueError, RuntimeError, MemoryError,
            StopIteration, AttributeError, tokenize.TokenError)


@dataclass(frozen=True)
class Suggestion:
    status: str
    checked: int = 0
    failed: tuple[int, ...] = ()
    tried: int = 0
    source: str | None = None
    line: int | None = None
    operation: str | None = None


@dataclass(frozen=True)
class _Example:
    line: int
    expression: ast.expr
    name: str
    entry: str


def _parse(text):
    require(type(text) is str and len(text) <= MAX_INPUT and '\0' not in text)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', SyntaxWarning)
        tree = ast.parse(text)
    for index, node in enumerate(ast.walk(tree)):
        require(index < 2200)
    # ast.parse accepts some invalid programs, such as an out-of-loop break.
    # Compile for syntax and scope checks only. The bytecode is never executed.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', SyntaxWarning)
        compile(tree, '<input>', 'exec', dont_inherit=True)
    return tree


def _body(statements):
    if (statements and isinstance(statements[0], ast.Expr) and isinstance(statements[0].value, ast.Constant)
            and type(statements[0].value.value) is str):
        return statements[1:]
    return statements


def _examples(text, names):
    """Accept only direct assertions or a flat test wrapper. Ignore no executable setup."""
    statements = _body(_parse(text).body)
    alias = entry = None
    if statements and isinstance(statements[0], ast.FunctionDef):
        wrapper = statements[0]
        args = wrapper.args
        require(not (wrapper.decorator_list or wrapper.type_params or wrapper.returns or args.posonlyargs or
                     args.vararg or args.kwonlyargs or args.kwarg or args.defaults))
        if len(statements) == 1:
            require(not args.args and wrapper.name.startswith('test_'))
        else:
            require(len(statements) == 2 and isinstance(statements[1], ast.Expr))
            call = statements[1].value
            require(isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and
                    call.func.id == wrapper.name and not call.keywords and len(call.args) == len(args.args) == 1)
            require(isinstance(call.args[0], ast.Name) and call.args[0].id in names and not args.args[0].annotation)
            alias, entry = args.args[0].arg, call.args[0].id
        statements = _body(wrapper.body)
    tests = []
    for stmt in statements:
        require(isinstance(stmt, ast.Assert))
        if isinstance(stmt.test, ast.Constant) and stmt.test.value is True:
            continue
        calls = set()
        for node in ast.walk(stmt.test):
            require(not isinstance(node, (ast.NamedExpr, ast.Lambda, ast.Await, ast.Yield, ast.YieldFrom)))
            if isinstance(node, ast.Attribute):
                require(not node.attr.startswith('_'))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in ({alias} if alias else names):
                    calls.add(node.func.id)
                else:
                    require(node.func.id in BUILTINS)
        require(len(calls) == 1 and len(tests) < MAX_CHECKS)
        name, = calls
        tests.append(_Example(stmt.lineno, stmt.test, name, entry or name))
    return tests


def _validate(tree):
    body = _body(tree.body)
    defs = []
    for node in body:
        # A plain module constant is inert. Calls, assignments to attributes and all
        # other top-level statements must go through the regular validation path.
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.Constant)):
            continue
        defs.append(node)
    names = {d.name for d in defs if isinstance(d, ast.FunctionDef)}
    require(names and len(body) <= 32)
    tail = ast.Expr(ast.Call(ast.Name(min(names), ast.Load()), [], []))
    _checked_program(ast.Module(body=[*defs, tail], type_ignores=[]), data_catch=True)
    return body, names


class _Probe(Trace):
    """Collect expression coverage only on the original, never on a candidate."""
    data_catch = True

    def __init__(self, track):
        super().__init__()
        self.track = track
        self.lines = set()
        self.seen = False
        self.target = None

    def tick(self):
        self.steps += 1
        if self.steps & 63 == 1:
            calculation.checkpoint()
        require(self.steps <= 320_000)

    def for_items(self, node, env):
        # A direct range in a for-loop needs no materialised collection. Keep
        # the ordinary size limit everywhere else, including list(range(...)).
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'range'
                and env['range'] is BUILTINS['range'] and not node.keywords and 1 <= len(node.args) <= 3
                and not any(isinstance(arg, ast.Starred) for arg in node.args)):
            args = self.arguments(node.args, env)
            require(all(type(v) in (int, bool) for v in args))
            seq = range(*args)
            require(len(seq) <= 32_768)
            return iter(seq)
        return super().for_items(node, env)

    def expr(self, node, env):
        if self.track and self.depth:
            self.lines.add(node.lineno)
        return super().expr(node, env)

    def apply(self, fn, args, kw):
        if fn is self.target:
            self.seen = True
        return super().apply(fn, args, kw)

    def check(self, body, example):
        namespace = Scope({}, BUILTINS)
        self.block(body, namespace)
        self.target = namespace[example.entry]
        require(type(self.target) is Symbol and self.target.group in ('user', 'memo'))
        # Expectations have a separate scope. Rebinding a name in the source cannot
        # change the meaning of abs(), sorted() or another builtin in an assertion.
        scope = Scope({example.name: self.target}, BUILTINS)
        try:
            result = self.expr(example.expression, scope)
        except Unsupported:
            raise
        except OverflowError as exc:
            # Host size overflow (notably len(range(...))) is a resource
            # refusal, not evidence against this function on this input.
            raise Unsupported from exc
        except (ArithmeticError, DataKeyError, IndexError, ValueError, TypeError, StopIteration):
            result = False
        require(self.seen and type(result) is bool)
        return result


def _contracts(tree):
    """Exclude edits that incidentally delete or change a protected child node."""
    def dump(node):
        return ast.dump(node) if node is not None else None

    def visit(node):
        if isinstance(node, ast.FunctionDef):
            yield ('function', node.name, dump(node.args), dump(node.returns),
                   tuple(map(dump, node.decorator_list)), ast.get_docstring(node, clean=False))
        elif isinstance(node, ast.Lambda):
            yield ('lambda', dump(node.args))
        elif isinstance(node, ast.AnnAssign):
            yield ('annotation', dump(node.target), dump(node.annotation))
        elif isinstance(node, (ast.Assert, ast.Import, ast.ImportFrom)):
            yield ('fixed', dump(node))
        for child in ast.iter_child_nodes(node):
            yield from visit(child)

    return tuple(visit(tree))


def _passes(source, checks, contracts):
    try:
        tree = _parse(source)
        body, _ = _validate(tree)
        return (all(_Probe(False).check(body, check) for check in checks)
                and _contracts(tree) == contracts)
    except _INVALID:
        return False


def suggest(source, examples, *, method='guided', seconds=MAX_SECONDS, cancel=None):
    """Return a preview or an explicit reason for abstaining. Never use partial examples."""
    if method not in ('guided', 'simple'):
        raise ValueError('Unknown search method')
    if type(seconds) not in (int, float) or (type(seconds) is float and not math.isfinite(seconds)):
        raise ValueError('Expected a finite search budget')
    end = monotonic() + min(MAX_SECONDS, seconds)
    outer = calculation._limit.get()
    if outer is not None:
        end = min(outer[0], end)
        if cancel is None:
            cancel = outer[1]
    token = calculation._limit.set((end, cancel))
    checked = tried = 0
    failed = []
    try:
        calculation.checkpoint()
        tree = _parse(source)
        body, names = _validate(tree)
        checks = _examples(examples, names)
        if not checks:
            return Suggestion('no_examples')
        failures, passing = [], []
        for check in checks:
            probe = _Probe(True)
            if probe.check(body, check):
                passing.append(probe.lines)
            else:
                failures.append(probe.lines)
                failed.append(check.line)
            checked += 1
        calculation.checkpoint()
        if not failed:
            return Suggestion('passing', checked)
        contracts = _contracts(tree)
        # Fail fast, then rerun *all* preserved examples in fresh scopes.
        order = sorted(checks, key=lambda c: c.line not in failed)
        for edit in edits(source, body, failures, passing, guided=method == 'guided'):
            calculation.checkpoint()
            if tried == MAX_CANDIDATES:
                break
            candidate = edit.apply(source)
            tried += 1
            if _passes(candidate, order, contracts):
                calculation.checkpoint()
                return Suggestion('suggested', checked, tuple(failed), tried, candidate, edit.line, edit.kind)
        calculation.checkpoint()
        return Suggestion('no_match', checked, tuple(failed), tried)
    except TimeoutError:
        return Suggestion('timeout', checked, tuple(failed), tried)
    except _INVALID:
        return Suggestion('unsupported', checked, tuple(failed), tried)
    finally:
        calculation._limit.reset(token)
