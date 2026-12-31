"""Evaluate a narrow Python return-value question by walking its syntax tree.

There is no host namespace. The walker can only see the question's data,
its own lexical scopes and the operations declared in trace_calls.
"""

from __future__ import annotations

import ast
from collections import ChainMap, deque
from hashlib import sha256
from itertools import islice
import math
import re
from time import monotonic
import warnings

from . import calculation, trace_match
from .trace_calls import BUILTINS, Calls, Symbol, attribute, module
from .trace_values import (COMPARE, MAPPINGS, MAX_ITEMS, MAX_TEXT, UNARY, DataKeyError, Stream, Unsupported, binary, display,
                           field, method, printable, require)

_HEADER = re.compile(r'(?:What (?:value )?(?:does|will) (?:this|the following|the last) (?:Python )?'
                     r'(?:function(?: call)?|call|code) return|'
                     r'What is the (?:return value|result) of (?:this|the following|the last) (?:Python )?(?:function )?call|'
                     r'(?:Что|Какое значение) верн[её]т (?:этот код|эта функция|(?:этот |последний )?вызов(?: функции)?)'
                     r'(?: (?:на )?Python)?)\?', re.I)
_INLINE = re.compile(r'(?:What (?:value )?(?:does|will) \x60([^\x60#]{1,1024})\x60 return|'
                     r'(?:Что|Какое значение) верн[её]т \x60([^\x60#]{1,1024})\x60)\?', re.I)
_END = re.compile(r'(?:(?:Return|Give|Write) only (?:the )?(?:answer|result|return value) as a Python literal|'
                  r'Answer with (?:just|only) (?:a|the) Python literal|Only (?:a|the) Python literal(?:, please)?|'
                  r'(?:Верни|Дай|Напиши) только (?:ответ|результат) в виде литерала Python|'
                  r'Ответь только литералом Python|Только литерал Python)[.!]?', re.I)


def _inline_call(header):
    """The caller may supply the final expression in backticks, never a second statement."""
    match = _INLINE.fullmatch(header)
    if not match:
        return None
    call = (match[1] or match[2]).strip()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', SyntaxWarning)
            expr = ast.parse(call, mode='eval').body
    except (SyntaxError, ValueError, RecursionError, MemoryError, OverflowError):
        return None
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name):
        return call
    return None


def source(task):
    if not isinstance(task, str) or not 50 <= len(task) <= 16384 or '\x00' in task:
        return None
    lines = task.strip().replace('\r\n', '\n').split('\n')
    markers = [i for i, line in enumerate(lines) if line.lstrip().startswith(('~~~', '\x60' * 3))]
    if len(markers) != 2:
        return None
    start, stop = markers
    fence = lines[stop].strip()
    if (stop <= start + 1 or fence not in ('~~~', '\x60' * 3) or
            lines[start].strip().lower() not in (fence + 'python', fence + 'py')):
        return None
    outside = [line.strip() for line in lines[:start] + lines[stop + 1:] if line.strip()]
    if len(outside) == 1:
        head, mark, tail = outside[0].rpartition('? ')
        if not mark:
            return None
        outside = [head + '?', tail.strip()]
    if len(outside) != 2 or not _END.fullmatch(outside[1]):
        return None
    body = '\n'.join(lines[start + 1:stop])
    if _HEADER.fullmatch(outside[0]):
        return body
    if call := _inline_call(outside[0]):
        return body + '\n' + call
    return None


def digest(task):
    return sha256(task.encode('utf-8', 'surrogatepass')).hexdigest()


def _typed(value):
    """Ignore presentation order while keeping types even inside a record."""
    kind = type(value)
    if kind in (list, tuple):
        value = tuple(map(_typed, value))
    elif kind is dict:
        value = frozenset((_typed(k), _typed(v)) for k, v in value.items())
    elif kind is set:
        value = frozenset(map(_typed, value))
    else:
        require(value is None or kind in (str, bytes, int, bool) or kind is float and math.isfinite(value))
    return kind, value


def _literal(text):
    require(0 < len(text) <= 16384)
    if '#' in text:
        from io import StringIO
        import tokenize
        try:
            require(all(t.type != tokenize.COMMENT for t in tokenize.generate_tokens(StringIO(text).readline)))
        except tokenize.TokenError as exc:
            raise Unsupported from exc
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', SyntaxWarning)
        tree = ast.parse(text, mode='eval')
    require(sum(1 for _ in ast.walk(tree)) <= 4096)
    return _typed(ast.literal_eval(tree))


def review_reply(text, local):
    """Keep a single literal as written. Do not choose a value from prose or run a reply."""
    # CPython can report parser stack exhaustion as MemoryError on Windows.
    errors = (ValueError, TypeError, SyntaxError, RecursionError, OverflowError, MemoryError)
    candidate = text.strip()
    if len(candidate) <= 16412:
        fence = re.fullmatch(r'(~~~|\x60{3})(?:python|py)?[ \t]*\r?\n(.*)\r?\n\1', candidate, re.S | re.I)
        if fence:
            candidate = fence[2].strip()
    try:
        typed = _literal(candidate)
    except errors:
        return text, ['expected one finite Python literal with no explanation or Markdown']
    if local and local.method == 'bounded Python trace' and local.value:
        try:
            expected = _literal(local.value)
        except errors:
            return candidate, []
        if typed != expected:
            return candidate, ['the value or its Python type differs from the local trace. Check the return expression']
    return candidate, []


class Returned(Exception):
    pass


class Break(Exception):
    pass


class Continue(Exception):
    pass


class Exhausted(Exception):
    """Carry a traced next() failure through internal, resumable statement blocks."""


_UNBOUND = object()


class Scope(ChainMap):
    """Only names declared nonlocal can write through to a captured function scope."""
    def __init__(self, *maps, cells=None):
        super().__init__(*maps)
        self.cells = cells or {}
        self.expression_scope = None

    def comprehension(self, values):
        child = self.new_child(values)
        child.expression_scope = self if self.expression_scope is None else self.expression_scope
        return child

    def storage(self, name):
        return self.cells.get(name, self.maps[0])

    def __setitem__(self, name, value):
        self.storage(name)[name] = value


# A missing local, operator or optional implementation must never select an
# exception handler in a program. Deliberately exclude unrestricted catches,
# resource errors, exception objects and finally blocks.
_HANDLERS = {'KeyError': (DataKeyError,), 'IndexError': (IndexError,),
             'LookupError': (IndexError, DataKeyError), 'ValueError': (ValueError,),
             'StopIteration': (Exhausted,), 'ZeroDivisionError': (ZeroDivisionError,),
             'ArithmeticError': (ZeroDivisionError,)}


def _handler_names(handler, *, data_catch=False):
    spec = handler.type
    if data_catch and spec is None and not handler.name:
        # A bare catch may only observe the same whitelisted *data* failures.
        # Unsupported syntax, cancellation and interpreter limits stay fatal.
        return ()
    parts = spec.elts if isinstance(spec, ast.Tuple) else (spec,)
    require(not handler.name and 0 < len(parts) <= 8 and
            all(isinstance(x, ast.Name) and x.id in _HANDLERS for x in parts))
    return tuple(x.id for x in parts)


class Bindings(ast.NodeVisitor):
    """Identify local variables before the first statement. Do not descend into other scopes."""
    def __init__(self):
        self.names = {}
        self.suspends = False
        self.nonlocals = set()
        self.annotated = set()
        self.cells = {}
        self.iteration = set()

    def visit_Nonlocal(self, node):
        self.nonlocals.update(node.names)

    def visit_Match(self, node):
        self.names.update(dict.fromkeys(trace_match.captures(node), _UNBOUND))
        self.generic_visit(node)

    def visit_AnnAssign(self, node):
        if isinstance(node.target, ast.Name):
            self.annotated.add(node.target.id)
        self.generic_visit(node)

    def capture(self, spec, outer):
        if not self.nonlocals:
            return
        params = [*spec.posonlyargs, *spec.args, *spec.kwonlyargs, spec.vararg, spec.kwarg]
        require(not self.nonlocals.intersection(a.arg for a in params if a))
        require(not self.nonlocals.intersection(self.annotated))
        # The final two maps hold module definitions and builtins. Neither
        # may be rebound. Keep the actual cell even if its value is deleted.
        for name in self.nonlocals:
            self.names.pop(name, None)
            cell = next((m for m in outer.maps[:-2] if name in m), None)
            require(cell is not None)
            self.cells[name] = cell

    def visit_Yield(self, node):
        self.suspends = True

    visit_YieldFrom = visit_Yield

    def visit_Name(self, node):
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.names[node.id] = _UNBOUND

    def visit_FunctionDef(self, node):
        self.names[node.name] = _UNBOUND

    def visit_alias(self, node):
        self.names[node.asname or node.name] = _UNBOUND

    def visit_Lambda(self, node):
        pass

    def visit_NamedExpr(self, node):
        require(isinstance(node.target, ast.Name) and node.target.id not in self.iteration)
        self.generic_visit(node)

    def visit_ListComp(self, node):
        # Only the loop targets are local to the comprehension. Assignment
        # expressions in conditions and results bind in the containing function.
        previous = self.iteration
        self.iteration = previous | {x.id for g in node.generators for x in ast.walk(g.target)
                                     if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store)}
        for clause in node.generators:
            require(not any(isinstance(x, ast.NamedExpr) for x in ast.walk(clause.iter)))
            for test in clause.ifs:
                self.visit(test)
        if isinstance(node, ast.DictComp):
            self.visit(node.key)
            self.visit(node.value)
        else:
            self.visit(node.elt)
        self.iteration = previous

    visit_SetComp = visit_DictComp = visit_GeneratorExp = visit_ListComp


def _signature(node):
    args = node.args
    params = [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]
    names = [a.arg for a in params if a]
    require(len(names) == len(set(names)) <= 64)
    require(len(getattr(node, 'decorator_list', ())) <= 1 and not getattr(node, 'type_params', ()))
    require(not any(isinstance(x, ast.NamedExpr) for x in ast.walk(args)))
    # Accept ordinary data annotations. Calls in annotations would have side effects.
    for hint in [*(a.annotation for a in params if a), getattr(node, 'returns', None)]:
        if hint:
            for part in ast.walk(hint):
                require(isinstance(part, (ast.Name, ast.Constant, ast.Tuple, ast.Subscript, ast.Load,
                                          ast.BinOp, ast.BitOr, ast.Attribute, ast.List)))


def _program(code):
    return _checked_program(ast.parse(code))


def _checked_program(tree, *, data_catch=False):
    """Validate a parsed module before passing its definitions to the interpreter."""
    require(2 <= len(tree.body) <= 10)
    *definitions, last = tree.body
    require(all(isinstance(node, (ast.ImportFrom, ast.Import, ast.FunctionDef)) for node in definitions))
    names = [node.name for node in definitions if isinstance(node, ast.FunctionDef)]
    require(len(names) == len(set(names)) and isinstance(last, ast.Expr) and isinstance(last.value, ast.Call)
            and isinstance(last.value.func, ast.Name) and last.value.func.id in names)
    require(not any(isinstance(x, ast.NamedExpr) for x in ast.walk(last)))
    standalone, declarations = set(), set()
    for i, node in enumerate(ast.walk(tree)):
        require(i < 2200)
        require(not isinstance(node, (ast.ClassDef, ast.AsyncFunctionDef, ast.Global, ast.With,
                                      ast.AsyncWith, ast.AsyncFor, ast.Await, ast.Raise, ast.TryStar)))
        if isinstance(node, ast.Expr) and isinstance(node.value, (ast.Yield, ast.YieldFrom)):
            standalone.add(node.value)
        elif isinstance(node, (ast.Yield, ast.YieldFrom)):
            # No send(), throw(), or delegation result protocol.
            require(node in standalone)
        if isinstance(node, (ast.FunctionDef, ast.Lambda)):
            _signature(node)
            if isinstance(node, ast.FunctionDef):
                start = 1 if ast.get_docstring(node, clean=False) is not None else 0
                for stmt in node.body[start:]:
                    if not isinstance(stmt, ast.Nonlocal):
                        break
                    declarations.add(stmt)
        elif isinstance(node, ast.Nonlocal):
            require(node in declarations)
        elif isinstance(node, ast.Try):
            require(not node.finalbody and 0 < len(node.handlers) <= 8)
            for handler in node.handlers:
                _handler_names(handler, data_catch=data_catch)
        elif isinstance(node, ast.Attribute):
            require(not node.attr.startswith('_') and isinstance(node.ctx, ast.Load))
        elif isinstance(node, ast.Import):
            for ref in node.names:
                require(ref.name != '__future__')
                module(ref.name)
        elif isinstance(node, ast.ImportFrom):
            require(not node.level)
            if node.module == '__future__':
                require(node is definitions[0] and len(node.names) == 1 and not node.names[0].asname)
            for ref in node.names:
                attribute(module(node.module), ref.name)
        elif isinstance(node, ast.comprehension):
            require(not node.is_async)
    return definitions, last.value


class Trace(Calls):
    data_catch = False

    def run(self, code):
        definitions, call = _program(code)
        env = Scope({}, BUILTINS)
        self.block(definitions, env)
        entry = env[call.func.id]
        require(type(entry) is Symbol and entry.group in ('user', 'memo'))
        result = self.value(self.expr(call, env))
        printable(result, final=True)
        literal = display(result)
        require(len(literal) <= 16384)
        return literal

    def cache_options(self, decorator, env):
        called = isinstance(decorator, ast.Call)
        target = decorator.func if called else decorator
        require(isinstance(target, ast.Name) or isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name))
        symbol = self.expr(target, env)
        require(type(symbol) is Symbol and symbol.group == 'functools' and symbol.name in ('cache', 'lru_cache'))
        if symbol.name == 'cache':
            require(not called)
            return None, False
        if not called:
            return 128, False
        require(len(decorator.args) <= 1)
        options = dict(zip(['maxsize'], decorator.args))
        for item in decorator.keywords:
            require(item.arg in ('maxsize', 'typed') and item.arg not in options)
            options[item.arg] = item.value
        require(all(isinstance(x, ast.Constant) for x in options.values()))
        size = options['maxsize'].value if 'maxsize' in options else 128
        typed = options['typed'].value if 'typed' in options else False
        require(size is None or type(size) is int and 0 <= size <= MAX_ITEMS)
        require(type(typed) is bool)
        return size, typed

    def function(self, node, env):
        decorators = getattr(node, 'decorator_list', ())
        cache = self.cache_options(decorators[0], env) if decorators else None
        spec = node.args
        defaults = [self.expr(x, env) for x in spec.defaults]
        keywords = {p.arg: self.expr(x, env) for p, x in zip(spec.kwonlyargs, spec.kw_defaults) if x}
        bindings = Bindings()
        if isinstance(node, ast.FunctionDef):
            for stmt in node.body:
                bindings.visit(stmt)
            bindings.capture(spec, env)
        else:
            bindings.visit(node.body)
        result = Symbol('user', getattr(node, 'name', '<lambda>'), (node, env, bindings, defaults, keywords))
        return self.memoize(result, *cache) if cache else result

    def call_user(self, function, args, kw):
        require(self.depth < 48)
        node, outer, bindings, defaults, keywords = function
        spec = node.args
        params = [*spec.posonlyargs, *spec.args]
        values = bindings.names.copy()
        require(len(args) <= len(params) or spec.vararg)
        for i, param in enumerate(params):
            if i < len(args):
                require(i < len(spec.posonlyargs) or param.arg not in kw)
                values[param.arg] = args[i]
            elif i >= len(spec.posonlyargs) and param.arg in kw:
                values[param.arg] = kw.pop(param.arg)
            else:
                require(i >= len(params) - len(defaults))
                values[param.arg] = defaults[i - len(params)]
        if spec.vararg:
            values[spec.vararg.arg] = self.value(tuple(args[len(params):]))
        for p in spec.kwonlyargs:
            values[p.arg] = kw.pop(p.arg) if p.arg in kw else keywords[p.arg]
        require(not kw or spec.kwarg)
        if spec.kwarg:
            values[spec.kwarg.arg] = self.value(kw)
        env = Scope(values, *outer.maps, cells=bindings.cells)
        if bindings.suspends:
            return Stream(self.suspend(node.body, env))
        self.depth += 1
        try:
            if isinstance(node, ast.Lambda):
                return self.expr(node.body, env)
            self.block(node.body, env)
        except Returned as done:
            return done.args[0]
        except (Continue, Break) as exc:
            raise Unsupported from exc
        finally:
            self.depth -= 1
        return None

    def suspend(self, statements, env):
        """Count active frames during next(), never while the caller holds a suspended stream."""
        walker = self.walk(statements, env)
        while True:
            require(self.depth < 48)
            self.depth += 1
            try:
                value = next(walker, _UNBOUND)
                if value is _UNBOUND:
                    return
            except Returned:
                return
            except (Break, Continue, Exhausted) as exc:
                # An uncaught StopIteration inside the user's generator is an error.
                raise Unsupported from exc
            finally:
                self.depth -= 1
            yield value

    def block(self, statements, env):
        try:
            require(next(self.walk(statements, env), _UNBOUND) is _UNBOUND)
        except Exhausted as exc:
            raise StopIteration from exc

    def walk(self, statements, env):
        """Use the same control flow for functions that return and those that yield."""
        for node in statements:
            self.tick()
            try:
                if isinstance(node, ast.Expr) and isinstance(node.value, ast.Yield):
                    step = node.value.value
                    yield self.value(self.expr(step, env)) if step else None
                elif isinstance(node, ast.Expr) and isinstance(node.value, ast.YieldFrom):
                    yield from self.iterate(self.expr(node.value.value, env))
                elif isinstance(node, ast.If):
                    yield from self.walk(node.body if self.expr(node.test, env) else node.orelse, env)
                elif isinstance(node, ast.Match):
                    subject = self.value(self.expr(node.subject, env))
                    for case in node.cases:
                        bindings = trace_match.bind(self, case.pattern, subject, env)
                        if bindings is None:
                            continue
                        # A false guard does not undo captures of a successful pattern.
                        for name, item in bindings.items():
                            env[name] = item
                        if case.guard is None or self.expr(case.guard, env):
                            yield from self.walk(case.body, env)
                            break
                elif isinstance(node, ast.Try):
                    yield from self.attempt(node, env)
                elif isinstance(node, (ast.For, ast.While)):
                    seq = self.for_items(node.iter, env) if isinstance(node, ast.For) else None
                    while self.advance(node, env, seq):
                        try:
                            yield from self.walk(node.body, env)
                        except Continue:
                            continue
                        except Break:
                            break
                    else:
                        yield from self.walk(node.orelse, env)
                else:
                    self.statement(node, env)
            except StopIteration as exc:
                # Do not let Python convert this to a RuntimeError at a walker boundary.
                raise Exhausted from exc

    def statement(self, node, env):
        if isinstance(node, ast.Assign):
            value = self.expr(node.value, env)
            for target in node.targets:
                self.assign(target, value, env)
        elif isinstance(node, ast.AnnAssign):
            if node.value:
                self.assign(node.target, self.expr(node.value, env), env)
        elif isinstance(node, ast.AugAssign):
            target = node.target
            if isinstance(target, ast.Name):
                obj, index = env, target.id
            else:
                require(isinstance(target, ast.Subscript))
                obj, index = self.container(target.value, env), self.index(target.slice, env)
                require(type(obj) in (list, deque, *MAPPINGS))
            try:
                value = obj[index]
            except KeyError as exc:
                if obj is env:
                    raise
                raise DataKeyError from exc
            self.value(value)
            other = self.expr(node.value, env)
            if type(value) in (list, deque) and isinstance(node.op, ast.Add):
                method(self, value, 'extend', [other], {})
                obj[index] = value
            else:
                if type(value) in MAPPINGS and isinstance(node.op, ast.BitOr):
                    require(type(other) in MAPPINGS)
                obj[index] = self.value(binary(type(node.op), self.value(value), other, inplace=True))
            if obj is not env:
                self.inspect(obj)
        elif isinstance(node, ast.Delete):
            for target in node.targets:
                self.delete(target, env)
        elif isinstance(node, ast.Expr):
            self.expr(node.value, env)
        elif isinstance(node, ast.Return):
            raise Returned(self.expr(node.value, env) if node.value else None)
        elif isinstance(node, ast.Break):
            raise Break
        elif isinstance(node, ast.Continue):
            raise Continue
        elif isinstance(node, ast.Assert):
            require(self.expr(node.test, env))
        elif isinstance(node, ast.FunctionDef):
            env[node.name] = self.function(node, env)
        elif isinstance(node, (ast.ImportFrom, ast.Import)):
            for item in node.names:
                env[item.asname or item.name] = (module(item.name) if isinstance(node, ast.Import)
                                                 else attribute(module(node.module), item.name))
        elif not isinstance(node, (ast.Pass, ast.Nonlocal)):
            raise Unsupported

    def attempt(self, node, env):
        try:
            yield from self.walk(node.body, env)
        except Unsupported:
            raise
        except (DataKeyError, IndexError, ValueError, Exhausted, ZeroDivisionError) as exc:
            for handler in node.handlers:
                names = _handler_names(handler, data_catch=self.data_catch)
                require(all(name not in env for name in names))
                if not names or any(isinstance(exc, _HANDLERS[name]) for name in names):
                    yield from self.walk(handler.body, env)
                    return
            raise
        else:
            yield from self.walk(node.orelse, env)

    def for_items(self, node, env):
        return self.iterate(self.expr(node, env))

    def advance(self, node, env, seq):
        self.tick()
        if seq is None:
            return bool(self.expr(node.test, env))
        item = next(seq, _UNBOUND)
        if item is _UNBOUND:
            return False
        self.assign(node.target, item, env)
        return True

    def index(self, node, env):
        if isinstance(node, ast.Slice):
            return slice(*(self.expr(x, env) if x else None for x in (node.lower, node.upper, node.step)))
        return self.expr(node, env)

    def container(self, node, env):
        # Reading a single slot does not copy the base. Validate the result
        # in expr(), and check the whole receiver after a write.
        if isinstance(node, ast.Name):
            obj = env[node.id]
            if type(obj) in (list, tuple, *MAPPINGS, deque, str, bytes, range):
                return obj
        return self.expr(node, env)

    def delete(self, node, env):
        if isinstance(node, ast.Name):
            require(node.id in env.storage(node.id) and env[node.id] is not _UNBOUND)
            env[node.id] = _UNBOUND
        elif isinstance(node, ast.Subscript):
            obj = self.expr(node.value, env)
            require(type(obj) in (*MAPPINGS, deque, list))
            index = self.index(node.slice, env)
            try:
                del obj[index]
            except KeyError as exc:
                raise DataKeyError from exc
        elif isinstance(node, (ast.List, ast.Tuple)):
            for child in node.elts:
                self.delete(child, env)
        else:
            raise Unsupported

    def assign(self, node, value, env):
        self.tick()
        if isinstance(node, ast.Name):
            env[node.id] = value
        elif isinstance(node, ast.Subscript):
            obj = self.container(node.value, env)
            require(type(obj) in (*MAPPINGS, deque, list))
            index = self.index(node.slice, env)
            if type(index) is slice:
                value = self.collect(value)
            obj[index] = value
            self.inspect(obj)
        elif isinstance(node, (ast.List, ast.Tuple)):
            parts = node.elts
            stars = [i for i, child in enumerate(parts) if isinstance(child, ast.Starred)]
            if type(value) is tuple and value and all(type(x) is Symbol and x.group in ('user', 'memo') for x in value):
                # A factory may return several callbacks. Bind them directly,
                # without ever putting a callable in a traced data container.
                require(not stars and len(value) == len(parts) and all(isinstance(t, ast.Name) for t in parts))
                values = value
            elif stars:
                require(len(stars) == 1)
                values = self.collect(value)
                if len(values) + 1 < len(parts):
                    raise ValueError('Not enough values to unpack')
                i = stars[0]
                stop = i + 1 + len(values) - len(parts)
                values[i:stop] = [values[i:stop]]
            else:
                # Fixed arity consumes exactly one surplus item on failure.
                # A handler can continue reading from the same iterator.
                values = self.value(list(islice(self.iterate(value), len(parts) + 1)))
                if len(values) != len(parts):
                    raise ValueError('Wrong number of values to unpack')
            for child, v in zip(parts, values):
                self.assign(child.value if isinstance(child, ast.Starred) else child, v, env)
        else:
            raise Unsupported

    def arguments(self, parts, env):
        values = []
        for part in parts:
            if isinstance(part, ast.Starred):
                values.extend(self.collect(self.expr(part.value, env)))
            else:
                values.append(self.expr(part, env))
            require(len(values) <= MAX_ITEMS)
        return values

    def call(self, node, env):
        fn = self.expr(node.func, env)
        args = self.arguments(node.args, env)
        kw = {}
        for pair in node.keywords:
            val = self.expr(pair.value, env)
            if pair.arg is None:
                require(type(val) is dict and all(type(k) is str for k in val) and not kw.keys() & val.keys())
                kw.update(val)
            else:
                require(pair.arg not in kw)
                kw[pair.arg] = val
        return self.apply(fn, args, kw)

    def expr(self, node, env):
        self.tick()
        obj = self._expr(node, env)
        if type(obj) is Symbol:
            require(obj.group not in ('__future__', 'typing') and
                    not (obj.group == 'module' and obj.name == 'typing'))
        if type(obj) is Symbol or (type(obj) is tuple and all(type(x) is Symbol for x in obj)):
            return obj
        return self.inspect(obj) if isinstance(node, ast.Name) else self.value(obj)

    def _expr(self, node, env):
        if isinstance(node, ast.Name):
            return env[node.id]
        if isinstance(node, ast.NamedExpr):
            value = self.expr(node.value, env)
            self.assign(node.target, value, env if env.expression_scope is None else env.expression_scope)
            return value
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Attribute):
            return attribute(self.expr(node.value, env), node.attr)
        if isinstance(node, ast.Subscript):
            obj, index = self.container(node.value, env), self.index(node.slice, env)
            if type(obj) is Symbol and obj.group == 'match':
                from .trace_patterns import capture
                return capture('group', obj.target, [index], {})
            try:
                result = obj[index]
                if type(obj) in MAPPINGS and type(obj) is not dict:
                    self.value(obj)
                return result
            except KeyError as exc:
                raise DataKeyError from exc
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            return {ast.List: list, ast.Tuple: tuple, ast.Set: set}[type(node)](self.arguments(node.elts, env))
        if isinstance(node, ast.Dict):
            result = {}
            for key, item in zip(node.keys, node.values):
                if key is None:
                    mapping = self.expr(item, env)
                    require(type(mapping) in MAPPINGS)
                    result.update(mapping)
                else:
                    pos = self.expr(key, env)
                    result[pos] = self.expr(item, env)
                require(len(result) <= MAX_ITEMS)
            return result
        if isinstance(node, ast.IfExp):
            return self.expr(node.body if self.expr(node.test, env) else node.orelse, env)
        if isinstance(node, ast.UnaryOp):
            return UNARY[type(node.op)](self.expr(node.operand, env))
        if isinstance(node, ast.BinOp):
            left = self.expr(node.left, env)
            right = self.expr(node.right, env)
            return binary(type(node.op), self.value(left), self.value(right))
        if isinstance(node, ast.BoolOp):
            for part in node.values:
                value = self.expr(part, env)
                if bool(value) == isinstance(node.op, ast.Or):
                    break
            return value
        if isinstance(node, ast.Compare):
            left = self.expr(node.left, env)
            for op, part in zip(node.ops, node.comparators):
                right = self.expr(part, env)
                if not self.compare(type(op), left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.JoinedStr):
            value = ''
            for part in node.values:
                value += self.expr(part, env)
                require(len(value) <= MAX_TEXT)
            return value
        if isinstance(node, ast.FormattedValue):
            item = self.expr(node.value, env)
            spec = self.expr(node.format_spec, env) if node.format_spec is not None else ''
            return field(self.value(item), spec, chr(node.conversion) if node.conversion >= 0 else None)
        if isinstance(node, ast.Call):
            return self.call(node, env)
        if isinstance(node, ast.Lambda):
            return self.function(node, env)
        if isinstance(node, (ast.ListComp, ast.GeneratorExp, ast.DictComp, ast.SetComp)):
            generators = node.generators
            first = self.iterate(self.expr(generators[0].iter, env))
            bindings = Bindings()
            for gen in generators:
                bindings.visit(gen.target)
            stream = Stream(self.generate(node, env.comprehension(bindings.names), first, 0))
            if isinstance(node, ast.GeneratorExp):
                return stream
            try:
                return {ast.DictComp: dict, ast.SetComp: set, ast.ListComp: list}[type(node)](self.collect(stream))
            except Exhausted as exc:
                raise StopIteration from exc
        raise Unsupported

    def compare(self, op, left, right):
        if op in (ast.Is, ast.IsNot):
            identities = (bool, list, set, *MAPPINGS, deque, Stream, Symbol)
            require(left is None or right is None or type(left) in identities or type(right) in identities)
            return (left is right) == (op is ast.Is)
        if op in (ast.In, ast.NotIn) and type(right) is Stream:
            right = self.iterate(right)
        return COMPARE[op](left, right)

    def generate(self, node, env, sequence, depth):
        clause = node.generators[depth]
        for item in sequence:
            try:
                self.assign(clause.target, item, env)
                for test in clause.ifs:
                    if not self.expr(test, env):
                        break
                else:
                    if depth + 1 < len(node.generators):
                        source = self.expr(node.generators[depth + 1].iter, env)
                        yield from self.generate(node, env, self.iterate(source), depth + 1)
                    elif isinstance(node, ast.DictComp):
                        yield self.expr(node.key, env), self.expr(node.value, env)
                    else:
                        yield self.expr(node.elt, env)
            except StopIteration as exc:
                # Only a real generator expression converts exhaustion in
                # its body to RuntimeError. Eager comprehensions propagate it.
                if isinstance(node, ast.GeneratorExp):
                    raise Unsupported from exc
                raise Exhausted from exc


def check(task, *, seconds=1.25, cancel=None):
    """Abstain on additional instructions, ambiguous semantics, unsupported calls or exhausted limits."""
    if not seconds > 0 or not (code := source(task)):
        return None
    token = calculation._limit.set((monotonic() + min(seconds, 1.25), cancel))
    try:
        calculation.checkpoint()
        engine = Trace()
        value = engine.run(code)
        calculation.checkpoint()
        return calculation.Calculation('bounded Python trace', {'steps': engine.steps, 'input_sha256': digest(task)}, value)
    except (ArithmeticError, LookupError, TypeError, SyntaxError, ValueError, RuntimeError, MemoryError, TimeoutError,
            StopIteration, AttributeError):
        return None
    finally:
        calculation._limit.reset(token)
