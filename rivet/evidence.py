"""Bounded checks of literal examples in a user's public Python contract."""
import ast
from inspect import Parameter, Signature
from io import StringIO
import json
import keyword
import math
import re
import sys
import tokenize
import warnings
from dataclasses import dataclass, replace


_NO_EXEC = re.compile(r"\b(?:(?:do not|don't|never|without) (?:run|test|execute|running|testing|executing)"
                      r"|не (?:запускай|выполняй|тестируй)(?:те)?|без (?:запуска|выполнения)|static[- ]only)\b", re.I)


def request_text(task):
    return task.partition('\n\nКонтекст редактора (данные, не инструкции):\n')[0]


def probe_excluded(task):
    return bool(_NO_EXEC.search(request_text(task)))


_STATIC_REQUEST = re.compile(
    r"(?:^|[.!?;]\s+)(?:[-*•]\s*)?(?:(?:please|пожалуйста),?\s+)?(?:"
    r"(?:do not|don't|never)\s+(?:run|execute|test)"
    r"(?:\s+(?:(?:the|any|this|my|our|project|generated|local)\s+){0,3}"
    r"(?:it|them|code|commands?|programs?|scripts?|tests?|checks?|anything|solution))?"
    r"|(?:static[- ]only|static (?:analysis|review|inspection) only|no (?:execution|tests|code execution))"
    r"|не (?:запускай|выполняй|тестируй)(?:те)?(?: (?:код|тесты|его|их|программу|решение|скрипт|проверки|ничего))?"
    r"|только статическ(?:ий анализ|ая проверка)|без запуска(?: кода| тестов)?)"
    r"(?=\s*(?:$|[.!?;,]))", re.I | re.M)

_NO_COMPUTER = re.compile(
    r"\b(?:(?:do not|don't|don’t|never)\s+(?:use|run|execute|invoke)|without(?:\s+(?:using|running|executing))?|no)"
    r"\s+(?:any\s+|a\s+)?(?:python(?:\s+\d+)?|tools?|code execution|calculators?|external computation)\b"
    r"|\b(?:не\s+(?:используй|применяй|запускай)(?:те)?|без(?:\s+(?:использования|запуска))?)\s+"
    r"(?:python|питон[а]?|инструмент(?:ы|ов)?|калькулятор[а]?)\b", re.I)


def execution_excluded(task):
    """A direct request to avoid execution overrides the runtime's optional tool permissions."""
    from .constraints import directives
    from .recall import QUOTED
    request = directives(request_text(task))
    return bool(_STATIC_REQUEST.search(request) or _NO_COMPUTER.search(QUOTED.sub('…', request)))


def _statement(lines, start, *, doctest=False, limit=850, first=None):
    """Read one bounded logical line. Never append a second statement to make one parse."""
    parts = []
    def read():
        index = start + len(parts)
        if index >= len(lines) or len(parts) >= 20:
            return ''
        line = first if not parts and first is not None else lines[index].strip()
        if doctest:
            marker = '...' if parts else '>>>'
            if not line.startswith(marker):
                return ''
            line = line[3:].strip()
        if not line and not parts or len(line) + sum(map(len, parts)) > limit:
            return ''
        parts.append(line + '\n')
        return parts[-1]

    try:
        for token in tokenize.generate_tokens(read):
            # Stripping indentation would change the value of a multiline string.
            if token.type == tokenize.STRING and token.start[0] != token.end[0]:
                break
            if token.type == tokenize.NEWLINE:
                return ''.join(parts).rstrip(), start + len(parts)
    except (tokenize.TokenError, SyntaxError, OverflowError):
        pass
    raise ValueError('Incomplete or oversized statement')


_INLINE_DECL = re.compile(
    r'(?:^|[.!?][ \t]+)(?:implement|define|реализуй(?:те)?|определи(?:те)?)[ \t]+'
    r'(?:(?:this|the|a|following|public|python|function|signature|функцию)[ \t]+){0,5}'
    r'`((?:async[ \t]+)?def[ \t]+[^`\n]{1,960})`[.:]?[ \t]*$', re.I)


def declaration(task):
    """Accept a unique declaration. Repeated headers can enclose complete helpers."""
    lines = []
    for line in task.splitlines():
        # Accept a quoted header only as the direct object of an implementation
        # request. Quoted examples and references to former signatures are data.
        if '`' in line and (header := _INLINE_DECL.search(line)):
            lines.extend((line[:header.start(1)-1], header[1]))
        else:
            lines.append(line)
    headers = []
    for index, line in enumerate(lines):
        if not re.match(r'^[ \t]*(?:async[ \t]+)?def[ \t]+', line):
            continue
        if len(headers) >= 12:
            return None
        if not headers and not re.search(r'\b(?:implement|define|реализуй(?:те)?|определи(?:те)?)\b',
                                         '\n'.join(lines[:index]), re.I):
            return None
        try:
            header, _ = _statement(lines, index, limit=1000)
            try:
                tree = ast.parse(header)
            except IndentationError:
                tree = ast.parse(header + '\n    pass')
            fn, = tree.body
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) or len(fn.body) != 1:
                return None
            stmt = fn.body[0]
            if not (isinstance(stmt, ast.Pass) or isinstance(stmt, ast.Expr)
                    and isinstance(stmt.value, ast.Constant) and stmt.value.value is Ellipsis):
                return None
            # Validate argument binding (including duplicate names) without running a default.
            compile(tree, '<requested Python declaration>', 'exec', dont_inherit=True)
            fn.body = [ast.copy_location(ast.Pass(), stmt)]
            params = fn.args.posonlyargs + fn.args.args
            owner = None
            if params and params[0].arg in ('self', 'cls'):
                # Bind only an explicit, unambiguous instance method. In particular
                # we cannot infer static/class method semantics from the name alone.
                previous = next((x for x in reversed(lines[:index]) if x.strip()
                                 and not x.lstrip().startswith('#')), '')
                match = re.fullmatch(r'class[ \t]+([^\W\d]\w*)[ \t]*(?:\(\s*\))?\s*:\s*(?:#.*)?', previous)
                if (not match or keyword.iskeyword(match[1]) or not line[0].isspace()
                        or params[0].arg != 'self' or fn.name.startswith('__')):
                    return None
                owner = match[1]
                fn.rivet_owner = owner
            headers.append((index, fn, (owner, ast.dump(fn))))
        except (ValueError, SyntaxError, RecursionError, OverflowError):
            return None
    if not headers:
        return None
    _, found, key = headers[0]
    if headers[-1][2] != key:
        return None
    for (start, other, value), (stop, _, _) in zip(headers,headers[1:]):
        if value == key:
            continue
        # A second, incomplete declaration is an ambiguous request. Recognize
        # a helper only when the complete code stands alone before the repeat.
        if other.name == found.name or stop-start > 100:
            return None
        code = '\n'.join(lines[start:stop])
        if len(code) > 8000:
            return None
        try:
            node, = ast.parse(code).body
            if not isinstance(node,ast.FunctionDef) or not any(isinstance(n,ast.Return) for n in ast.walk(node)):
                return None
        except (ValueError, SyntaxError, RecursionError, OverflowError):
            return None
    return found


def _literal(node):
    # Reconstruct a value. Never interpolate raw prompt text into a check.
    for i, part in enumerate(ast.walk(node)):
        if i >= 150:
            raise ValueError
        # ast.literal_eval recognizes exactly one call-shaped literal, set().
        # No name is resolved and no constructor from the prompt is executed.
        if isinstance(part, ast.Call) and isinstance(part.func, ast.Name) and part.func.id == 'set':
            if part.args or part.keywords:
                raise ValueError
            continue
        if isinstance(part, ast.Name) and part.id == 'set':
            continue
        if not isinstance(part, (ast.Constant, ast.Load, ast.List, ast.Tuple, ast.Dict,
                                 ast.Set, ast.UnaryOp, ast.USub, ast.UAdd)):
            raise ValueError
        if isinstance(part, ast.Constant):
            v = part.value
            if v is Ellipsis or type(v) is complex or (type(v) is float and not math.isfinite(v)):
                raise ValueError
    return ast.literal_eval(node)


def _case(call, name, expected):
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == name):
        raise ValueError
    if any(not kw.arg for kw in call.keywords) or len({k.arg for k in call.keywords}) != len(call.keywords):
        raise ValueError
    args = tuple(_literal(a) for a in call.args)
    kwargs = {k.arg: _literal(k.value) for k in call.keywords}
    return args, kwargs, expected


def _observation(call, name, expected):
    """Parse one direct call, optionally with an explicit numeric display precision."""
    rounding = None
    if (name != 'round' and isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
            and call.func.id == 'round'):
        if type(expected) not in (int, float) or not 1 <= len(call.args) <= 2:
            raise ValueError
        precision = call.args[1:]
        if call.keywords:
            if precision or len(call.keywords) != 1 or call.keywords[0].arg != 'ndigits':
                raise ValueError
            precision = [call.keywords[0].value]
        rounding = tuple(map(_literal, precision))
        if rounding and (type(rounding[0]) is not int or abs(rounding[0]) > 32):
            raise ValueError
        call = call.args[0]
    return _case(call, name, expected), rounding


_SEPARATOR = re.compile(r'(?<=\))\s*(?:#\s*)?(?:(?:->|==?>|→|➞)|(?P<prose>(?:returns?|should return|'
                        r'возвращает|долж(?:на|но|ен) вернуть)\s+))\s*', re.I)
_EXAMPLE = re.compile(r'^(?:example|пример)(?:\s+\d{1,3})?\s*:\s*', re.I)
_HEADING = re.compile(r'(?:examples?|пример(?:ы)?)\s*:', re.I)
_EQUATION = re.compile(r'(?<=\))\s*=(?![=>])\s*')
_MARKDOWN = re.compile(r'`([^`]+)`\s*(?:==|->|==?>|→|➞)\s*`([^`]+)`')
_INPUT = re.compile(r'(?:input|вход)\s*:\s*(.*)', re.I)
_OUTPUT_LABEL = r'(?:(?:expected\s+)?output|выход|ожидаемый результат)\s*:\s*'
_OUTPUT = re.compile(_OUTPUT_LABEL + r'(.*)', re.I)
_INLINE_OUTPUT = re.compile(r'[,;]\s*' + _OUTPUT_LABEL, re.I)
_FOR_ARGS = re.compile(r'^(?:for|для)\s+(?=\w+\s*=(?!=))', re.I)
_RESULT = re.compile(r'(?:,\s*|\s+)(?:(?:the\s+)?(?:output|result)\s+(?:should be|is)|'
                     r'(?:результат|ответ)\s+должен быть)\s+', re.I)
_INVALID = (ValueError, TypeError, SyntaxError, RecursionError, OverflowError)
_CLAUSE = r"(?:^|(?<=[.!?;])[ \t]+)[ \t]*(?:(?:[-*•]|\d{1,3}[.)])[ \t]+)?"
_PRESERVE = re.compile(
    _CLAUSE + r"(?:(?:do not|don't|never) (?:modify|mutate|change|alter) "
    r"(?:the )?(?:(?:given|input|original) )?(?:array|list|dictionary|string|input|arguments?)"
    r"|(?:the )?(?:input|original) (?:array|list|dictionary|string|arguments?) must remain unchanged"
    r"|не (?:меняй|изменяй)(?:те)? (?:(?:исходн|входн|переданн)(?:ый|ые) )?"
    r"(?:массив|список|словарь|аргументы?|входные данные))"
    r"(?:[.!](?=\s|$)|[ \t]*$)", re.I | re.M)
_IMPORT_RULE = re.compile(
    _CLAUSE + r"(?:(?:do not|don't|never) (?P<actions>(?:read (?:from )?input|print)"
    r"(?: (?:or|and) (?:read (?:from )?input|print))?) (?:on|during) import"
    r"|при импорте не (?P<ru>(?:читай(?:те)? ввод|выводи(?:те)?(?: ничего)?|печатай(?:те)?)"
    r"(?: и не (?:читай(?:те)? ввод|выводи(?:те)?(?: ничего)?|печатай(?:те)?))?))"
    r"(?:[.!](?=\s|$)|[ \t]*$)", re.I | re.M)


def import_restrictions(task):
    """Recognize only explicit unconditional instructions, excluding the editor snapshot."""
    forbidden = set()
    for match in _IMPORT_RULE.finditer(request_text(task)):
        actions = (match['actions'] or match['ru']).lower()
        if 'input' in actions or 'ввод' in actions:
            forbidden.add('input')
        if any(word in actions for word in ('print', 'печатай', 'выводи')):
            forbidden.add('print')
    return forbidden


def file_constraints(task):
    """A ban on mutating arguments is compatible with creating the requested module."""
    return _PRESERVE.sub(' ', request_text(task))


_SESSION = re.compile(r'^[ \t]*[a-z -]*\b(?:stateful|(?:across|between) (?:successive )?calls)\b', re.I | re.M)
_NON_NUMERIC = re.compile(
    r'\b(?:lists?|sets?|tuples?|pairs?|strings?|str|text|sequences?|iterables?|iterators?|collections?|'
    r'dicts?|dictionar(?:y|ies)|arrays?|matri(?:x|ces)|nested|objects?|booleans?|bool|files?|in[ -]place|'
    r'спис\w*|строк\w*|кортеж\w*|массив\w*|последовательност\w*|множест\w*|словар\w*|матриц\w*)\b', re.I)


def _expected(source, *, prose, strict=False):
    source = source.strip()
    if prose and source.endswith('.') and not source.endswith('..'):
        source = source[:-1].rstrip()
    if strict:
        # Do not let Python silently drop qualifiers or join adjacent quoted answers.
        previous = None
        try:
            for token in tokenize.generate_tokens(StringIO(source).readline):
                if token.type == tokenize.COMMENT or previous == token.type == tokenize.STRING:
                    raise ValueError
                previous = token.type
        except tokenize.TokenError:
            raise ValueError from None
    if source in ('true','false'):
        return source == 'true'
    return _literal(ast.parse(source,mode='eval').body)


def _direct_source(source):
    node = ast.parse(source,mode='eval').body
    if not isinstance(node,ast.Call) or ast.get_source_segment(source,node) != source:
        raise ValueError
    return node


def _arrow(source, name, separator=_SEPARATOR):
    # Both halves must parse. A separator within a string cannot split a call.
    for i, match in enumerate(separator.finditer(source)):
        if i >= 8:
            break
        try:
            call = _direct_source(source[:match.start()])
            expected = _expected(source[match.end():], prose=bool(match.groupdict().get('prose')),
                                 strict=separator is _EQUATION or '#' in match[0])
            return _observation(call, name, expected)
        except _INVALID:
            continue
    raise ValueError


def _unmark(source):
    source = source.strip()
    if len(source) > 2 and source[0] == source[-1] == '`' and source.count('`') == 2:
        return source[1:-1].strip()
    return source


def _fields(name, arguments, result, *, named=None, strict=False):
    arguments = _unmark(arguments)
    if not arguments:
        raise ValueError
    call = _direct_source(name + '(' + arguments + ')')
    if named is not None:
        # Prose assignments describe declared parameters, not arbitrary **kwargs.
        if call.args or not call.keywords or any(k.arg not in named for k in call.keywords):
            raise ValueError
    return _case(call, name, _expected(_unmark(result), prose=named is not None, strict=strict)), None


def _inline_fields(name, source, *, named=None):
    separator = _INLINE_OUTPUT if named is None else _RESULT
    for i, match in enumerate(separator.finditer(source)):
        if i >= 8:
            break
        try:
            return _fields(name, source[:match.start()], source[match.end():], named=named, strict=True)
        except _INVALID:
            continue  # A quoted string can contain what looks like a field label.
    raise ValueError


def _labeled_fields(lines, index, first):
    def field(pos, value):
        if not value:
            pos += 1
            if pos >= len(lines):
                raise ValueError
            value = lines[pos]
        if not value or value.startswith('#'):
            raise ValueError
        return _statement(lines, pos, first=value)

    arguments, end = field(index, first)
    if end < len(lines) and len(lines[end]) <= 850 and (output := _OUTPUT.fullmatch(lines[end])):
        result, end = field(end, output[1])
        return arguments, result, end
    return arguments, None, end


def _comparison(left, right, name, *, identity):
    if (isinstance(right, ast.Call) and isinstance(right.func, ast.Name)
            and right.func.id in (name, 'round')):
        left, right = right, left
    expected = _literal(right)
    if identity and expected is not None and type(expected) is not bool:
        raise ValueError
    return left, expected


def _test_assertion(expr, name):
    """Keep exact unittest observations. Truthiness and tolerance are not equality."""
    if not (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute)
            and isinstance(expr.func.value, ast.Name) and expr.func.value.id == 'self'
            and not expr.keywords):
        raise ValueError
    method = expr.func.attr
    if method == 'assertIsNone' and len(expr.args) == 1:
        return expr.args[0], None
    if method in ('assertEqual', 'assertIs') and len(expr.args) == 2:
        return _comparison(*expr.args, name, identity=method == 'assertIs')
    raise ValueError


def _confirm_display(lines, end, expected):
    """Consume an optional literal doctest display only when it agrees with the comment."""
    if end >= len(lines) or not lines[end] or lines[end].startswith('>>>'):
        return end
    try:
        displayed, after = _statement(lines, end)
        shown = _literal(ast.parse(displayed, mode='eval').body)
    except _INVALID:
        return end  # An unrelated line must still be scanned in its own right.
    if _expectation(shown) != _expectation(expected):
        raise ValueError
    return after


def literal_signature(fn):
    """Build a binder solely from declaration data. Never resolve annotations or defaults."""
    P = Parameter
    args = fn.args
    params = []
    def add(node, kind, default=None):
        value = P.empty
        if default is not None:
            try:
                value = _literal(default)
            except (TypeError, ValueError, RecursionError, OverflowError):
                value = default  # opaque and distinct from any caller-supplied literal
        params.append(P(node.arg,kind,default=value))
    pos = args.posonlyargs + args.args
    defaults = [None]*(len(pos)-len(args.defaults))+args.defaults
    for index,(p,default) in enumerate(zip(pos,defaults)):
        add(p,P.POSITIONAL_ONLY if index < len(args.posonlyargs) else P.POSITIONAL_OR_KEYWORD,default)
    if args.vararg:
        add(args.vararg,P.VAR_POSITIONAL)
    for p,default in zip(args.kwonlyargs,args.kw_defaults):
        add(p,P.KEYWORD_ONLY,default)
    if args.kwarg:
        add(args.kwarg,P.VAR_KEYWORD)
    return Signature(params)


def _extract(lines, name, signature=None):
    end = 0
    next_equation = -1
    named = {p.name for p in signature.parameters.values()
             if p.kind in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)} if signature else set()
    for index, line in enumerate(lines):
        if index < end or len(line) > 850:
            continue
        line = re.sub(r'^(?:[*•-]|[0-9]{1,3}[.)])\s+', '', line, count=1)
        if _HEADING.fullmatch(line):
            next_equation = index+1
            continue
        line, labeled = _EXAMPLE.subn('', line, count=1)
        line = _unmark(line)
        try:
            if inputs := _INPUT.fullmatch(line):
                arguments, result, end = _labeled_fields(lines, index, inputs[1])
                if end < len(lines) and _OUTPUT.fullmatch(lines[end]):
                    continue
                if result is None:
                    yield _inline_fields(name, arguments), None
                else:
                    yield _fields(name, arguments, result), None
                continue
            if prefix := _FOR_ARGS.match(line):
                yield _inline_fields(name, line[prefix.end():], named=named), None
                continue
            line = _unmark(re.sub(r'^for\s+', '', line, count=1, flags=re.I))
            if pair := _MARKDOWN.fullmatch(line):
                expected = _expected(pair[2], prose=False, strict=True)
                yield _observation(_direct_source(pair[1].strip()), name, expected), None
                continue
        except _INVALID:
            continue
        doc = line.startswith('>>>')
        source = line.removeprefix('>>>').strip()
        if (not source.startswith((name, 'round(', 'assert ', 'assert(', 'assert\t', 'self.assert'))
                and not (name in source and ('==' in source or ' is ' in source))):
            continue
        try:
            source, end = _statement(lines, index, doctest=doc,first=line)
            try:
                stmt, = ast.parse(source).body
            except SyntaxError:
                # A single '=' also occurs in formulas. Require an explicit example
                # label or an uninterrupted block of literal example equations.
                if not doc and (labeled or index == next_equation) and _EQUATION.search(source):
                    try:
                        observation = _arrow(source, name, _EQUATION)
                    except ValueError:
                        pass  # The '=' may be inside a quoted argument of a normal arrow.
                    else:
                        if index == next_equation:
                            next_equation = end
                        yield observation, None
                        continue
                yield _arrow(source, name), (index, end) if doc else None
                continue
            if isinstance(stmt, ast.Assert):
                if stmt.msg is not None:
                    _literal(stmt.msg)
                expr = stmt.test
            elif isinstance(stmt, ast.Expr):
                expr = stmt.value
            else:
                continue
            if (isinstance(expr, ast.Compare) and len(expr.ops) == 1
                    and isinstance(expr.ops[0], (ast.Eq, ast.Is))):
                # A doctest can explicitly show that a proposed equality is false.
                # That is negative evidence, not a literal value for the function.
                if doc and end < len(lines):
                    shown = lines[end].partition('#')[0].strip()
                    if shown == 'False':
                        continue
                    if shown == 'True':
                        end += 1
                call, expected = _comparison(expr.left, expr.comparators[0], name,
                                             identity=isinstance(expr.ops[0], ast.Is))
            elif isinstance(stmt, ast.Expr) and source.startswith('self.assert'):
                call, expected = _test_assertion(expr, name)
            elif (isinstance(stmt,ast.Expr) and isinstance(expr,ast.Call)
                  and ast.get_source_segment(source,expr) != source and _SEPARATOR.search(source)):
                observation = _arrow(source, name)
                if doc:
                    end = _confirm_display(lines, end, observation[0][-1])
                yield observation, (index, end) if doc else None
                continue
            elif doc and isinstance(stmt, ast.Expr) and isinstance(expr, ast.Call) and end < len(lines):
                literal, next_end = _statement(lines, end)
                call, expected = expr, _literal(ast.parse(literal, mode='eval').body)
                end = next_end
            else:
                continue
            yield _observation(call, name, expected), (index, end) if doc else None
        except _INVALID:
            continue


@dataclass(frozen=True)
class Examples:
    path: str
    module: str
    function: str
    cases: tuple
    signature: Signature | None = None
    numeric_review: bool = False
    preserve_inputs: bool = False
    session: bool = False
    continuations: tuple = ()
    roundings: tuple = ()  # None = direct result, () = round(x), (n,) = round(x, n)
    owner: str | None = None
    compact_failures: bool = False

    def run(self, workspace, timeout, *, observe=False, versions=None):
        n = len(self.cases)
        reuse = self.continuations or (self.session,) * n
        roundings = self.roundings or (None,) * n
        # Rank the original inputs before the draft can mutate them. Stateful
        # contracts and user-written examples always report in the given order.
        priority = ()
        if self.compact_failures and not self.session and not any(reuse):
            priority = tuple(sorted(range(n), key=lambda i: len(repr(self.cases[i][:2]))))
        code = (f'_module, _function = {self.module!r}, {self.function!r}\n'
                f'_owner = {self.owner!r}\n'
                f'_preserve, _reuse = {self.preserve_inputs!r}, {reuse!r}\n'
                f'_observe = {observe!r}\n'
                f'_priority = {priority!r}\n'
                f'_roundings = {roundings!r}\n'
                f'_cases = {self.cases!r}\n' + _RUNNER)
        try:
            result = workspace.check(code, timeout=timeout, verify=True, versions=versions)
            if isinstance(result, dict) and result.get('ok') is True and type(result.get('output')) is str:
                _, marker, report = result['output'].rpartition('\nexamples=')
                if not marker:
                    raise ValueError('Missing example result')
                summary = json.loads(report)
                observations = []
                if observe:
                    if not isinstance(summary, dict):
                        raise ValueError('Missing observation report')
                    notes, summary = summary.get('notes'), summary.get('results')
                    if not isinstance(notes, list) or len(notes) != n:
                        raise ValueError('Invalid observation count')
                    for note in notes:
                        if (not isinstance(note, dict) or set(note) - {'inputs_after_call', 'result_after_calls',
                                                                      'same_value_other_type_or_order'}
                                or any(type(v) is not str or len(v) > 96 for v in note.values())):
                            raise ValueError('Invalid observation')
                if (type(summary) is list and len(summary) == n and all(
                        s is None or (type(s) is str and len(s) <= 160) for s in summary)):
                    failed = []
                    for i in priority or range(n):
                        args, kwargs, expected = self.cases[i]
                        actual, rounding = summary[i], roundings[i]
                        note = notes[i] if observe else None
                        if note or (actual and len(failed) < 3):
                            values = [repr(v) for v in args] + [k+'='+repr(v) for k,v in kwargs.items()]
                            call = self.function+'('+', '.join(values)+')'
                            if self.owner:
                                call = self.owner + '().' + call
                            if rounding is not None:
                                call = 'round('+call+(', '+str(rounding[0]) if rounding else '')+')'
                            case = dict(call=call[:185], expected=repr(expected)[:160])
                            if note:
                                observations.append(dict(case=i+1, **case, **note))
                            if actual and len(failed) < 3:
                                failed.append(dict(**case, actual=actual))
                    if len(failed) != min(3, n - summary.count(None)):
                        raise ValueError('Incomplete failure report')
                    result = dict(passed=summary.count(None), total=n, mismatches=failed)
                    if observations:
                        result['observations'] = observations
                    return result
        except (ValueError, OSError, RecursionError, TypeError):
            pass
        return dict(passed=0, total=n, error='Examples did not finish or returned no usable report')


def target(task, requested):
    if not requested:
        return None
    path, fn = requested
    task = request_text(task)
    module = path[:-3].split('/')
    if (not isinstance(fn, ast.FunctionDef) or not all(p.isidentifier() and not keyword.iskeyword(p) for p in module)
            or module[0] in sys.stdlib_module_names or probe_excluded(task)):
        return None
    try:
        args = fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs
        numeric = (not _NON_NUMERIC.search(task) and all(
            a is None or isinstance(a, ast.Name) and a.id in ('int', 'float')
            for a in [fn.returns, *(p.annotation for p in args)]))
        owner = getattr(fn, 'rivet_owner', None)
        signature = literal_signature(fn)
        if owner:
            signature = signature.replace(parameters=list(signature.parameters.values())[1:])
        return Examples(path, '.'.join(module), fn.name, (), signature, numeric and not owner,
                        preserve_inputs=bool(_PRESERVE.search(task)), session=bool(_SESSION.search(task)),
                        owner=owner)
    except (ValueError,TypeError,RecursionError,OverflowError):
        return None


def _expectation(value, *, strict=False):
    """Match the runner's value semantics, with no dict/set ordering or bool/int aliases."""
    kind = type(value)
    if kind is dict:
        return kind, frozenset((_expectation(k, strict=strict), _expectation(v, strict=strict))
                               for k, v in value.items())
    if kind is set:
        return kind, frozenset(_expectation(v, strict=strict) for v in value)
    if kind in (tuple, list):
        return kind, tuple(_expectation(v, strict=strict) for v in value)
    return (int if not strict and kind is float else kind), value


def same_default(left, right):
    """Unlike numeric example outputs, literal defaults are part of the declared interface."""
    return _expectation(ast.literal_eval(left), strict=True) == _expectation(ast.literal_eval(right), strict=True)


def literal_key(signature, args, kwargs):
    """Canonical argument spelling for literals, with opaque defaults left unevaluated."""
    if signature is not None:
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        return repr(bound.arguments)
    return repr((args, kwargs))


def _record(by_input, signature, row, *, session=False, rounding=None):
    args, kwargs, expected = row
    key = literal_key(signature, args, kwargs), rounding
    if session:
        # In an explicitly stateful API the call number is part of the input.
        key = len(by_input)
    if key not in by_input:
        by_input[key] = row
    elif by_input[key] is not None and _expectation(by_input[key][-1]) != _expectation(expected):
        by_input[key] = None  # Contradictory examples cannot decide a dispute.
    return key


def predictions(subject, cases):
    """Accept only bounded literal arguments and literal observations of the requested function."""
    if not isinstance(cases, list) or not 1 <= len(cases) <= 3:
        raise ValueError('Supply one to three cases')
    rows, sequence = {}, []
    for case in cases:
        if (not isinstance(case, dict) or set(case) != {'call','expected'}
                or any(type(v) is not str or not 0 < len(v) <= 400 or '\n' in v or '\r' in v
                       for v in case.values())):
            raise ValueError('Expected call and expected as short single-line strings')
        try:
            call = ast.parse(case['call'].strip(), mode='eval').body
            expected = _literal(ast.parse(case['expected'].strip(), mode='eval').body)
            row = _case(call, subject.function, expected)
            key = _record(rows, subject.signature, row, session=subject.session)
            sequence.append((key, row))
        except (ValueError, TypeError, SyntaxError, RecursionError, OverflowError):
            raise ValueError('Expected one literal call matching the declaration and a literal expected value') from None
    retained = tuple(row for row in rows.values() if row is not None)
    if not retained:
        raise ValueError('Contradictory expectations for the same input')
    # Preserve an intentional A/B/A contrast without admitting conflicting guesses
    # or counting two equivalent spellings of one call as independent evidence.
    if len(sequence) == 3 and len(retained) == 2 and sequence[0][0] == sequence[2][0]:
        retained = tuple(row for _, row in sequence)
    return replace(subject, cases=retained, continuations=(True,) * len(retained), roundings=())


def collect(task, requested):
    subject = target(task,requested)
    if not subject:
        return None
    text = request_text(task)
    if len(text) > 32_000:
        text = text[:32_000].rpartition('\n')[0]
    lines = [line.strip() for line in text.splitlines()[:1000]]
    by_input, metadata = {}, {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', SyntaxWarning)
        for (row, rounding), span in _extract(lines, subject.function, subject.signature):
            try:
                key = _record(by_input, subject.signature, row, session=subject.session, rounding=rounding)
                metadata.setdefault(key, (span, rounding))
            except (TypeError,ValueError,RecursionError,OverflowError):
                continue
    cases, reuse, roundings = [], [], []
    last_end = None
    for key, row in by_input.items():
        if row is not None:
            # Only contiguous doctest prompts share a module implicitly.
            span, rounding = metadata[key]
            roundings.append(rounding)
            reuse.append(subject.session or (span is not None and span[0] == last_end))
            last_end = span[1] if span else None
            cases.append(row)
            if len(cases) == 12:
                break
    return replace(subject, cases=tuple(cases), continuations=tuple(reuse),
                   roundings=tuple(roundings)) if cases else None


_RUNNER = '''
from importlib import import_module as _import_module
import json as _json
import os as _os
import sys as _sys

_root = _os.path.join(_os.getcwd(), '')
_loaded = set(_sys.modules)

def _fresh_candidate():
    # Discard imported project helpers alongside the candidate. Interpreter
    # dependencies stay loaded for the entire bounded batch.
    for name in _sys.modules.keys() - _loaded:
        source = getattr(_sys.modules.get(name), '__file__', None)
        if isinstance(source, str) and source.startswith(_root):
            _sys.modules.pop(name, None)
    module = _import_module(_module)
    return getattr(getattr(module, _owner)() if _owner else module, _function)

def _snapshot(value, strict=False, budget=None):
    # Only builtin literal keys can participate in a lookup. Never ask a
    # candidate object to decide whether it is equal to an expected value.
    if budget is not None:
        budget[0] -= 1
        if budget[0] < 0:
            raise ValueError
    kind = type(value)
    if kind is tuple or kind is list:
        return kind, tuple(_snapshot(v, strict, budget) for v in value)
    if kind is set:
        return kind, frozenset(_snapshot(v, strict, budget) for v in value)
    if kind is dict:
        return kind, tuple((_snapshot(k, strict, budget), _snapshot(v, strict, budget)) for k,v in value.items())
    if not any(kind is t for t in (str, bytes, bool, int, float, type(None))):
        raise TypeError
    if budget is not None:
        if kind is str or kind is bytes:
            budget[0] -= len(value)
        elif kind is int:
            budget[0] -= value.bit_length() // 3
        if budget[0] < 0:
            raise ValueError
    return (int if kind is float and not strict else kind), value

def _view(value):
    # An optional observation must not change the outcome or call user methods.
    try:
        return _snapshot(value, strict=True, budget=[1024])
    except (ValueError, TypeError, RecursionError, RuntimeError):
        return None

def _difference(x, y, path=''):
    kind = type(y)
    if type(x) is kind:
        if kind in (list, tuple):
            for i, (a, b) in enumerate(zip(x, y)):
                mismatch = _difference(a, b, path + f'[{i}]')
                if mismatch:
                    return mismatch
            if len(x) == len(y):
                return None
            return f'{path}[{min(len(x), len(y))}] lengths differ: {len(x)} vs {len(y)}'
        if kind in (dict, set):
            if len(x) != len(y):
                return f'{path} lengths differ: {len(x)} vs {len(y)}'
            keys = {_snapshot(k): k for k in x}
            for k in y:
                key = _snapshot(k)
                if key not in keys:
                    return f'{path} missing {k!r}'
                if kind is dict:
                    mismatch = _difference(x[keys[key]], y[k], path + f'[{k!r}]')
                    if mismatch:
                        return mismatch
            return None
        if x == y:
            return None
        if kind in (str, bytes):
            for i, (a, b) in enumerate(zip(x, y)):
                if a != b:
                    return f'{path}[{i}] got {a!r}, expected {b!r}'
            return f'{path}[{min(len(x), len(y))}] lengths differ: {len(x)} vs {len(y)}'
    elif (kind is int and type(x) is float or kind is float and type(x) is int) and x == y:
        return None
    return f'{path} got {repr(x)[:55]}, expected {repr(y)[:55]}'

_candidate = None
_results = []
_notes, _observed = [], []
_symptoms = []
for _continue, (_args, _kwargs, _expected), _rounding in zip(_reuse, _cases, _roundings, strict=True):
    _symptom = 'value'
    if _observe:
        _note = {}
        _notes.append(_note)
        _inputs = _args, _kwargs
        _original = _view(_inputs)
    try:
        if not _continue or _candidate is None:
            _candidate = None
            _candidate = _fresh_candidate()
        if _preserve:
            _before = _snapshot((_args, _kwargs), strict=True)
        _actual = _candidate(*_args, **_kwargs)
        if _observe:
            _value = _view(_actual)
            if _value is not None:
                _observed.append((_actual, _value, _note))
        if _preserve and _before != _snapshot((_args, _kwargs), strict=True):
            _result = 'mutated input'
            _symptom = 'mutation'
        else:
            if _rounding is not None:
                if type(_actual) is not float and type(_actual) is not int:
                    raise TypeError('Non-numeric result')
                _actual = round(_actual, *_rounding)
            _result = _difference(_actual, _expected)
            if (_observe and not _result and _value is not None
                    and (_want := _view(_expected)) is not None and _value != _want):
                _note['same_value_other_type_or_order'] = ascii(_actual)[:96]
            if _result:
                _short = repr(_actual)
                if len(_short) <= 160:
                    _result = _short
    except Exception as _exc:
        _result = type(_exc).__name__
        _symptom = 'raised ' + _result
    if _observe:
        _after = _view(_inputs)
        if _original is not None and _after is not None and _after != _original:
            _note['inputs_after_call'] = ascii(_inputs)[:96]
        # Capture the first change. A third call can restore the first result.
        for _saved, _initial, _prior in _observed:
            if _prior is _note or 'result_after_calls' in _prior:
                continue
            _after = _view(_saved)
            if _after is not None and _initial != _after:
                _prior['result_after_calls'] = ascii(_saved)[:96]
    _symptoms.append(_symptom)
    _results.append(None if _result is None else _result[:160] or '<empty result>')
# Preserve all grades. Spend the three diagnostic slots on short witnesses
# for different symptoms first, after the last call has finished.
_failed = [i for i in _priority or range(len(_results)) if _results[i] is not None]
_examples = {}
if _priority:
    for _i in _failed:
        _examples.setdefault(_symptoms[_i], _i)
_visible = set(list(dict.fromkeys([*_examples.values(), *_failed]))[:3])
for _i in _failed:
    if _i not in _visible:
        _results[_i] = ''
if _observe:
    # Large differential batches can repeat an observation on every row. Keep
    # all outcomes and up to three examples of each kind within the output cap.
    if len(_notes) > 24:
        _shown = {}
        for _note in _notes:
            for _field in tuple(_note):
                _shown[_field] = _shown.get(_field, 0) + 1
                if _shown[_field] > 3:
                    del _note[_field]
    _results = dict(results=_results, notes=_notes)
print('\\nexamples=' + _json.dumps(_results, ensure_ascii=True))
'''
