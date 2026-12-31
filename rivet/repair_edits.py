"""Small, source-preserving Python repairs. Candidate construction never sees a test value."""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass
from io import StringIO
import tokenize

from .calculation import checkpoint

_PAIRS = {'>': '>=', '>=': '>', '<': '<=', '<=': '<', '==': '!=', '!=': '==',
          '+': '-', '-': '+', '*': '/', '/': '//', '//': '/', '%': '//', '**': '*'}
_COMPARE = ('==', '!=', '<', '<=', '>', '>=')
_ARITHMETIC = ('+', '-', '*', '/', '//', '%', '**')
_GROUPS = (_COMPARE, _ARITHMETIC, ('is', 'is not'), ('in', 'not in'), ('and', 'or'),
           ('&', '|', '^'), ('<<', '>>'))
_CALLS = (('min', 'max'), ('any', 'all'), ('sum', 'len', 'min', 'max'), ('int', 'float', 'round'),
          ('list', 'set', 'tuple', 'sorted'), ('ord', 'chr'), ('abs', 'round'))
_METHODS = (('lower', 'upper', 'casefold', 'swapcase', 'title', 'capitalize'),
            ('strip', 'lstrip', 'rstrip'), ('split', 'rsplit'), ('find', 'rfind', 'index', 'rindex'),
            ('startswith', 'endswith'), ('isupper', 'islower', 'istitle'), ('floor', 'ceil'),
            ('isalpha', 'isdigit', 'isalnum', 'isnumeric', 'isspace'), ('append', 'extend'),
            ('union', 'intersection', 'difference', 'symmetric_difference'), ('keys', 'values', 'items'))


@dataclass(frozen=True, slots=True)
class Edit:
    start: int
    end: int
    text: str
    line: int
    kind: str
    priority: int

    def apply(self, source):
        return source[:self.start] + self.text + source[self.end:]


class _Text:
    """AST columns count UTF-8 bytes. Tokenizer columns count Unicode characters."""
    def __init__(self, source):
        self.source = source
        self.starts = [0] + [i + 1 for i, char in enumerate(source) if char == '\n']
        self.encoded = source.encode('utf-8').split(b'\n')
        self.tokens = []
        for token in tokenize.generate_tokens(StringIO(source).readline):
            if token.type in (tokenize.OP, tokenize.NAME):
                line, col = token.start
                self.tokens.append((self.starts[line - 1] + col, token.string, line))

    def pos(self, line, col):
        return self.starts[line - 1] + len(self.encoded[line - 1][:col].decode('utf-8'))

    def start(self, node):
        return self.pos(node.lineno, node.col_offset)

    def end(self, node):
        return self.pos(node.end_lineno, node.end_col_offset)

    def get(self, node):
        return self.source[self.start(node):self.end(node)]

    def replace(self, node, text, kind, priority):
        a, b = self.start(node), self.end(node)
        if self.source[a:b] != text and '#' not in self.source[a:b] and len(text) <= 1024:
            yield Edit(a, b, text, node.lineno, kind, priority)

    def operator(self, left, right, aug=False):
        begin, stop = self.end(left), self.start(right)
        parts = [(a, word, line) for a, word, line in self.tokens if begin <= a < stop and word not in ('(', ')')]
        if not parts:
            return
        start, op, line = parts[0]
        if len(parts) > 1 and op + ' ' + parts[1][1] in ('is not', 'not in'):
            op += ' ' + parts[1][1]
            if self.source[start:start + len(op)] != op:
                return
        end = start + len(op)
        if aug:
            op = op.removesuffix('=')
        for group in _GROUPS:
            if op not in group:
                continue
            for new in group:
                if new == op:
                    continue
                best = _PAIRS.get(op) == new or len(group) == 2
                priority = 2 if best else 6
                if group is _ARITHMETIC:
                    priority += 1
                yield Edit(start, end, new + ('=' if aug else ''), line, 'operator', priority)


def _local_nodes(node):
    """Never mutate function signatures, annotations, assertions or docstrings."""
    if isinstance(node, (ast.FunctionDef, ast.Lambda, ast.Assert, ast.Import, ast.ImportFrom)):
        return
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
        return
    yield node
    for child in ast.iter_child_nodes(node):
        if isinstance(node, ast.AnnAssign) and child is node.annotation:
            continue
        yield from _local_nodes(child)


def _nested(node):
    if isinstance(node, ast.Assert):
        return
    if isinstance(node, (ast.FunctionDef, ast.Lambda)):
        yield node
        parts = node.body if isinstance(node, ast.FunctionDef) else [node.body]
    elif isinstance(node, ast.AnnAssign):
        parts = [node.value] if node.value else []
    else:
        parts = ast.iter_child_nodes(node)
    for child in parts:
        yield from _nested(child)


def _scopes(definitions):
    for top in definitions:
        if not isinstance(top, ast.FunctionDef):
            continue
        for fn in _nested(top):
            spec = fn.args
            args = [a.arg for a in (*spec.posonlyargs, *spec.args, *spec.kwonlyargs, spec.vararg, spec.kwarg) if a]
            body = fn.body if isinstance(fn, ast.FunctionDef) else [fn.body]
            nodes = [n for stmt in body for n in _local_nodes(stmt)]
            stores = sorted((n for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)),
                            key=lambda x: (x.lineno, x.col_offset))
            names = list(dict.fromkeys([*args, *(n.id for n in stores)]))
            yield fn, nodes, names


def _simple(text, node, names):
    if isinstance(node, ast.Compare):
        for a, b in zip([node.left, *node.comparators], node.comparators):
            yield from text.operator(a, b)
    elif isinstance(node, ast.BoolOp):
        for a, b in zip(node.values, node.values[1:]):
            yield from text.operator(a, b)
    elif isinstance(node, ast.BinOp):
        yield from text.operator(node.left, node.right)
    elif isinstance(node, ast.AugAssign):
        yield from text.operator(node.target, node.value, True)
    elif isinstance(node, ast.Constant):
        if type(node.value) is bool:
            yield from text.replace(node, str(not node.value), 'boolean', 4)
        elif type(node.value) is int and node.value.bit_length() < 128:
            for delta in (-1, 1):
                yield from text.replace(node, str(node.value + delta), 'integer', 4)
    elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in names:
        for name in names:
            yield from text.replace(node, name, 'variable', 5)


def _alternatives(groups, value):
    for group in groups:
        if value in group:
            yield from (x for x in group if x != value)


def _swap(text, a, b, kind, priority):
    if a.lineno == b.end_lineno and text.end(a) < text.start(b):
        middle = text.source[text.end(a):text.start(b)]
        if middle.strip() == ',' and text.get(a) != text.get(b) and '#' not in text.get(a) + text.get(b):
            yield Edit(text.start(a), text.end(b), text.get(b) + middle + text.get(a), a.lineno, kind, priority)


def _offsets(text, node, priority):
    original = text.get(node)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)) and isinstance(node.right, ast.Constant):
        yield from text.replace(node, text.get(node.left), 'remove-offset', priority)
    if not isinstance(node, (ast.Call, ast.Name, ast.Attribute, ast.Subscript, ast.Constant)):
        original = '(' + original + ')'
    for delta in (' + 1', ' - 1'):
        yield from text.replace(node, original + delta, 'offset', priority)


def _call(text, node):
    fn, args, kw = node.func, node.args, node.keywords
    if len(args) == 2:
        yield from _swap(text, args[0], args[1], 'swap-arguments', 4)
    if isinstance(fn, ast.Name):
        for choice in _alternatives(_CALLS, fn.id):
            yield from text.replace(fn, choice, 'builtin', 2)
        if fn.id == 'range' and 1 <= len(args) <= 3:
            for arg in args[:2]:
                yield from _offsets(text, arg, 1)
            if len(args) == 1:
                for start in (1, 2):
                    yield from text.replace(args[0], f'{start}, {text.get(args[0])}', 'range-start', 5)
            if len(args) == 3:
                yield from text.replace(args[2], f'-({text.get(args[2])})', 'range-step', 2)
        if fn.id in ('sorted', 'list', 'tuple', 'str', 'int', 'float', 'set', 'round', 'abs', 'reversed'):
            if len(args) == 1 and not kw and not isinstance(args[0], ast.GeneratorExp):
                yield from text.replace(node, text.get(args[0]), 'unwrap-call', 4)
        if fn.id == 'sorted' and args and not any(k.arg == 'reverse' for k in kw):
            before = text.get(node)[:-1].rstrip().removesuffix(',')
            yield from text.replace(node, before + ', reverse=True)', 'order', 2)
    if isinstance(fn, ast.Attribute):
        for choice in _alternatives(_METHODS, fn.attr):
            end = text.end(fn)
            if text.source[end-len(fn.attr):end] == fn.attr:
                yield Edit(end-len(fn.attr), end, choice, fn.end_lineno, 'method', 3)
        if isinstance(fn.value, ast.Call) or fn.attr in ('strip', 'lower', 'upper', 'split', 'replace', 'copy'):
            yield from text.replace(node, text.get(fn.value), 'unwrap-method', 3)
        if fn.attr == 'sort' and not any(k.arg == 'reverse' for k in kw):
            prefix = text.get(node)[:-1].rstrip().removesuffix(',')
            yield from text.replace(node, prefix + (', ' if kw else '') + 'reverse=True)', 'order', 3)


def _is_call(node, names):
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in names


def _mean(text, node):
    """Try normalising a sum by the size of its input sequence."""
    if not (isinstance(node.op, (ast.Div, ast.FloorDiv)) and _is_call(node.left, ('sum',)) and node.left.args):
        return
    seq = node.left.args[0]
    if isinstance(seq, (ast.GeneratorExp, ast.ListComp)):
        if len(seq.generators) != 1 or seq.generators[0].ifs:
            return
        seq = seq.generators[0].iter
    if isinstance(seq, (ast.Name, ast.Subscript)):
        yield from text.replace(node.right, f'len({text.get(seq)})', 'normalise-sum', 1)


def _recover_scale(text, node, parent):
    """Apply an inverse after rounding a root, retaining the original degree."""
    if not isinstance(parent, ast.Compare) or not _is_call(node, ('round', 'int', 'floor', 'ceil')):
        return
    current = node
    while _is_call(current, ('round', 'int', 'floor', 'ceil')) and len(current.args) == 1:
        current = current.args[0]
    if not isinstance(current, ast.BinOp) or not isinstance(current.op, ast.Pow):
        return
    exp = current.right
    if (isinstance(exp, ast.BinOp) and isinstance(exp.op, ast.Div) and isinstance(exp.left, ast.Constant) and
            exp.left.value == 1 and isinstance(exp.right, ast.Constant) and type(exp.right.value) is int and
            2 <= exp.right.value <= 16):
        yield from text.replace(node, f'{text.get(node)} ** {exp.right.value}', 'inverse-power', 1)


def _callback(text, fn):
    """A key function that ignores its argument can turn a sort into a no-op."""
    if not isinstance(fn, ast.Lambda) or len(fn.args.args) != 1:
        return
    arg = fn.args.args[0].arg
    if any(isinstance(n, ast.Name) and n.id == arg for n in ast.walk(fn.body)):
        return
    for part in _local_nodes(fn.body):
        if isinstance(part, ast.Attribute) and isinstance(part.value, ast.Name):
            yield from text.replace(part.value, arg, 'callback-input', 2)
            if part.attr in ('count', 'find', 'startswith', 'endswith'):
                for conversion in ('str', 'bin', 'hex', 'oct'):
                    yield from text.replace(part.value, f'{conversion}({arg})', 'callback-input', 4)


def _loop_input(text, node):
    """Try the changing item when a loop calls a predicate on a fixed name."""
    if not isinstance(node, (ast.For, ast.comprehension)) or not isinstance(node.target, ast.Name):
        return
    item = node.target.id
    body = node.body if isinstance(node, ast.For) else node.ifs
    for stmt in body:
        for part in _local_nodes(stmt):
            if (isinstance(part, ast.Call) and len(part.args) == 1 and not part.keywords and
                    isinstance(part.func, ast.Name) and part.func.id not in ('range', 'len') and
                    isinstance(part.args[0], ast.Name) and part.args[0].id != item):
                yield from text.replace(part.args[0], item, 'loop-input', 1)


def _repeated_guard(text, node):
    """After a branch, testing its exact complement makes the final else unreachable."""
    if not (isinstance(node, ast.If) and len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If)
            and node.orelse[0].orelse):
        return
    first, second = node.test, node.orelse[0].test
    if not (isinstance(first, ast.Compare) and isinstance(second, ast.Compare) and
            len(first.ops) == len(second.ops) == 1 and
            all(isinstance(c.ops[0], (ast.Eq, ast.NotEq)) for c in (first, second)) and
            ast.dump(first.left) == ast.dump(second.left) and
            ast.dump(first.comparators[0]) == ast.dump(second.comparators[0])):
        return
    obj = second.left
    if (isinstance(obj, ast.BinOp) and isinstance(obj.op, ast.Mod) and isinstance(obj.right, ast.Constant)
            and type(obj.right.value) is int and 1 < obj.right.value < 128):
        for delta in (1, -1):
            divisor = obj.right.value + delta
            if divisor > 1:
                expr = ast.BinOp(obj.left, obj.op, ast.Constant(divisor))
                fixed = ast.Compare(expr, first.ops, second.comparators)
                yield from text.replace(second, ast.unparse(fixed), 'distinct-guard', 1)


def _parity(text, node):
    """Multiplying a fixed sign by a count loses parity. Try the count as the exponent."""
    if not (isinstance(node.op, ast.Mult) and isinstance(node.left, ast.BinOp)
            and isinstance(node.left.op, ast.Pow) and isinstance(node.left.right, ast.Constant)):
        return
    base = node.left.left
    if (isinstance(base, ast.UnaryOp) and isinstance(base.op, ast.USub) and
            isinstance(base.operand, ast.Constant) and base.operand.value == 1 and
            not isinstance(node.right, ast.Constant)):
        sign = ast.BinOp(base, ast.Pow(), node.right)
        yield from text.replace(node, '(' + ast.unparse(sign) + ')', 'power-exponent', 1)


def _duplicate_input(text, node):
    """Prefer removing a repeated addend to discarding a computed subtotal."""
    if not isinstance(node.op, ast.Add):
        return
    for term, other in ((node.left, node.right), (node.right, node.left)):
        if not isinstance(term, ast.Name) or not isinstance(other, ast.BinOp):
            continue
        if any(isinstance(n, ast.Name) and n.id == term.id for n in ast.walk(other)):
            yield from text.replace(node, '(' + text.get(other) + ')', 'remove-term', 2)
    if (isinstance(node.left, ast.BinOp) and isinstance(node.left.op, ast.Add) and
            isinstance(node.left.right, ast.Name) and isinstance(node.right, ast.BinOp)):
        extra = node.left.right.id
        if any(isinstance(n, ast.Name) and n.id == extra for n in ast.walk(node.right)):
            yield from text.replace(node.left, '(' + text.get(node.left.left) + ')', 'remove-term', 2)


def _slice(text, node):
    sl = node.slice
    for x in (sl.lower, sl.upper):
        if x:
            yield from _offsets(text, x, 2)
            yield from text.replace(x, '', 'open-slice', 4)
    if sl.step:
        if isinstance(sl.step, ast.UnaryOp) and isinstance(sl.step.op, ast.USub):
            yield from text.replace(sl.step, text.get(sl.step.operand), 'slice-direction', 2)
        else:
            yield from text.replace(sl.step, '-(' + text.get(sl.step) + ')', 'slice-direction', 2)
    if sl.lower and sl.upper:
        bounds = text.get(sl.upper) + ':' + text.get(sl.lower)
        if sl.step:
            bounds += ':' + text.get(sl.step)
        yield from text.replace(sl, bounds, 'swap-bounds', 3)
    if sl.step is None and sl.lower is None and sl.upper is None:
        yield from text.replace(sl, '::-1', 'slice-direction', 3)


def _expressions(text, node, parent, names, reusable):
    if isinstance(node, ast.Call):
        yield from _call(text, node)
        yield from _recover_scale(text, node, parent)
        if isinstance(parent, (ast.If, ast.While, ast.IfExp, ast.BoolOp, ast.Return, ast.comprehension)):
            yield from text.replace(node, f'(not {text.get(node)})', 'negate-predicate', 4)
    elif isinstance(node, ast.IfExp):
        a, b, cond = (text.get(x) for x in (node.orelse, node.body, node.test))
        yield from text.replace(node, f'({a} if {cond} else {b})', 'swap-arms', 2)
    elif isinstance(node, ast.BinOp):
        a, b, expr = text.get(node.left), text.get(node.right), text.get(node)
        yield from _mean(text, node)
        yield from _parity(text, node)
        yield from _duplicate_input(text, node)
        if isinstance(node.op, ast.Sub):
            yield from text.replace(node, f'abs({expr})', 'absolute-difference', 2)
        if isinstance(node.op, (ast.Sub, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)):
            swapped = ast.BinOp(node.right, node.op, node.left)
            yield from text.replace(node, '(' + ast.unparse(swapped) + ')', 'reverse-operands', 5)
        for term, value in ((node.left, a), (node.right, b)):
            if not isinstance(term, ast.Constant):
                priority = 2 if isinstance(term, ast.UnaryOp) and isinstance(term.operand, ast.Constant) else 4
                yield from text.replace(node, '(' + value + ')' if isinstance(term, ast.BinOp) else value,
                                        'remove-term', priority)
        if isinstance(node.left, ast.BinOp):
            x = node.left
            if isinstance(x.op, ast.Pow) and isinstance(node.op, ast.Mult):
                for exponent in (node.right, x.right):
                    other = ast.BinOp(x.left, x.op, exponent)
                    yield from text.replace(node, '(' + ast.unparse(other) + ')', 'power-exponent', 2)
            other = ast.BinOp(x.left, x.op, ast.BinOp(x.right, node.op, node.right))
            yield from text.replace(node, '(' + ast.unparse(other) + ')', 'regroup', 2)
        if isinstance(node.right, ast.BinOp):
            x = node.right
            other = ast.BinOp(ast.BinOp(node.left, node.op, x.left), x.op, x.right)
            yield from text.replace(node, '(' + ast.unparse(other) + ')', 'regroup', 2)
    elif isinstance(node, ast.UnaryOp):
        yield from text.replace(node, text.get(node.operand), 'remove-unary', 3)
    elif isinstance(node, ast.Constant) and type(node.value) is int:
        for value in (0, 1, 2, -1):
            yield from text.replace(node, str(value), 'small-integer', 6)
    elif isinstance(node, (ast.Tuple, ast.List)) and len(node.elts) <= 8:
        for a, b in zip(node.elts, node.elts[1:]):
            unpack = (isinstance(node.ctx, ast.Store) and isinstance(parent, ast.Assign)
                      and isinstance(parent.value, ast.Call))
            yield from _swap(text, a, b, 'swap-items', 1 if unpack else 2)
    elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
        if isinstance(node.slice, ast.Slice):
            yield from _slice(text, node)
            yield from text.replace(node, text.get(node.value), 'remove-slice', 4)
        else:
            yield from _offsets(text, node.slice, 4)
            for value in ('0', '-1'):
                yield from text.replace(node.slice, value, 'index', 5)
    elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
        fn = node.value.func
        if isinstance(fn, ast.Attribute) and fn.attr in ('append', 'extend', 'add', 'pop', 'remove', 'reverse', 'sort'):
            yield from text.replace(node, 'pass', 'skip-mutation', 4)
    if isinstance(node, (ast.If, ast.While)):
        yield from _repeated_guard(text, node)
        yield from text.replace(node.test, f'not ({text.get(node.test)})', 'negate-test', 4)
    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in names:
        for other in reusable:
            if other != node.id:
                priority = 4 if isinstance(parent, ast.Compare) and '[' in other else 7
                yield from text.replace(node, other, 'reuse-expression', priority)
    if isinstance(node, (ast.Name, ast.BinOp, ast.Subscript, ast.Call)):
        if isinstance(parent, (ast.Return, ast.Compare, ast.Assign, ast.BinOp)) and isinstance(getattr(node, 'ctx', ast.Load()), ast.Load):
            expr = text.get(node)
            for wrapper in ('abs', 'len', 'sum', 'sorted', 'min', 'max'):
                yield from text.replace(node, f'{wrapper}({expr})', 'wrap-call', 7)
            if isinstance(parent, ast.Return):
                yield from _offsets(text, node, 5)
                yield from text.replace(node, f'({expr})[::-1]', 'reverse', 5)


def _proposals(text, definitions, guided):
    for fn, nodes, names in _scopes(definitions):
        parents = {child: n for n in [fn, *nodes] for child in ast.iter_child_nodes(n)}
        reusable = []
        if guided:
            yield from _callback(text, fn)
            sequences, indices = {}, {}
            for node in nodes:
                yield from _loop_input(text, node)
                if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
                    sequences[node.value.id] = None
                if _is_call(node, ('len',)) and node.args and isinstance(node.args[0], ast.Name):
                    sequences[node.args[0].id] = None
                if isinstance(node, (ast.For, ast.comprehension)) and isinstance(node.target, ast.Name):
                    indices[node.target.id] = None
                if (isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load) or
                        isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and
                        node.func.id in ('len', 'sum', 'abs', 'min', 'max', 'str', 'int', 'float')):
                    part = text.get(node)
                    if len(part) < 48 and part not in reusable:
                        reusable.append(part)
            reusable = [f'{seq}[{i}]' for seq in list(sequences)[:6] for i in list(indices)[:4] if seq != i] + reusable
        for i, node in enumerate(nodes):
            if i % 16 == 0:
                checkpoint()
            yield from _simple(text, node, names)
            if guided:
                yield from _expressions(text, node, parents.get(node), names, reusable[:16])


def edits(source, definitions, failures, passing, *, guided):
    """Prioritize edits reached by failing examples, then low-impact syntax changes."""
    failed = Counter(line for group in failures for line in group)
    passed = Counter(line for group in passing for line in group)
    unique = {}
    for proposal in _proposals(_Text(source), definitions, guided):
        key = proposal.start, proposal.end, proposal.text
        if key not in unique or proposal.priority < unique[key].priority:
            unique[key] = proposal
        if len(unique) >= 8192:
            break

    def rank(edit):
        if not guided:
            return (edit.start,)
        lost = len(failures) - failed[edit.line]
        cost = 10 * edit.priority + 4 * min(passed[edit.line], 4)
        return lost, cost, edit.start, edit.end

    return sorted(unique.values(), key=rank)
