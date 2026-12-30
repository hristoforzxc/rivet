"""Ask about repeated work and storage under an explicit input limit."""

import ast
import re

from . import evidence


# Abstract symbols, instantiated only with the reviewer's own input alphabet.
# A validator still decides whether an instantiation belongs to the domain.
_PAIRS = (('000000', '000'), ('0101010', '010'), ('000000', '001'),
          ('000001', '001'), ('0101001', '0101'), ('0101', '0101'))
PERIODS = tuple(dict.fromkeys(order for pair in _PAIRS for order in (pair, pair[::-1])))


# A large bound is only a reason to ask about scale. It might bound a value
# instead of a length, and loops can terminate early or be amortized.
_BOUND = re.compile(
    r'(?i)(?:<=|≤|\\leq?(?![a-z])|\bup to\b|\bat most\b|\bне более\b|\bдо\b)[ \t$]{0,10}'
    r'(?:[1-9]\d{0,2}\s*(?:[×*]|\\(?:cdot|times))\s*)?'
    r'(?:10\s*(?:\^|\*\*)\s*\{?(?:[4-9]|[1-9]\d)\}?|[1-9]\d?e\+?(?:[4-9]|[1-9]\d)'
    r'|[1-9]\d{4,}|[1-9]\d{0,2}(?:[,_]\d{3}){2,}|[1-9]\d{1,2}[,_]\d{3})(?!\w|\.\d)')
_COMPLEXITY = re.compile(r'(?i)\b(?:(?:time|space|memory) complexity|worst[- ]case time|memory limit|'
                         r'asymptotic|асимптотик\w*|сложност\w* по (?:времени|памяти)|ограничение памяти)\b|'
                         r'\bO\([nNmMkK][ +*/)\-]')


def alternating_play(task):
    """Only direct a reviewer to game-tree search when both turns and an outcome are explicit."""
    text = evidence.request_text(task)[:65_536]
    return bool(re.search(r'\b(?:take turns|alternat(?:e|ing) moves|move alternately|ходят по очереди|'
                          r'поочер[её]дно делают ходы)\b', text, re.I) and
                re.search(r'\b(?:wins?|winner|loses?|winning|победител\w*|выигр\w*|проигр\w*)\b', text, re.I))


def relevant(task):
    text = evidence.request_text(task)[:65_536]
    return bool(_BOUND.search(text) or _COMPLEXITY.search(text))


def _constant(node, value):
    return isinstance(node, ast.Constant) and type(node.value) is int and node.value == value


_SLICE = 'Do overlapping slices repeatedly copy or scan the same values? Bound their total size.'
_STORAGE = ('How many cells can this table retain at the largest input? Check the memory limit. '
            'Can rows be reused or unreachable states omitted?')


def _variable_count(node):
    if isinstance(node, (ast.Name, ast.Attribute, ast.Subscript)):
        return True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        return node.func.id == 'len' and len(node.args) == 1
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
        # Keep the inspection constant-sized even for very deep expressions.
        return isinstance(node.left, (ast.Name, ast.Call)) or isinstance(node.right, (ast.Name, ast.Call))
    return False


def _sized_list(node):
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        for items, count in ((node.left, node.right), (node.right, node.left)):
            if isinstance(items, ast.List) and items.elts and _variable_count(count):
                return items.elts[0]
    if isinstance(node, ast.ListComp) and len(node.generators) == 1:
        gen, = node.generators
        iterator = gen.iter
        if gen.ifs or gen.is_async:
            return None
        if isinstance(iterator, ast.Call) and isinstance(iterator.func, ast.Name) and iterator.func.id == 'range':
            if len(iterator.args) == 1 and _variable_count(iterator.args[0]):
                return node.elt
        elif isinstance(iterator, (ast.Name, ast.Attribute)):
            return node.elt
    return None


def _table(node):
    row = _sized_list(node)
    return row is not None and _sized_list(row) is not None


def _short_slice(lo, hi):
    if (isinstance(hi, ast.Constant) and type(hi.value) is int and 0 <= hi.value <= 32
            and (lo is None or isinstance(lo, ast.Constant))):
        return True
    if (isinstance(lo, ast.Name) and isinstance(hi, ast.BinOp) and isinstance(hi.op, ast.Add)
            and isinstance(hi.left, ast.Name) and hi.left.id == lo.id and isinstance(hi.right, ast.Constant)
            and type(hi.right.value) is int and 0 <= hi.right.value <= 32):
        return True
    return False


def _overlap_cursor(node):
    """Recognize a search position updated from the preceding hit, not just any start offset."""
    if isinstance(node, ast.Assign) and len(node.targets) == 1:
        target = node.targets[0]
    elif isinstance(node, (ast.NamedExpr, ast.AnnAssign)):
        target = node.target
    else:
        return None
    call = node.value
    if not (isinstance(target, ast.Name) and isinstance(call, ast.Call) and len(call.args) == 2
            and isinstance(call.func, ast.Attribute) and call.func.attr in ('find', 'index')
            and isinstance(call.args[0], ast.Name)):
        return None
    start = call.args[1]
    if (isinstance(start, ast.BinOp) and isinstance(start.op, ast.Add) and _constant(start.right, 1)
            and isinstance(start.left, ast.Name) and start.left.id == target.id):
        return call


def _repeated(node, *, advances_one=False):
    if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load) and isinstance(node.slice, ast.Slice):
        lo, hi = node.slice.lower, node.slice.upper
        if not _short_slice(lo, hi):
            return _SLICE
    if isinstance(node, ast.Compare):
        for op, target in zip(node.ops, node.comparators):
            if (isinstance(op, (ast.In, ast.NotIn)) and isinstance(target, ast.Call)
                    and isinstance(target.func, ast.Name) and target.func.id in ('set', 'list', 'tuple', 'frozenset')
                    and len(target.args) == 1 and isinstance(target.args[0], (ast.Name, ast.Attribute))):
                return 'Is the lookup collection rebuilt for every membership test? Can it be constructed once?'
    if not isinstance(node, ast.Call):
        return None
    fn, args = node.func, node.args
    if isinstance(fn, ast.Attribute):
        if advances_one:
            return ('If legal, search a run of 2m identical symbols for m copies. Advancing by one gives '
                    'm+1 overlapping matches spanning m(m+1) symbols with repeats. Can a prefix table '
                    'or another single pass avoid rescanning the pattern?')
        if fn.attr in ('count', 'index', 'rindex') and len(args) == 1 and isinstance(fn.value, (ast.Name, ast.Attribute)):
            return 'Can each count or index lookup scan the whole sequence? Consider indexing values once.'
        if (fn.attr in ('find', 'index', 'rfind', 'rindex') and len(args) >= 2
                and not isinstance(args[0], ast.Constant)):
            return 'Can overlapping matches force repeated scans of a long pattern? Try a periodic input.'
        if (fn.attr == 'pop' and len(args) == 1 or fn.attr == 'insert' and len(args) == 2) and _constant(args[0], 0):
            return 'If this is a list, how many elements must shift at the front across all iterations?'
        if fn.attr == 'sort':
            return 'How much data is sorted across all iterations? Can the ordering be maintained once?'
    if isinstance(fn, ast.Name) and args:
        if fn.id == 'sorted' and not isinstance(args[0], (ast.List, ast.Tuple, ast.Set, ast.Constant)):
            return 'Is a growing or unchanged collection sorted from scratch on each iteration?'
    return None


def questions(source):
    """Return specific prompts for review. No scores, execution or inferred asymptotic claims."""
    if not source or len(source) > 65_536:
        return []
    try:
        root = ast.parse(source)
    except (ValueError, SyntaxError, RecursionError, OverflowError):
        return []
    seen = set()
    cursors = set()
    hints = []
    pending = [(root, False)]
    for _ in range(20_000):
        if not pending or len(hints) == 3:
            break
        node, loop = pending.pop()
        if loop and (cursor := _overlap_cursor(node)):
            cursors.add(cursor)
        question = _STORAGE if _table(node) else _repeated(node, advances_one=node in cursors) if loop else None
        if question and question not in seen:
            hints.append(dict(line=node.lineno, question=question))
            seen.add(question)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            loop = False
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            # A for-loop evaluates its iterator once. Its body is the part that repeats.
            pending.extend((item, loop) for item in node.orelse)
            pending.extend((item, True) for item in reversed(node.body))
            pending.append((node.test, True) if isinstance(node, ast.While) else (node.iter, loop))
        elif isinstance(node, (ast.GeneratorExp, ast.ListComp, ast.SetComp, ast.DictComp)):
            items = (node.key, node.value) if isinstance(node, ast.DictComp) else (node.elt,)
            pending.extend((item, True) for item in items)
            for index, generator in enumerate(node.generators):
                pending.append((generator.iter, loop or index > 0))
                pending.extend((item, True) for item in generator.ifs)
        else:
            pending.extend((item, loop) for item in reversed(list(ast.iter_child_nodes(node))))
    return sorted(hints, key=lambda row: row['line'])
