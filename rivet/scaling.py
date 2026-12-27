"""Small, advisory questions about repeated work under an explicit input limit."""

import ast
import re

from . import evidence


# A large bound is only a reason to ask about scale. It might bound a value
# instead of a length, and loops can terminate early or be amortized.
_BOUND = re.compile(
    r'(?i)(?:<=|≤|\\leq?(?![a-z])|\bup to\b|\bat most\b|\bне более\b|\bдо\b)[ \t$]{0,10}'
    r'(?:[1-9]\d{0,2}\s*(?:[×*]|\\(?:cdot|times))\s*)?'
    r'(?:10\s*(?:\^|\*\*)\s*\{?(?:[4-9]|[1-9]\d)\}?|[1-9]\d?e\+?(?:[4-9]|[1-9]\d)'
    r'|[1-9]\d{4,}|[1-9]\d{0,2}(?:[,_]\d{3}){2,}|[1-9]\d{1,2}[,_]\d{3})(?!\w|\.\d)')
_COMPLEXITY = re.compile(r'(?i)\b(?:time complexity|worst[- ]case time|asymptotic|асимптотик\w*|'
                         r'сложност\w* по времени)\b|\bO\([nNmMkK][ +*/)\-]')


def relevant(task):
    text = evidence.request_text(task)[:65_536]
    return bool(_BOUND.search(text) or _COMPLEXITY.search(text))


def _constant(node, value):
    return isinstance(node, ast.Constant) and type(node.value) is int and node.value == value


def _repeated(node):
    if not isinstance(node, ast.Call):
        return None
    fn, args = node.func, node.args
    if isinstance(fn, ast.Attribute):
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
        if fn.id in ('sum', 'min', 'max', 'any', 'all') and len(args) == 1 and isinstance(args[0], ast.Subscript):
            if isinstance(args[0].slice, ast.Slice):
                return 'Do overlapping slices repeatedly copy or scan the same values? Bound their total size.'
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
    hints = []
    pending = [(root, False)]
    for _ in range(20_000):
        if not pending or len(hints) == 3:
            break
        node, loop = pending.pop()
        if loop and (question := _repeated(node)) and question not in seen:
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
