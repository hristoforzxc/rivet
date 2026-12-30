"""Limits and value operations for the Python expression tracer.

Only data created by the tracer can reach an operation. No file handles,
modules, code objects or host callables are values in this language.
"""

from __future__ import annotations

import ast
from collections import Counter, defaultdict, deque
import math
import operator
import re
from string import Formatter

from .calculation import checkpoint


MAX_ITEMS = 2048
MAX_TEXT = 8192
MAX_BITS = 2048
MAX_WEIGHT = 32768
SCALARS = (bool, int, float, str, bytes, type(None))
SEQUENCES = (str, bytes, list, tuple)
MAPPINGS = (dict, Counter, defaultdict)
SETS = (set, frozenset)
CONTAINERS = (list, tuple, *MAPPINGS, *SETS, deque)
VIEWS = (type({}.keys()), type({}.items()), type({}.values()))


class Unsupported(ValueError):
    """The expression is outside the supported subset or its resource limits."""


class DataKeyError(KeyError):
    """A missing key in the input data, distinct from an unrecognized operation or name."""


def require(condition):
    if not condition:
        raise Unsupported


class Stream:
    """Opaque one-shot sequence, available only to iteration, never to host reflection."""
    __slots__ = ('items',)

    def __init__(self, items):
        self.items = iter(items)


class Limits:
    def __init__(self):
        self.steps = 0
        self.volume = 0
        self.depth = 0

    def tick(self):
        self.steps += 1
        if self.steps & 63 == 1:
            checkpoint()
        require(self.steps <= 80000)

    def consume(self, size):
        self.volume += size
        require(self.volume <= 4_000_000)

    def value(self, obj):
        """Bound expanded size, including shared containers. Fail on cycles."""
        self._weight(obj, set(), MAX_WEIGHT)
        return obj

    def inspect(self, obj):
        """Check existing storage without billing its entire size as newly allocated.

        Scan the actual contents each time, so no alias or callback can leave
        stale size metadata. Only a flat collection of small integers qualifies.
        Its worst expanded weight is 1 + 2 * MAX_ITEMS, including dictionary keys.
        """
        kind = type(obj)
        if kind in (list, dict) and len(obj) >= 16:
            require(len(obj) <= MAX_ITEMS)
            groups = (obj, obj.values()) if kind is dict else (obj,)
            if all(all(map(int.__instancecheck__, group)) and
                   max(group).bit_length() <= 31 and min(group).bit_length() <= 31 for group in groups):
                self.consume(1 + len(groups) * ((len(obj) + 7) // 8))
                return obj
        return self.value(obj)

    def _weight(self, obj, seen, remaining):
        kind = type(obj)
        require(remaining > 0)
        size = 1
        if kind is int:
            require(obj.bit_length() <= MAX_BITS)
            size += obj.bit_length() // 32
        elif kind is float:
            # Shortest-path and minimization algorithms often initialize
            # entries to infinity. Only finite numbers can leave as literals.
            require(not math.isnan(obj))
        elif kind in (str, bytes):
            require(len(obj) <= MAX_TEXT)
            size += len(obj)
        elif kind in CONTAINERS or kind in VIEWS:
            require(len(obj) <= MAX_ITEMS and len(seen) < 20 and id(obj) not in seen)
            seen.add(id(obj))
            entries = obj.items() if kind in MAPPINGS else obj
            for entry in entries:
                key = entry[0] if kind in MAPPINGS else entry
                size += self._weight(key, seen, remaining - size)
                if kind in MAPPINGS:
                    size += self._weight(entry[1], seen, remaining - size)
            seen.remove(id(obj))
        elif kind is range:
            require(len(obj) <= MAX_ITEMS and max(v.bit_length() for v in (obj.start, obj.stop, obj.step)) <= MAX_BITS)
            size += len(obj)
        else:
            require(kind in (type(None), bool, Stream))
        require(size <= remaining)
        self.consume(size)
        return size

    def iterate(self, obj, *, unordered=False):
        kind = type(obj)
        require(kind in (*SEQUENCES, *VIEWS, *MAPPINGS, deque, range, Stream) or unordered and kind in SETS)
        return self._iterate(obj.items if kind is Stream else iter(obj))

    def _iterate(self, source):
        for i, item in enumerate(source):
            self.tick()
            require(i < MAX_TEXT)
            yield self.value(item)

    def collect(self, iterable, *, unordered=False):
        values = []
        for item in self.iterate(iterable, unordered=unordered):
            require(len(values) < MAX_ITEMS)
            values.append(item)
        return self.value(values)

    def pairs(self, source):
        # Snapshot each pair before requesting another. A producer may reuse
        # the same list for every record or return one-shot pairs of its own.
        for i, row in enumerate(self.iterate(source)):
            require(i < MAX_ITEMS)
            key, value = self.iterate(row)
            yield key, value

    def sort(self, source, *, key=None, reverse=False):
        # An unordered input requires a total order with no tied keys or
        # callbacks that could observe the traversal order.
        unordered = type(source) in SETS
        require(not unordered or key is None)
        values = self.collect(source, unordered=unordered)
        values.sort(key=key, reverse=reverse)
        if unordered:
            for a, b in zip(values, values[1:]):
                require(a < b or b < a)
        return self.value(values)


def printable(obj, *, final=False):
    """Require an ordinary, fully expanded value. Set order cannot determine a string."""
    kind = type(obj)
    if kind in (list, tuple, dict, set):
        require(final or kind is not set)
        for part in obj:
            printable(part, final=final)
            if kind is dict:
                printable(obj[part], final=final)
    else:
        require(kind in SCALARS)
        if final and kind is float:
            require(math.isfinite(obj))


def display(obj):
    """Return a stable literal even for nested sets. Keep dictionary insertion order."""
    if type(obj) is set:
        return '{' + ', '.join(sorted(map(display, obj))) + '}' if obj else 'set()'
    if type(obj) is list:
        return '[' + ', '.join(map(display, obj)) + ']'
    if type(obj) is dict:
        return '{' + ', '.join(display(k) + ': ' + display(v) for k, v in obj.items()) + '}'
    if type(obj) is tuple:
        return '(' + ', '.join(map(display, obj)) + (',' if len(obj) == 1 else '') + ')'
    require(type(obj) in SCALARS)
    return repr(obj)


_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
           ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
           ast.BitAnd: operator.and_, ast.BitOr: operator.or_, ast.BitXor: operator.xor,
           ast.LShift: operator.lshift, ast.RShift: operator.rshift}
_INPLACE = {ast.Add: operator.iadd, ast.Sub: operator.isub, ast.Mult: operator.imul,
            ast.BitAnd: operator.iand, ast.BitOr: operator.ior, ast.BitXor: operator.ixor}
UNARY = {ast.Not: operator.not_, ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Invert: operator.invert}
COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Gt: operator.gt, ast.GtE: operator.ge,
           ast.Lt: operator.lt, ast.LtE: operator.le, ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b}


_PERCENT = re.compile(r'%[-+# 0]*([0-9]{0,4})(?:\.([0-9]{0,4}))?[diouxXeEfFgGcrsa]')


def _percent(pattern, values):
    """Format one field at a time. No dynamic widths, mapping lookups or large allocations."""
    args = values if type(values) is tuple else (values,)
    result, pos, index = '', 0, 0
    while (start := pattern.find('%', pos)) >= 0:
        result += pattern[pos:start]
        if pattern.startswith('%%', start):
            result += '%'
            pos = start + 2
            continue
        match = _PERCENT.match(pattern, start)
        require(match and index < len(args) and all(int(n or 0) <= MAX_TEXT for n in match.groups()))
        printable(args[index])
        result += match[0] % (args[index],)
        require(len(result) <= MAX_TEXT)
        index += 1
        pos = match.end()
    require(index == len(args))
    return result + pattern[pos:]


def binary(op, left, right, *, inplace=False):
    """Avoid constructing a large result before checking it."""
    if op is ast.Mult and (type(left) in (*SEQUENCES, deque) or type(right) in (*SEQUENCES, deque)):
        value, count = (left, right) if type(left) in (*SEQUENCES, deque) else (right, left)
        require(type(count) in (int, bool) and len(value) * max(count, 0) <=
                (MAX_TEXT if type(value) in (str, bytes) else MAX_ITEMS))
    elif op is ast.Mod:
        if type(left) is str:
            return _percent(left, right)
        require(type(left) in (int, bool, float))
    elif op is ast.Pow:
        require(type(right) in (int, bool, float) and abs(right) <= MAX_BITS)
        if type(left) is int and type(right) is int and right > 0:
            require((left.bit_length() - 1) * right <= MAX_BITS)
    elif op in (ast.LShift, ast.RShift):
        require(type(right) in (int, bool) and 0 <= right <= MAX_BITS)
    fn = _INPLACE.get(op) if inplace and type(left) in (list, set, *MAPPINGS, deque) else None
    return (fn or _BINARY[op])(left, right)


def field(value, spec='', conversion=None):
    printable(value)
    require(type(spec) is str and len(spec) <= 30 and '{' not in spec and '}' not in spec and
            all(int(n) <= MAX_TEXT for n in re.findall(r'\d+', spec)))
    if conversion is not None:
        value = {'s': str, 'r': repr, 'a': ascii}[conversion](value)
    return format(value, spec)


def interpolate(pattern, args, keywords):
    """Fields may name immediate values only. No chained lookups or dynamic specs."""
    result, auto, numbered = '', 0, False
    for prefix, name, spec, conversion in Formatter().parse(pattern):
        result += prefix
        if name is None:
            continue
        if name == '':
            require(not numbered)
            value = args[auto]
            auto += 1
        elif name.isdecimal():
            require(not auto)
            numbered = True
            value = args[int(name)]
        else:
            require(name.isidentifier())
            value = keywords[name]
        result += field(value, spec, conversion)
        require(len(result) <= MAX_TEXT)
    return result


# Only methods of these exact types are dispatched. Attribute reads are never
# passed through. Every other method is unsupported, even on string literals.
_TEXT = ('capitalize center count endswith expandtabs find index isalnum isalpha isascii isdigit islower '
         'isspace istitle isupper join ljust lower lstrip partition removeprefix removesuffix replace rfind '
         'rindex rjust rpartition rsplit rstrip split splitlines startswith strip swapcase title upper zfill')
METHODS = {
    str: _TEXT + ' casefold encode format isdecimal isidentifier isnumeric isprintable maketrans translate',
    bytes: _TEXT + ' decode hex',
    int: 'bit_count bit_length as_integer_ratio', float: 'hex is_integer as_integer_ratio',
    list: 'append clear copy count extend index insert pop remove reverse sort',
    tuple: 'count index', range: 'count index',
    dict: 'clear copy fromkeys get items keys pop popitem setdefault update values',
    set: ('add clear copy difference difference_update discard intersection intersection_update isdisjoint '
          'issubset issuperset remove symmetric_difference symmetric_difference_update union update'),
}
METHODS = {k: frozenset(v.split()) for k, v in METHODS.items()}
METHODS[frozenset] = frozenset(('copy', 'difference', 'intersection', 'isdisjoint', 'issubset', 'issuperset',
                               'symmetric_difference', 'union'))
METHODS[defaultdict] = METHODS[dict] - {'fromkeys'}
METHODS[Counter] = METHODS[defaultdict] | {'most_common', 'total', 'elements', 'subtract'}
METHODS[deque] = frozenset(('append appendleft clear copy count extend extendleft index insert pop popleft '
                           'remove reverse rotate').split())


def method(budget, obj, name, args, kw):
    kind = type(obj)
    require(name in METHODS.get(kind, ()))
    if name == 'format':
        return interpolate(obj, args, kw)
    if name in ('keys', 'values', 'items'):
        require(not args and not kw)
        return getattr(dict, name)(obj)
    if name in ('center', 'ljust', 'rjust', 'zfill'):
        require(args and type(args[0]) is int and args[0] <= MAX_TEXT)
    elif name == 'expandtabs':
        width = args[0] if args else kw.get('tabsize', 8)
        require(type(width) is int and max(width, 1) * len(obj) <= MAX_TEXT)
    elif name == 'join':
        require(len(args) == 1 and not kw)
        values = budget.collect(args[0])
        require(len(obj) * max(len(values) - 1, 0) + sum(map(len, values)) <= MAX_TEXT)
        args = [values]
    elif name == 'replace':
        require(len(args) >= 2 and type(args[0]) is kind and type(args[1]) is kind)
        count = obj.count(args[0])
        if len(args) == 3 and args[2] >= 0:
            count = min(args[2], count)
        require(len(obj) + count * (len(args[1]) - len(args[0])) <= MAX_TEXT)
    elif name in ('encode', 'decode'):
        encoding = args[0] if args else kw.get('encoding', 'utf-8')
        errors = args[1] if len(args) > 1 else kw.get('errors', 'strict')
        require(type(encoding) is str and encoding.lower() in ('utf8', 'utf-8', 'ascii', 'latin-1') and
                errors in ('strict', 'ignore', 'replace'))
    elif name == 'translate':
        require(len(args) == 1 and type(args[0]) is dict and not kw)
        largest = max((len(x) for x in args[0].values() if type(x) is str), default=1)
        require(len(obj) * max(1, largest) <= MAX_TEXT)
    elif name == 'maketrans':
        return str.maketrans(*args, **kw)
    elif name in ('extend', 'extendleft'):
        require(len(args) == 1 and not kw)
        if type(args[0]) is Stream:
            for item in budget.iterate(args[0]):
                require(len(obj) < MAX_ITEMS or kind is deque and obj.maxlen is not None)
                if name == 'extendleft':
                    obj.appendleft(item)
                else:
                    obj.append(item)
                budget.value(obj)
            return None
        args = [budget.collect(args[0])]
    elif name == 'fromkeys':
        require(1 <= len(args) <= 2 and not kw)
        return dict.fromkeys(budget.collect(args[0]), *args[1:])
    elif name == 'elements' and kind is Counter:
        require(not args and not kw and all(type(n) is int and n <= MAX_ITEMS for n in obj.values()))
        return Stream(obj.elements())
    elif name in ('update', 'subtract') and kind in MAPPINGS:
        require(len(args) <= 1)
        if args and type(args[0]) not in MAPPINGS:
            if kind is not Counter:
                args = [budget.pairs(args[0])]
            elif type(args[0]) is Stream:
                # A generator can observe intermediate counts and keys.
                for item in budget.iterate(args[0]):
                    getattr(kind, name)(obj, [item])
                    budget.value(obj)
                args = []
            else:
                args = [budget.collect(args[0])]
    elif name == 'sort':
        require(not args and 'key' not in kw)
    elif kind in SETS:
        if name not in ('add', 'discard', 'remove', 'clear', 'copy'):
            require(not kw and len(args) <= 16)
            # Native set operations may stop after a match or mutate the
            # receiver before they request the next value of a generator.
            args = [budget.iterate(x) if type(x) is Stream else x for x in args]
    try:
        result = getattr(kind, name)(obj, *args, **kw)
    except KeyError as exc:
        if (kind in MAPPINGS and name in ('pop', 'popitem')) or (kind is set and name == 'remove'):
            raise DataKeyError from exc
        raise
    if kind in (*MAPPINGS, set, list, deque):
        budget.inspect(obj)
    return result
