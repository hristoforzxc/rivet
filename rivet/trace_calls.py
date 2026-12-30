"""Named operations for the local Python tracer. Only inert references cross the call boundary."""

from __future__ import annotations

import ast
import bisect
from collections import Counter, defaultdict, deque
import copy
from dataclasses import dataclass
import functools
import heapq
import itertools
import math
import string

from .trace_values import (CONTAINERS, MAPPINGS, MAX_BITS, MAX_ITEMS, MAX_TEXT, METHODS, SCALARS, SEQUENCES, SETS, VIEWS,
                           DataKeyError, Limits, Stream, Unsupported, binary, method, printable, require)


@dataclass(frozen=True, eq=False, slots=True)
class Symbol:
    """A user function, builtin, imported name or bound method, never a host object handle."""
    group: str
    name: str
    target: object = None


_TYPES = {t.__name__: t for t in (str, int, float, bool, bytes, list, tuple, dict, *SETS, range, type(None))}
_SCALAR = dict(abs=abs, bin=bin, bool=bool, chr=chr, divmod=divmod, float=float, hex=hex, int=int,
               len=len, oct=oct, ord=ord, range=range, round=round)
_NAMES = ('all any ascii bytes dict enumerate filter format frozenset isinstance iter list map max min next pow '
          'repr reversed set sorted str sum tuple type zip')
BUILTINS = {name: Symbol('builtin', name) for name in (*_SCALAR, *_NAMES.split())}
_BUILTIN_TYPES = {k: BUILTINS.get(k, Symbol('builtin', k)) for k in _TYPES}
_COLLECTIONS = {cls.__name__: cls for cls in (deque, defaultdict, Counter)}
_COLLECTION_TYPES = {k: Symbol('collections', k) for k in _COLLECTIONS}
_MATH = frozenset(('acos acosh asin asinh atan atan2 atanh ceil comb copysign cos cosh degrees dist erf erfc '
                   'exp expm1 fabs factorial floor fmod frexp fsum gamma gcd hypot isclose isfinite isinf isnan '
                   'isqrt lcm ldexp lgamma log log10 log1p log2 modf perm pow prod radians remainder sin sinh '
                   'sqrt tan tanh trunc').split())
_CONSTANTS = {
    'math': {k: getattr(math, k) for k in ('pi', 'tau', 'e', 'inf')},
    'string': {k: getattr(string, k) for k in ('ascii_letters', 'ascii_lowercase', 'ascii_uppercase', 'digits',
                                               'hexdigits', 'octdigits', 'punctuation', 'whitespace', 'printable')},
}
_STATIC = {'str': ('maketrans',), 'bytes': ('fromhex',), 'dict': ('fromkeys',), 'float': ('fromhex',),
           'int': ('from_bytes',)}
_OPERATORS = dict(add=ast.Add, sub=ast.Sub, mul=ast.Mult, mod=ast.Mod, xor=ast.BitXor,
                  or_=ast.BitOr, and_=ast.BitAnd, floordiv=ast.FloorDiv, truediv=ast.Div, pow=ast.Pow)
_LIBRARY = {
    'typing': frozenset(('Any Callable Collection Counter DefaultDict Deque Dict FrozenSet Generator Hashable '
                         'Iterable Iterator List Literal Mapping MutableMapping MutableSequence Optional Sequence '
                         'Set Tuple Union').split()),
    '__future__': {'annotations'},
    'collections': _COLLECTIONS,
    'copy': {'copy', 'deepcopy'},
    'math': _MATH,
    're': {'compile', 'escape', 'search', 'match', 'fullmatch', 'findall', 'split', 'sub', 'subn'},
    'operator': {*_OPERATORS, 'itemgetter'},
    'statistics': {'mean', 'fmean', 'median', 'median_low', 'median_high', 'mode', 'multimode'},
    'functools': {'reduce', 'cache', 'lru_cache', 'partial'},
    'heapq': {'heapify', 'heappush', 'heappop', 'heapreplace', 'heappushpop', 'nlargest', 'nsmallest'},
    'bisect': {'bisect', 'bisect_left', 'bisect_right', 'insort', 'insort_left', 'insort_right'},
    'itertools': {'accumulate', 'chain', 'combinations', 'combinations_with_replacement', 'islice',
                  'pairwise', 'permutations', 'product', 'repeat', 'zip_longest', 'groupby', 'compress',
                  'dropwhile', 'takewhile', 'starmap', 'cycle', 'tee', 'batched', 'count', 'filterfalse'},
}


def module(name):
    require(name in _CONSTANTS or name in _LIBRARY)
    return Symbol('module', name)


def attribute(obj, name):
    if type(obj) is Symbol:
        if obj.group == 'pattern':
            require(name in _LIBRARY['re'] - {'compile', 'escape'})
            return Symbol('pattern_method', name, obj.target)
        if obj.group == 'match':
            require(name in ('group', 'groups', 'start', 'end', 'span'))
            return Symbol('capture', name, obj.target)
        if obj.group == 'module':
            if obj.name == 'collections':
                return _COLLECTION_TYPES[name]
            if name in _LIBRARY.get(obj.name, ()):
                return Symbol(obj.name, name)
            return _CONSTANTS[obj.name][name]
        if obj.group == 'itertools' and obj.name == 'chain' and name == 'from_iterable':
            return Symbol('itertools', name)
        require(obj.group == 'builtin' and obj.name in _TYPES)
        require(name in _STATIC.get(obj.name, ()) or name in METHODS.get(_TYPES[obj.name], ()))
        return Symbol('unbound', name, obj.name)
    if type(obj) is range and name in ('start', 'step', 'stop'):
        return getattr(obj, name)
    if type(obj) is deque and name == 'maxlen':
        return obj.maxlen
    require(name in METHODS.get(type(obj), ()))
    return Symbol('bound', name, obj)


def math_call(budget, name, args, kw):
    require(name in _MATH)
    if name in ('factorial', 'comb', 'perm'):
        require(not kw and args and all(type(x) is int and 0 <= x <= 256 for x in args))
    elif name in ('prod', 'fsum', 'dist'):
        require(len(args) == (2 if name == 'dist' else 1))
        if name == 'prod':
            require(set(kw) <= {'start'})
            result = kw.get('start', 1)
            for x in budget.iterate(args[0]):
                require(type(x) in (int, float, bool) and type(result) in (int, float, bool))
                result = budget.value(result * x)
            return result
        args = [budget.collect(x) for x in args]
    else:
        require(len(args) <= 64 and all(type(x) in (int, float, bool) for x in args))
    return getattr(math, name)(*args, **kw)


def _type_spec(value):
    if type(value) is tuple:
        return tuple(_type_spec(x) for x in value)
    require(type(value) is Symbol)
    if value.group == 'collections':
        return _COLLECTIONS[value.name]
    require(value.group == 'builtin' and value.name in _TYPES)
    return _TYPES[value.name]


def _copyable(value):
    """Accept only checked data. Even a nested stream may point back into the evaluator."""
    kind = type(value)
    if kind in CONTAINERS:
        for key in value:
            _copyable(key)
            if kind in MAPPINGS:
                _copyable(value[key])
    else:
        require(kind in (*SCALARS, range))


class Calls(Limits):
    def memoize(self, function, size, typed):
        # Only the internal dispatcher gets a cache. The untrusted syntax tree
        # can refer to the result by an inert index for this request alone.
        if not hasattr(self, '_memo'):
            self._memo = []
            self._misses = 0
        require(len(self._memo) < 128)

        @functools.lru_cache(maxsize=size, typed=typed)
        def dispatch(*args, **kw):
            self._misses += 1
            require(self._misses <= MAX_ITEMS)
            return self.value(self.call_user(function.target, list(args), kw))

        self._memo.append(dispatch)
        return Symbol('memo', function.name, len(self._memo) - 1)

    def apply(self, fn, args, kw):
        self.tick()
        require(type(fn) is Symbol and len(args) + len(kw) <= 128)
        # Evaluating a later argument can change storage referenced by an earlier one.
        for value in (*args, *kw.values()):
            if type(value) is not Symbol and not (type(value) is tuple and all(type(x) is Symbol for x in value)):
                self.value(value)
        if fn.group == 'user':
            return self.call_user(fn.target, args, kw)
        if fn.group == 'memo':
            for item in (*args, *kw.values()):
                self.value(item)
            return self._memo[fn.target](*args, **kw)
        if fn.group == 'builtin':
            return self.builtin(fn.name, args, kw)
        if fn.group == 'collections':
            return self.collection(fn.name, args, kw)
        if fn.group == 'copy':
            require(len(args) == 1 and not kw)
            _copyable(args[0])
            return (copy.deepcopy if fn.name == 'deepcopy' else copy.copy)(args[0])
        if fn.group == 'math':
            return math_call(self, fn.name, args, kw)
        if fn.group in ('re', 'pattern_method', 'capture'):
            from . import trace_patterns
            return trace_patterns.apply(self, fn, args, kw)
        if fn.group == 'statistics':
            import statistics
            require(len(args) == 1 and not kw and fn.name in _LIBRARY['statistics'])
            values = self.collect(args[0])
            if fn.name not in ('mode', 'multimode'):
                require(all(type(x) in (int, float, bool) for x in values))
            return getattr(statistics, fn.name)(values)
        if fn.group == 'operator':
            if fn.name == 'itemgetter':
                require(args and not kw)
                return Symbol('getter', fn.name, self.value(tuple(args)))
            require(len(args) == 2 and not kw)
            return binary(_OPERATORS[fn.name], *args)
        if fn.group == 'getter':
            require(len(args) == 1 and not kw and type(args[0]) in (*SEQUENCES, *MAPPINGS, deque, range))
            parts = []
            for index in fn.target:
                try:
                    parts.append(self.value(args[0][index]))
                except KeyError as exc:
                    raise DataKeyError from exc
                if type(args[0]) is defaultdict:
                    self.inspect(args[0])
            return parts[0] if len(parts) == 1 else tuple(parts)
        if fn.group == 'functools':
            if fn.name == 'partial':
                require(args and type(args[0]) is Symbol)
                target, bound = args[0], args[1:]
                if target.group == 'partial':
                    target, previous, options = target.target
                    bound, kw = previous + bound, options | kw
                require(len(bound) + len(kw) <= 128)
                return Symbol('partial', target.name, (target, bound, kw))
            require(fn.name == 'reduce' and 2 <= len(args) <= 3 and not kw)
            return functools.reduce(self._callback(args[0]), self.iterate(args[1]), *args[2:])
        if fn.group == 'partial':
            target, bound, options = fn.target
            return self.apply(target, bound + args, options | kw)
        if fn.group == 'itertools':
            if fn.name == 'tee':
                require(1 <= len(args) <= 2 and not kw)
                count = args[1] if len(args) == 2 else 2
                require(type(count) is int and 0 <= count <= 32)
                return tuple(Stream(it) for it in itertools.tee(self.iterate(args[0]), count))
            return Stream(self.iterator(fn.name, args, kw))
        if fn.group in ('heapq', 'bisect'):
            return self.ordered(fn.group, fn.name, args, kw)
        if fn.group == 'unbound':
            if fn.name in _STATIC.get(fn.target, ()):
                if fn.name == 'fromkeys':
                    return method(self, {}, fn.name, args, kw)
                if fn.name == 'from_bytes':
                    require(args and type(args[0]) in (bytes, list, tuple))
                return getattr(_TYPES[fn.target], fn.name)(*args, **kw)
            require(args and type(args[0]) is _TYPES[fn.target])
            obj, args = args[0], args[1:]
        else:
            require(fn.group == 'bound')
            obj = fn.target
        self.inspect(obj)
        if type(obj) is list and fn.name == 'sort' and 'key' in kw:
            require(not args and set(kw) <= {'key', 'reverse'})
            obj.sort(**self._key(kw))
            self.value(obj)
            return None
        return method(self, obj, fn.name, args, kw)

    def collection(self, name, args, kw):
        if name == 'deque':
            require(len(args) <= 2 and set(kw) <= {'maxlen'} and (len(args) < 2 or not kw))
            limit = args[1] if len(args) == 2 else kw.get('maxlen')
            require(limit is None or type(limit) is int and 0 <= limit <= MAX_ITEMS)
            return deque(self.collect(args[0]) if args else (), maxlen=limit)
        if name == 'defaultdict':
            factory, args = (args[0], args[1:]) if args else (None, [])
            if factory is not None:
                require(type(factory) is Symbol)
                if factory.group == 'builtin':
                    require(factory.name in ('int', 'bool', 'float', 'list', 'set', 'tuple', 'dict', 'str'))
                    factory = _TYPES[factory.name]
                else:
                    require(factory.group in ('user', 'memo', 'collections'))
                    factory = self._callback(factory)
            return defaultdict(factory, self.builtin('dict', args, kw))
        require(name == 'Counter' and len(args) <= 1)
        if args and type(args[0]) not in MAPPINGS:
            args = [self.collect(args[0])]
        return Counter(*args, **kw)

    def _callback(self, fn):
        require(type(fn) is Symbol)
        def run(*args):
            return self.value(self.apply(fn, list(args), {}))
        return run

    def _key(self, kw):
        if kw.get('key') is not None:
            return {**kw, 'key': self._callback(kw['key'])}
        return kw

    def ordered(self, group, name, args, kw):
        if name in ('nsmallest', 'nlargest'):
            require(len(args) == 2 and type(args[0]) is int and args[0] <= MAX_ITEMS and set(kw) <= {'key'})
            return getattr(heapq, name)(args[0], self.iterate(args[1]), **self._key(kw))
        require(args and type(args[0]) is list)
        if group == 'bisect':
            require(set(kw) <= {'lo', 'hi', 'key'} and 2 <= len(args) <= 4)
            hi = args[3] if len(args) == 4 else kw.get('hi')
            require(hi is None or type(hi) is int and 0 <= hi <= len(args[0]))
            result = getattr(bisect, name)(*args, **self._key(kw))
        else:
            require(not kw)
            result = getattr(heapq, name)(*args)
        self.value(args[0])
        return result

    def iterator(self, name, args, kw):
        if name == 'count':
            require(len(args) <= 2 and set(kw) <= {'start', 'step'} and
                    all(type(x) in (bool, int, float) for x in (*args, *kw.values())))
            return itertools.count(*args, **kw)
        if name == 'batched':
            require(len(args) == 2 and not kw and type(args[1]) is int and 1 <= args[1] <= MAX_ITEMS)
            return itertools.batched(self.iterate(args[0]), args[1])
        if name == 'filterfalse':
            require(len(args) == 2 and not kw)
            key = None if args[0] is None else self._callback(args[0])
            return itertools.filterfalse(key, self.iterate(args[1]))
        if name == 'groupby':
            require(1 <= len(args) <= 2 and set(kw) <= {'key'} and (len(args) == 1 or not kw))
            key = args[1] if len(args) == 2 else kw.get('key')
            source = itertools.groupby(self.iterate(args[0]), self._callback(key) if key is not None else None)
            # Groups share their parent's iterator, even when stored for later.
            return ((label, Stream(group)) for label, group in source)
        if name == 'compress':
            require(len(args) == 2 and not kw)
            return itertools.compress(*(self.iterate(x) for x in args))
        if name in ('dropwhile', 'takewhile', 'starmap'):
            require(len(args) == 2 and not kw)
            source = self.iterate(args[1])
            if name == 'starmap':
                source = (self.collect(x) for x in source)
            return getattr(itertools, name)(self._callback(args[0]), source)
        if name == 'from_iterable':
            require(len(args) == 1 and not kw)
            return itertools.chain.from_iterable(self.iterate(x) for x in self.iterate(args[0]))
        if name == 'chain':
            require(not kw)
            return itertools.chain.from_iterable(self.iterate(x) for x in args)
        if name == 'zip_longest':
            require(set(kw) <= {'fillvalue'})
            return itertools.zip_longest(*(self.iterate(x) for x in args), **kw)
        if name == 'cycle':
            require(len(args) == 1 and not kw)
            return itertools.cycle(self.iterate(args[0]))
        if name == 'repeat':
            require(1 <= len(args) <= 2 and not kw and
                    (len(args) == 1 or type(args[1]) is int and args[1] <= MAX_ITEMS))
            return itertools.repeat(*args)
        if name == 'islice':
            require(2 <= len(args) <= 4 and not kw and all(x is None or type(x) is int and 0 <= x <= MAX_TEXT
                                                         for x in args[1:]))
            return itertools.islice(self.iterate(args[0]), *args[1:])
        if name == 'product':
            repeat = kw.get('repeat', 1)
            require(set(kw) <= {'repeat'} and type(repeat) is int and 0 <= repeat <= 16
                    and len(args) * repeat <= 32)
            if not repeat:
                return itertools.product()
            return itertools.product(*(self.collect(x) for x in args), repeat=repeat)
        if name in ('permutations', 'combinations', 'combinations_with_replacement'):
            require(not kw and (len(args) == 1 and name == 'permutations' or
                                len(args) == 2 and type(args[1]) is int and 0 <= args[1] <= MAX_ITEMS))
            return getattr(itertools, name)(self.collect(args[0]), *args[1:])
        if name == 'pairwise':
            require(len(args) == 1 and not kw)
            return itertools.pairwise(self.iterate(args[0]))
        require(name == 'accumulate' and 1 <= len(args) <= 2 and set(kw) <= {'initial'})
        callback = None if len(args) == 1 or args[1] is None else self._callback(args[1])
        return itertools.accumulate(self.iterate(args[0]), callback, **kw)

    def builtin(self, name, args, kw):
        if name in _SCALAR:
            if name == 'int' and args and type(args[0]) in (str, bytes):
                require(len(args[0]) <= MAX_BITS)
            if name == 'round' and (len(args) > 1 or 'ndigits' in kw):
                n = args[1] if len(args) > 1 else kw['ndigits']
                require(type(n) is int and abs(n) <= MAX_BITS)
            return _SCALAR[name](*args, **kw)
        if name == 'type':
            require(len(args) == 1 and not kw)
            if type(args[0]).__name__ in _COLLECTION_TYPES:
                return _COLLECTION_TYPES[type(args[0]).__name__]
            return _BUILTIN_TYPES[type(args[0]).__name__]
        if name == 'isinstance':
            require(len(args) == 2 and not kw)
            return isinstance(args[0], _type_spec(args[1]))
        if name in ('repr', 'ascii', 'str'):
            require(len(args) <= 1 and not kw)
            if args:
                printable(args[0])
            return {'repr': repr, 'ascii': ascii, 'str': str}[name](*args)
        if name == 'format':
            from .trace_values import field
            require(1 <= len(args) <= 2 and not kw)
            return field(*args)
        if name == 'pow':
            require(2 <= len(args) <= 3 and not kw)
            if len(args) == 3:
                require(all(type(x) is int for x in args) and abs(args[1]) <= MAX_BITS)
                return pow(*args)
            return binary(ast.Pow, *args)
        if name == 'bytes':
            if args and type(args[0]) is str:
                require(len(args) > 1 or 'encoding' in kw)
                return method(self, args[0], 'encode', args[1:], kw)
            require(len(args) <= 1 and not kw)
            if not args:
                return b''
            if type(args[0]) in (int, bool):
                require(0 <= args[0] <= MAX_TEXT)
                return bytes(args[0])
            return bytes(self.collect(args[0]))
        if name == 'dict':
            require(len(args) <= 1)
            if args and type(args[0]) not in MAPPINGS:
                args = [self.pairs(args[0])]
            return dict(*args, **kw)
        if name in ('list', 'tuple', 'set', 'frozenset'):
            require(len(args) <= 1 and not kw)
            values = self.collect(args[0], unordered=name in ('set', 'frozenset')) if args else []
            return _TYPES[name](values)
        if name == 'sorted':
            require(len(args) == 1 and set(kw) <= {'key', 'reverse'})
            return self.sort(args[0], **self._key(kw))
        if name in ('min', 'max'):
            require(args and set(kw) <= {'key', 'default'})
            if len(args) == 1:
                source = args[0]
                if type(source) in SETS:
                    ordered = self.sort(source, key=self._key(kw).get('key'))
                    args = [ordered]
                else:
                    args = [self.iterate(source)]
            return (min if name == 'min' else max)(*args, **self._key(kw))
        if name == 'sum':
            require(1 <= len(args) <= 2 and set(kw) <= {'start'} and (len(args) == 1 or not kw))
            initial = args[1] if len(args) > 1 else kw.get('start', 0)
            if type(args[0]) in SETS:
                # With floats even the final bits of a sum can depend on order.
                require(type(initial) in (int, bool) and all(type(x) in (int, bool) for x in args[0]))
                return sum(self.iterate(args[0], unordered=True), initial)
            if type(initial) in (int, float, bool):
                values = self.collect(args[0])
                require(all(type(x) in (int, float, bool) for x in values))
                return sum(values, initial)
            require(type(initial) in (list, tuple))
            for part in self.iterate(args[0]):
                initial = self.value(initial + part)
            return initial
        if name in ('any', 'all'):
            require(len(args) == 1 and not kw)
            return (any if name == 'any' else all)(self.iterate(args[0], unordered=True))
        if name == 'iter':
            require(1 <= len(args) <= 2 and not kw)
            if len(args) == 2:
                return Stream(iter(self._callback(args[0]), self.value(args[1])))
            return args[0] if type(args[0]) is Stream else Stream(self.iterate(args[0]))
        if name == 'next':
            require(1 <= len(args) <= 2 and not kw and type(args[0]) is Stream)
            return next(args[0].items, *args[1:])
        if name == 'enumerate':
            if not args and 'iterable' in kw:
                args = [kw.pop('iterable')]
            require(1 <= len(args) <= 2 and set(kw) <= {'start'})
            return Stream(enumerate(self.iterate(args[0]), *args[1:], **kw))
        if name == 'reversed':
            require(len(args) == 1 and not kw and type(args[0]) in (*SEQUENCES, *VIEWS, *MAPPINGS, deque, range))
            return Stream(reversed(args[0]))
        if name == 'zip':
            require(set(kw) <= {'strict'})
            return Stream(zip(*(self.iterate(x) for x in args), **kw))
        if name == 'map':
            require(len(args) >= 2 and not kw)
            return Stream(map(self._callback(args[0]), *(self.iterate(x) for x in args[1:])))
        if name == 'filter':
            require(len(args) == 2 and not kw)
            fn = None if args[0] is None else self._callback(args[0])
            return Stream(filter(fn, self.iterate(args[1])))
        raise Unsupported
