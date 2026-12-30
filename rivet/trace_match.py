"""Structural patterns for the bounded interpreter's built-in data types."""

from __future__ import annotations

import ast
from collections import deque

from .trace_calls import BUILTINS
from .trace_values import MAPPINGS, Unsupported, require


_SELF = {k.__name__: k for k in (bool, bytes, dict, float, frozenset, int, list, set, str, tuple)}


def _literal(node):
    """No dotted names, dynamic lookups or class attributes in data patterns."""
    if isinstance(node, ast.Constant):
        require(type(node.value) in (str, bytes, int, float, bool, type(None)))
        return node.value
    require(isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub)
            and isinstance(node.operand, ast.Constant) and type(node.operand.value) in (int, float))
    return -node.operand.value


def _shape(node):
    """Return bound names and irrefutability, rejecting invalid alternatives before dispatch."""
    if isinstance(node, ast.MatchValue):
        _literal(node.value)
        return set(), False
    if isinstance(node, ast.MatchSingleton):
        return set(), False
    if isinstance(node, (ast.MatchStar, ast.MatchAs)):
        child = getattr(node, 'pattern', None)
        names, always = _shape(child) if child else (set(), True)
        if node.name:
            require(node.name not in names)
            names.add(node.name)
        return names, always
    if isinstance(node, ast.MatchOr):
        names, always = _shape(node.patterns[0])
        for part in node.patterns[1:]:
            require(not always)
            other, always = _shape(part)
            require(other == names)
        return names, always
    names = set()
    if isinstance(node, ast.MatchMapping):
        require(len(set(map(_literal, node.keys))) == len(node.keys))
        if node.rest:
            names.add(node.rest)
    elif isinstance(node, ast.MatchSequence):
        require(sum(isinstance(n, ast.MatchStar) for n in node.patterns) <= 1)
    elif isinstance(node, ast.MatchClass):
        require(isinstance(node.cls, ast.Name) and node.cls.id in _SELF and len(node.patterns) <= 1
                and not node.kwd_patterns)
    else:
        raise Unsupported
    for part in node.patterns:
        child, _ = _shape(part)
        require(names.isdisjoint(child))
        names.update(child)
    return names, False


def captures(node):
    """A capture is a local even on paths that never enter the case."""
    for i, case in enumerate(node.cases):
        names, always = _shape(case.pattern)
        require(not always or case.guard is not None or i == len(node.cases) - 1)
        yield from names


def bind(engine, node, value, env):
    """Build a provisional binding set. A failed alternative leaves no partial writes."""
    engine.tick()
    if isinstance(node, ast.MatchSingleton):
        return {} if value is node.value else None
    if isinstance(node, ast.MatchValue):
        return {} if value == _literal(node.value) else None
    if isinstance(node, (ast.MatchAs, ast.MatchStar)):
        child = getattr(node, 'pattern', None)
        found = bind(engine, child, value, env) if child else {}
        if found is not None and node.name:
            found[node.name] = value
        return found
    if isinstance(node, ast.MatchOr):
        for part in node.patterns:
            found = bind(engine, part, value, env)
            if found is not None:
                return found
        return None
    if isinstance(node, ast.MatchClass):
        name = node.cls.id
        require(env[name] is BUILTINS[name])
        if not isinstance(value, _SELF[name]):
            return None
        return bind(engine, node.patterns[0], value, env) if node.patterns else {}
    found = {}
    if isinstance(node, ast.MatchSequence):
        # Text, bytes, views and one-shot iterators are not pattern sequences.
        if type(value) not in (list, tuple, deque, range):
            return None
        span = len(value) - len(node.patterns) + 1
        star = next((i for i, part in enumerate(node.patterns) if isinstance(part, ast.MatchStar)), None)
        if span < 0 or (star is None and span != 1):
            return None
        values = engine.collect(value)
        if star is not None:
            values[star:star + span] = [engine.value(values[star:star + span])]
    else:
        require(isinstance(node, ast.MatchMapping))
        if type(value) not in MAPPINGS:
            return None
        keys = list(map(_literal, node.keys))
        if not all(k in value for k in keys):
            return None
        values = [value[k] for k in keys]
        if node.rest:
            excluded = set(keys)
            found[node.rest] = engine.value({k: v for k, v in value.items() if k not in excluded})
    for part, item in zip(node.patterns, values, strict=True):
        child = bind(engine, part, item, env)
        if child is None:
            return None
        found.update(child)
    return found
