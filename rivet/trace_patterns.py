"""A small grammar for matching tokens in the return-value tracer.

Only single characters or character classes can repeat. A pattern has at
most one variable-width atom. Captures cannot be quantified or alternated.
The caller gets strings and offsets, never a Python match or pattern handle.
"""

from __future__ import annotations

import re

from .trace_calls import Symbol
from .trace_values import MAX_TEXT, Unsupported, require


_ATOM = re.compile(r'\\[wWsSdDbBAZtnrfv.(){}\[\]*?+^$|\\ -]|'
                   r'\[\^?(?:\\[wWsSdDtnrfv\[\]\\^-]|[^\[\]\\])+\]|[^{}()\[\]\\*+?|]')
_QUANTIFIER = re.compile(r'(?:[*+?]|\{([0-9]{1,2})(?:,([0-9]{0,2}))?\})\??')
_REPLACEMENT = re.compile(r'(?:[^\\]|\\[1-8tnrfv\\])*')


def _read(pattern):
    require(type(pattern) is str and len(pattern) <= 128)
    pos = groups = depth = varying = width = 0
    while pos < len(pattern):
        current = pattern[pos]
        if current in '()|':
            if current == '(':
                groups += 1
                depth += 1
                require(groups <= 8 and depth <= 4)
            elif current == ')':
                depth -= 1
                require(depth >= 0)
            else:
                require(depth == 0)
            pos += 1
            continue
        token = _ATOM.match(pattern, pos)
        require(token)
        pos = token.end()
        repeat = _QUANTIFIER.match(pattern, pos)
        if repeat:
            low, high = repeat.groups()
            varying += low is None or high is not None and low != high
            require(varying <= 1 and int(low or 0) <= 32 and int(high or 0) <= 32)
            width += max(int(low or 0), int(high or 0), 1)
            pos = repeat.end()
        else:
            width += 1
    require(depth == 0 and width <= 128)
    try:
        return re.compile(pattern), bool(varying), width
    except re.error as err:
        raise Unsupported from err


def _match(budget, result):
    if result is None:
        return None
    texts = (result.group(), *result.groups())
    spans = tuple(result.span(i) for i in range(len(texts)))
    return Symbol('match', 'groups', budget.value((texts, spans)))


def capture(name, data, args, kw):
    texts, spans = data
    if name == 'groups':
        require(not kw and len(args) <= 1)
        return tuple(args[0] if args and part is None else part for part in texts[1:])
    indices = args or [0]
    require(not kw and all(type(i) is int and i >= 0 for i in indices))
    if name == 'group':
        parts = tuple(texts[i] for i in indices)
        return parts[0] if len(parts) == 1 else parts
    require(name in ('span', 'start', 'end') and len(indices) == 1)
    pair = spans[indices[0]]
    return pair if name == 'span' else pair[name == 'end']


def apply(budget, fn, args, kw):
    name = fn.name
    if fn.group == 'capture':
        return capture(name, fn.target, args, kw)
    if name == 'escape':
        require(len(args) == 1 and not kw and type(args[0]) is str)
        return re.escape(args[0])
    if fn.group == 'pattern_method':
        pattern = fn.target
    else:
        require(args)
        pattern, args = args[0], args[1:]
        if type(pattern) is Symbol:
            require(pattern.group == 'pattern')
            pattern = pattern.target
    compiled, varying, width = _read(pattern)
    if name == 'compile':
        require(not args and not kw)
        return Symbol('pattern', 'compile', pattern)
    if name in ('sub', 'subn'):
        require(args and type(args[0]) is str and _REPLACEMENT.fullmatch(args[0]))
        replacement, args = args[0], args[1:]
    require(args and type(args[0]) is str and len(args[0]) <= 1024)
    source, rest = args[0], args[1:]
    # Include failed searches at every starting position. Restrict repeated
    # scans even when the result is empty and allocates almost no storage.
    size = 1 + len(source)
    budget.consume(size * (1 + width + (size if varying else 0)))
    if name in ('split', 'sub', 'subn'):
        option = 'maxsplit' if name == 'split' else 'count'
        require(len(rest) <= 1 and set(kw) <= {option} and not (rest and kw))
        limit = rest[0] if rest else kw.get(option, 0)
        require(type(limit) is int and 0 <= limit <= MAX_TEXT)
        if name == 'split':
            return compiled.split(source, limit)
        # Before allocating, bound literal insertions by the number of matches.
        # Each captured substring can cover at most the full input in total.
        insertions = min(limit or size, size)
        if len(replacement) * insertions > MAX_TEXT:
            insertions = min(insertions, sum(1 for _ in compiled.finditer(source)))
        require(len(replacement) * insertions <= MAX_TEXT and replacement.count('\\') <= 16)
        try:
            value, changed = compiled.subn(replacement, source, limit)
        except re.error as err:
            raise Unsupported from err
        return value if name == 'sub' else (value, changed)
    require(not rest and not kw)
    if name == 'findall':
        return compiled.findall(source)
    require(name in ('search', 'match', 'fullmatch'))
    return _match(budget, getattr(compiled, name)(source))
