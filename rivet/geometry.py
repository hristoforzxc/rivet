"""Inspect closed polygons in small absolute SVG line drawings."""

from collections import Counter, defaultdict
from itertools import combinations
import re

from .calculation import Calculation, checkpoint


_COORD = r'[+-]?\d{1,8}(?:\.\d{1,10})?'
_COMMAND = re.compile(r'\s*(?:([ML])\s*(' + _COORD + r')(?:\s*,\s*|\s+)(' + _COORD + r')|([Zz]))')
_EPS = 0.000025  # coordinates rounded to five decimal places


def segments(source):
    """Accept only absolute moves, lines and closepath. Do not skip unknown commands."""
    text = source.strip()
    start = prev = None
    offset = 0
    edges = []
    while offset < len(text):
        command = _COMMAND.match(text, offset)
        if not command or len(edges) >= 160:
            raise ValueError('Invalid or large line drawing')
        offset = command.end()
        if command[4]:
            if start is None:
                raise ValueError('No subpath')
            point = start
        else:
            point = complex(float(command[2]), float(command[3]))
        if command[1] == 'M':
            start = point
        elif prev is None:
            raise ValueError('Missing move')
        elif point != prev:
            if abs(point - prev) <= 4*_EPS:
                raise ValueError('Indistinct endpoints')
            edges.append((prev, point))
        prev = point
    if len(edges) < 3:
        raise ValueError('Too few lines')
    return edges


def _cross(a, b):
    return a.real*b.imag - a.imag*b.real


def _straight(a, b):
    return abs(_cross(a, b)) <= _EPS * (abs(a) + abs(b))


def _intersections(edges):
    for (a, b), (c, d) in combinations(edges, 2):
        u, v = b-a, d-c
        if _straight(u, v):
            continue
        t = _cross(c-a, v) / _cross(u, v)
        s = _cross(c-a, u) / _cross(u, v)
        if 0 < t < 1 and 0 < s < 1:
            yield a+t*u


def _graph(edges, *, endpoints_only=False):
    # Split overlapping strokes at every drawn vertex on the stroke, then remove duplicates.
    points = list(dict.fromkeys(p for edge in edges for p in edge))
    graph = defaultdict(set)
    if endpoints_only:
        indices = {point: i for i, point in enumerate(points)}
        for a, b in edges:
            i, j = indices[a], indices[b]
            graph[i].add(j)
            graph[j].add(i)
        return points, graph
    for i, point in enumerate(_intersections(edges)):
        if i % 16 == 0:
            checkpoint()
        if all(abs(p-point) > 2*_EPS for p in points):
            if len(points) >= 320:
                raise ValueError('Too many vertices')
            points.append(point)
    for a, b in edges:
        checkpoint()
        unit = (b-a) / abs(b-a)
        line = sorted((d.real, i) for i, p in enumerate(points) if
                      abs((d := (p-a) * unit.conjugate()).imag) <= _EPS and -_EPS <= d.real <= abs(b-a)+_EPS)
        for (t, i), (u, j) in zip(line, line[1:]):
            if u-t <= _EPS:
                raise ValueError('Ambiguous rounding')
            graph[i].add(j)
            graph[j].add(i)
    # Contract interior collinear vertices. Keep junctions even on long straight sides.
    for i in list(graph):
        if len(graph[i]) == 2:
            j, k = graph[i]
            if _straight(points[j]-points[i], points[k]-points[i]):
                graph[j].remove(i)
                graph[k].remove(i)
                graph[j].add(k)
                graph[k].add(j)
                del graph[i]
    return points, graph


def _contours(points, graph):
    # A cycle may use a crossing as a corner or continue straight through it.
    budget = 32000
    for first in sorted(graph):
        stack = [([first], 0)]
        while stack:
            path, turns = stack.pop()
            if budget % 32 == 0:
                checkpoint()
            budget -= 1
            if budget < 0:
                raise ValueError('Contour search limit')
            for nxt in sorted(graph[path[-1]]):
                if nxt < first or nxt in path[1:]:
                    continue
                if nxt == first:
                    if len(path) >= 3 and path[1] < path[-1]:
                        yield path
                    continue
                count = turns
                if len(path) > 1:
                    a, b = points[path[-2]], points[path[-1]]
                    count += not _straight(b-a, points[nxt]-b)
                if count <= 6:
                    if len(path) >= 96 or len(stack) >= 4096:
                        raise ValueError('Contour complexity limit')
                    stack.append((path+[nxt], count))


def _side(a, b, p):
    value = _cross(b-a, p-a)
    return 0 if abs(value) <= _EPS * abs(b-a) else (1 if value > 0 else -1)


def _simple(vertices):
    n = len(vertices)
    for i, j in combinations(range(n), 2):
        if j-i in (1, n-1):
            continue
        a, b = vertices[i-1], vertices[i]
        c, d = vertices[j-1], vertices[j]
        if _side(a,b,c)*_side(a,b,d) <= 0 and _side(c,d,a)*_side(c,d,b) <= 0:
            return False
    return True


def _shape(vertices):
    n = len(vertices)
    edges = [p-vertices[i-1] for i, p in enumerate(vertices)]
    right = [_straight(1j * edge, edges[i-1]) for i, edge in enumerate(edges)]
    lengths = list(map(abs, edges))
    equal = max(lengths)-min(lengths) <= 2*_EPS
    if n == 3:
        return 'right triangle' if any(right) else 'non-right triangle'
    if n == 4:
        if all(right):
            return 'square' if equal else 'rectangle'
        pairs = sum(_straight(edges[i], edges[i+2]) for i in (0, 1))
        return {1: 'trapezoid', 2: 'parallelogram'}.get(pairs)
    convex = len({_cross(edge, edges[i-1]) > 0 for i, edge in enumerate(edges)}) == 1
    turns = [edge/edges[i-1] for i, edge in enumerate(edges)]
    if equal and convex and all(abs(t-turns[0])*min(lengths) <= 6*_EPS for t in turns):
        return 'regular pentagon' if n == 5 else 'regular hexagon'
    if n == 5:
        return 'irregular convex pentagon' if convex else 'irregular concave pentagon'
    return None


def polygons(source, *, endpoints_only=False):
    """Count simple, undivided shapes by type. Identify corners after finding each cycle."""
    edges = segments(source)
    points, graph = _graph(edges, endpoints_only=endpoints_only)
    result = Counter()
    for path in _contours(points, graph):
        vertices = [points[i] for i in path]
        corners = [node for i, node in enumerate(path) if not _straight(
            vertices[i]-vertices[i-1], vertices[(i+1) % len(path)]-vertices[i])]
        if not 3 <= len(corners) <= 6:
            continue
        # Check for subdivisions before discarding straight-through junctions. An
        # internal edge can split a side even if its endpoint is not a corner.
        boundary = set(path)
        if any(len(graph[node] & boundary) > 2 for node in path):
            continue
        shape = [points[i] for i in corners]
        if _simple(shape) and (name := _shape(shape)):
            result[name] += 1
    return dict(sorted(result.items()))


_LABELS = {'rectangle that is not a square': 'rectangle', 'square': 'square',
           'triangle that is not a right triangle': 'non-right triangle', 'right triangle': 'right triangle',
           'parallelogram that is not a rectangle': 'parallelogram',
           'trapezoid with exactly one pair of parallel sides': 'trapezoid',
           'irregular convex pentagon': 'irregular convex pentagon',
           'irregular concave pentagon': 'irregular concave pentagon', 'regular pentagon': 'regular pentagon',
           'regular hexagon': 'regular hexagon'}


def drawing(text):
    """Translate a numbered shape legend and unordered sets of options independently."""
    if 'SVG' not in text or text.count('SVG path element:') != 1:
        return None
    source, sep, tail = text.partition('SVG path element:')[2].partition(' . ')
    if not sep or 'shapes' not in tail:
        return None
    legend = {}
    for key, line in re.findall(r'(?m)^(\d{1,3})\. ([^\n]+)$', tail):
        label = line.strip().removesuffix(' with no diagonals drawn').removesuffix(' and')
        name = _LABELS.get(label)
        if not name or key in legend or name in legend.values():
            return None
        legend[key] = name
    if not legend:
        return None
    choices, fallback = {}, None
    for label, body in re.findall(r'(?m)^\(([A-Z])\) (.+)$', tail):
        if label in choices or label == fallback:
            return None
        if body.strip() == 'none of the above':
            if fallback is not None:
                return None
            fallback = label
            continue
        keys = re.split(r', (?:and )?| and ', body.strip().removeprefix('only '))
        if len(keys) != len(set(keys)) or not set(keys) <= legend.keys():
            return None
        choices[label] = set(keys)

    def resolve(endpoints_only):
        counts = polygons(source, endpoints_only=endpoints_only)
        found = {key for key, name in legend.items() if name in counts}
        matches = ['(' + label + ')' for label, keys in choices.items() if keys == found]
        return counts, sorted(found, key=int), matches

    separate_only = re.search(r'\b(?:join only (?:at )?(?:shared )?endpoints|ignore (?:line )?crossings)\b', text, re.I)
    join_all = re.search(r'\b(?:treat|count) (?:all )?(?:line )?crossings as (?:junctions|vertices)\b', text, re.I)
    if ((separate_only and join_all) or
            re.search(r"\b(?:never|not|don't|cannot|may|might|could) (?:join|treat|count|ignore)\b", text, re.I)):
        return None
    counts, labels, matches = resolve(bool(separate_only))
    facts = {'counts': counts, 'matched_labels': labels,
             'junctions': 'shared endpoints only' if separate_only else 'endpoints and crossings'}
    # In wire diagrams and layered artwork a line crossing need not be a join. If
    # the face interpretation has no matching option, report this ambiguity.
    if not matches and choices and not (separate_only or join_all):
        _, separate, alternatives = resolve(True)
        if labels != separate:
            facts['joining_only_shared_endpoints'] = {'matched_labels': separate, 'options': alternatives}
            # In a closed choice list without a catch-all, the options can
            # disambiguate two conventions, but cannot prove which one was meant.
            if (not fallback and len(alternatives) == 1 and
                    not re.search(r'\b(?:junctions?|crossings?|intersections?|endpoints?|vertices)\b', text, re.I)):
                facts.update(inductive_prediction=alternatives[0],
                             assumption='One listed option is correct. Only joining shared endpoints matches a choice.')
        if fallback and not alternatives:
            matches = ['(' + fallback + ')']
    elif not matches and choices and fallback:
        matches = ['(' + fallback + ')']
    return Calculation('undivided closed SVG polygons', facts, matches[0] if len(matches) == 1 else None)
