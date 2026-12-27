"""Encode spatial measurements as compact charts, ordered cells, or a label."""
from collections import Counter
from functools import partial

from .grid_counts import _walks
from .grid_search import _box, _groups


def _bridge(s):
    """Return the ink joining two equal blocks, or background if disconnected."""
    if len(s.colors) != 2:
        return None
    endpoints = []
    for x, cells in s.colors.items():
        parts = list(_groups(s.g, cells, 4, False))
        if len(parts) != 2:
            continue
        sizes = {(b-t+1, r-l+1) for t, l, b, r in map(_box, parts)}
        if len(sizes) != 1:
            continue
        h, w = sizes.pop()
        if min(h, w) >= 2 and len(cells) == 2*h*w:
            endpoints.append(x)
    if len(endpoints) != 1:
        return None
    marker, = endpoints
    link, = s.colors.keys()-{marker}
    for part in s.objects(4, False):
        if sum(s.g[i][j] == marker for i, j in part) == len(s.colors[marker]):
            return [[link]]
    return [[s.bg]]


def _component_class(s):
    count = len(s.objects(4, False))
    if len(s.colors) == 1 and 1 <= count <= 9:
        return [[10+count]]


def _cavities(s):
    """Measure closed interiors even when a border varies in thickness."""
    outlines = [p for p in s.objects(4, True) if len(p) >= 8]
    if not 2 <= len(outlines) <= 16:
        return
    for part in outlines:
        t, l, b, r = _box(part)
        if min(b-t, r-l) < 2:
            continue
        wall = set(part)
        remaining = [(i, j) for i in range(t, b+1) for j in range(l, r+1) if (i, j) not in wall]
        inside = Counter()
        for area in _groups(s.g, remaining, 4, False):
            if not any(i in (t, b) or j in (l, r) for i, j in area):
                inside.update(s.g[i][j] for i, j in area)
        if inside:
            i, j = part[0]
            yield l, s.g[i][j], inside


def _interior_chart(s, size=None):
    shapes = list(_cavities(s))
    if len(shapes) < 2:
        return None
    if size:
        h, w = size
        if len({l for l, x, counts in shapes}) != len(shapes):
            return None
        out = []
        for l, x, counts in sorted(shapes):
            if counts.keys() != {s.bg}:
                return None
            n = counts[s.bg]
            if len(out)+(n+w-1)//w > h:
                return None
            out.extend([[x]*min(w, n-i) + [s.bg]*max(0, w-n+i) for i in range(0, n, w)])
        return out + [[s.bg]*w for _ in range(h-len(out))]
    marks = set().union(*(counts.keys()-{s.bg} for _, _, counts in shapes))
    if len(marks) != 1:
        return None
    mark, = marks
    values = sorted((counts[mark], x) for _, x, counts in shapes)
    w = values[-1][0]
    if not values[0][0] or w > 30 or len({n for n, _ in values}) != len(shapes):
        return None
    return [[x]*n + [s.bg]*(w-n) for n, x in values]


def _snake(s, size, values):
    h, w = size
    if len(values) > h*w or min(h, w) < 2:
        return None
    walk = next(indices for name, indices in _walks(h, w) if name == 'snake')
    out = [s.bg]*(h*w)
    for i, x in zip(walk, values):
        out[i] = x
    return [out[i:i+w] for i in range(0, h*w, w)]


def _ordered_points(s, size):
    if not s.ink or len({c for r, c in s.ink}) != len(s.ink):
        return None
    values = [s.g[r][c] for r, c in sorted(s.ink, key=lambda p: p[1])]
    return _snake(s, size, values)


def _empty_level(s, size):
    """The height between an open rim and a level surface encodes a count."""
    if len(s.colors) != 2:
        return None
    t, l, b, r = s.bounds
    wall = s.g[b][l]
    if wall == s.bg or min(b-t, r-l) < 2:
        return None
    if any(s.g[i][j] != wall for i in range(t, b+1) for j in (l, r)):
        return None
    if any(s.g[b][j] != wall for j in range(l, r+1)):
        return None
    fill, = s.colors.keys()-{wall}
    start = min(i for i, j in s.colors[fill])
    if any(s.g[i][j] != (s.bg if i < start else fill) for i in range(t, b) for j in range(l+1, r)):
        return None
    return _snake(s, size, [fill]*(start-t))


def infer_tallies(engine, pairs, dims):
    if all(h == w == 1 for h, w in dims):
        engine.offer('test for a path connecting two equal blocks', 5, _bridge)
        if all(len(s.colors) == 1 for s, _ in pairs):
            counts = Counter(len(s.objects(4, False)) for s, _ in pairs)
            if sum(n >= 2 for n in counts.values()) >= 2 and len({g[0][0] for _, g in pairs}) >= 2:
                engine.offer('classify by number of connected components', 5+len(counts),
                             _component_class, recolor='marks', mask='occupancy')
        return
    if all(h <= 16 and 1 < w <= 30 for h, w in dims):
        engine.offer('plot count of enclosed marks in ascending order', 5, _interior_chart)
    if len(set(dims)) == 1:
        h, w = size = dims[0]
        if min(h, w) > 1 and h*w <= 36:
            engine.offer(f'pack enclosed areas from left to right in {size}', 5,
                         partial(_interior_chart, size=size))
            engine.offer(f'read points from left to right into a {size} snake', 5,
                         partial(_ordered_points, size=size))
            engine.offer(f'count unfilled levels into a {size} snake', 6,
                         partial(_empty_level, size=size))
