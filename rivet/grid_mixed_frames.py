"""Transform complete or implied frames with noise, stencils and corridors."""

from collections import Counter, defaultdict
from itertools import pairwise

from .grid_search import _box


def _rim(a, b, y, z):
    return {(r, c) for r in (a, y) for c in range(b, z + 1)} | {
        (r, c) for r in range(a + 1, y) for c in (b, z)
    }


def _corners(s):
    """Identify elbow positions and inward orientations of three-cell right angles."""
    corners = {}
    for obj in s.objects(4, True):
        if len(obj) != 3:
            continue
        a, b, y, z = _box(obj)
        if y == a + 1 and z == b + 1:
            r, c = next((r, c) for r, c in obj if (a + y - r, b + z - c) not in obj)
            u, v = a + y - 2 * r, b + z - 2 * c
            corners[r, c] = (u, v, s.g[r][c])
    return corners


def _mirror_frames(s):
    """Keep only interior motifs, then reflect them across each frame's short midline."""
    if len(s.colors) != 2:
        return None
    corners = _corners(s)
    colors = [
        ink for ink in s.colors if sum(x == ink for _, _, x in corners.values()) * 3 == len(s.colors[ink])
    ]
    if len(colors) != 1:
        return None
    ink = colors[0]
    remaining = {(r, c): (u, v) for (r, c), (u, v, x) in corners.items() if x == ink}
    out = s.canvas(blank=True)
    for r, c in s.colors[ink]:
        out[r][c] = ink
    while remaining:
        a, b = min(remaining)
        if remaining[a, b] != (1, 1):
            return None
        rights = [c for (r, c), orient in remaining.items() if r == a and c > b and orient == (1, -1)]
        bases = [r for (r, c), orient in remaining.items() if c == b and r > a and orient == (-1, 1)]
        if not rights or not bases:
            return None
        y, z = min(bases), min(rights)
        if remaining.get((y, z)) != (-1, -1) or y - a == z - b:
            return None
        for p in ((a, b), (a, z), (y, b), (y, z)):
            remaining.pop(p)
        for r in range(a + 1, y):
            for c in range(b + 1, z):
                if s.g[r][c] != s.bg:
                    i, j = (r, b + z - c) if z - b > y - a else (a + y - r, c)
                    out[r][c] = out[i][j] = s.g[r][c]
    return out


def _ribbon(s):
    """A three-against-one corner vote gives the rim and the crossing band colors."""
    corners = _corners(s)
    if len(corners) != 4:
        return None
    a, b, y, z = _box(corners)
    if any(
        (r, c) not in corners or corners[r, c][:2] != (u, v)
        for r, u in ((a, 1), (y, -1))
        for c, v in ((b, 1), (z, -1))
    ):
        return None
    colors = Counter(x for u, v, x in corners.values()).most_common()
    if len(colors) != 2 or colors[0][1] != 3:
        return None
    (rim, _), (fill, _) = colors
    out = s.canvas()
    for r in range(a, y + 1):
        for c in range(b, z + 1):
            out[r][c] = rim if r in (a, y) or c in (b, z) else fill
        for columns in (range(b - 1, -1, -1), range(z + 1, s.w)):
            ink = fill
            for c in columns:
                if s.g[r][c] != s.bg:
                    ink = s.g[r][c]
                out[r][c] = ink
    for c in range(b, z + 1):
        for rows in (range(a - 1, -1, -1), range(y + 1, s.h)):
            ink = fill
            for r in rows:
                if s.g[r][c] != s.bg:
                    ink = s.g[r][c]
                out[r][c] = ink
    return out


def _outline(s):
    """A rare rectangular outline specifies the window to find in a noisy field."""
    options = []
    for ink, pixels in s.colors.items():
        a, b, y, z = _box(pixels)
        if min(y - a, z - b) < 3 or len(pixels) != 2 * (y - a + z - b) or set(pixels) != _rim(a, b, y, z):
            continue
        inner = s.g[a + 1][b + 1]
        if all(s.g[r][c] == inner for r in range(a + 1, y) for c in range(b + 1, z)):
            options.append((ink, inner, y - a, z - b))
    if len(options) != 1:
        return None
    ((ink, inner, h, w),) = options
    matches = []
    for a in range(s.h - h):
        for b in range(s.w - w):
            if all(s.g[r][c] == inner for r in range(a + 1, a + h) for c in range(b + 1, b + w)):
                matches.append((a, b, a + h, b + w))
                if len(matches) > 2:
                    return None
    if len(matches) != 2:
        return None
    out = s.canvas()
    for box in matches:
        for r, c in _rim(*box):
            out[r][c] = ink
    return out


def _corridors(s):
    """Join consecutive concentric rows and columns of rooms with inset openings."""
    if len(s.colors) != 1:
        return None
    boxes = []
    for obj in s.objects(4, True):
        a, b, y, z = _box(obj)
        if min(y - a, z - b) < 2 or len(obj) != 2 * (y - a + z - b) or set(obj) != _rim(a, b, y, z):
            return None
        boxes.append((a, b, y, z))
    if len(boxes) < 2:
        return None
    out = s.canvas()
    ink = next(iter(s.colors))
    edges = []
    for transpose in (False, True):
        groups = defaultdict(list)
        for index, (a, b, y, z) in enumerate(boxes):
            if transpose:
                a, b, y, z = b, a, z, y
            groups[a + y].append((b, z, a, y, index))
        for rooms in groups.values():
            rooms.sort()
            for (_, left, t1, b1, x), (right, _, t2, b2, y) in pairwise(rooms):
                edges.append((right - left, x, y, left, right, max(t1, t2) + 1, min(b1, b2) - 1, transpose))
    # Kruskal's algorithm. A tie on the longest edge of a cycle leaves the
    # omitted passage ambiguous, so refuse to choose it by scan order.
    group = list(range(len(boxes)))
    previous = None
    for cost, x, y, left, right, high, low, transpose in sorted(edges):
        if cost != previous:
            prior = group.copy()
            previous = cost
        if group[x] == group[y]:
            if prior[x] != prior[y]:
                return None
            continue
        group = [group[x] if i == group[y] else i for i in group]
        for r in range(high, low + 1):
            for c in range(left, right + 1):
                i, j = (c, r) if transpose else (r, c)
                out[i][j] = ink if r in (high, low) else s.bg
    return out if len(set(group)) == 1 else None


def _dot_packing(s):
    """Reconstruct a dotted border, packing the offset sample boxes along its long axis."""
    if len(s.colors) < 3:
        return None
    lattice = max(s.colors, key=lambda x: len(s.colors[x]))
    dots = set(s.colors[lattice])
    r0, c0, r1, c1 = _box(dots)
    steps = [r - r0 for r, c in dots if r > r0]
    if not steps:
        return None
    step = min(steps)
    if step < 2:
        return None
    grid = {(r, c) for r in range(r0, r1 + 1, step) for c in range(c0, c1 + 1, step)}
    missing = grid - dots
    if not missing or dots - grid:
        return None
    a, b, y, z = _box(missing)
    if y - a == z - b:
        return None
    frame = s.g[a][b]
    if (
        frame == s.bg
        or set(s.colors[frame]) != missing
        or missing
        != {p for p in grid if p[0] in (a, y) and b <= p[1] <= z or p[1] in (b, z) and a <= p[0] <= y}
    ):
        return None
    vertical = y - a > z - b
    blocks = []
    out = s.canvas()
    for ink, cells in s.colors.items():
        if ink in (frame, lattice):
            continue
        i, j, p, q = _box(cells)
        if set(cells) != {(r, c) for r in range(i, p + 1, step) for c in range(j, q + 1, step)}:
            return None
        blocks.append((i if vertical else j, p - i + 1, q - j + 1, ink))
        for r, c in cells:
            out[r][c] = s.bg
    if len({x[0] for x in blocks}) != len(blocks):
        return None
    for r in range(a, y + 1):
        for c in range(b, z + 1):
            out[r][c] = frame if r in (a, y) or c in (b, z) else s.bg
    length = sum(block[1 if vertical else 2] for block in blocks) + len(blocks) - 1
    start = ((a + y if vertical else b + z) - length + 1) // 2
    for _, h, w, ink in sorted(blocks):
        i, j = (start, (b + z + 1 - w) // 2) if vertical else ((a + y + 1 - h) // 2, start)
        if not (a < i and i + h <= y and b < j and j + w <= z):
            return None
        for r in range(i, i + h):
            for c in range(j, j + w):
                out[r][c] = ink
        start += (h if vertical else w) + 1
    return out


def infer_frames(engine, counts):
    if counts == {1}:
        engine.offer('link aligned rooms by shortest inset corridors', 8, _corridors)
    if counts == {2}:
        engine.offer('reflect motifs inside corner brackets and clear the exterior', 8, _mirror_frames)
    if min(counts) >= 2:
        engine.offer('complete the rim and extend bands through their outward marks', 8, _ribbon)
        engine.offer('outline a matching solid window in noise', 8, _outline)
        engine.offer('pack dotted samples along the axis of the dotted frame', 8, _dot_packing)
