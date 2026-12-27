"""Infer missing parts from complementary motifs, edge markers and periodic columns."""

from collections import defaultdict

from .grid_search import _STEPS, _box


def _union(s):
    """Align monochrome fragments by their upper-left bounds and pool their support."""
    if len(s.colors) < 2 or min(map(len, s.colors.values())) < 2:
        return None
    shapes = {}
    anchors = {}
    for x, cells in s.colors.items():
        a, b, y, z = _box(cells)
        if a == y or b == z:
            return None
        anchors[x] = a, b
        shapes[x] = {(r - a, c - b) for r, c in cells}
    template = set.union(*shapes.values())
    if any(len(pts) * 2 < len(template) for pts in shapes.values()):
        return None
    out = s.canvas()
    for x, (a, b) in anchors.items():
        for u, v in template:
            r, c = a + u, b + v
            if not s.inside(r, c) or out[r][c] not in (x, s.bg):
                return None
            out[r][c] = x
    return out


def _rays(s):
    """Reconstruct a fragment at the next lattice site, then repeat to the edge."""
    if len(s.colors) < 2:
        return None
    parts = sorted(s.objects(8, True), key=len, reverse=True)
    if len(parts) < 2 or len(parts[0]) == len(parts[1]):
        return None
    motif = parts[0]
    a, b, y, z = _box(motif)
    if a == y or b == z:
        return None
    original = s.g[motif[0][0]][motif[0][1]]
    remaining = set(s.ink) - set(motif)
    out = s.canvas()
    for u, v in _STEPS:
        dr, dc = u * (y - a + 2), v * (z - b + 2)
        seed = {(r + dr, c + dc) for r, c in motif} & remaining
        if not seed:
            continue
        colors = {s.g[r][c] for r, c in seed}
        if original in colors or len(colors) != 1:
            return None
        remaining -= seed
        x = colors.pop()
        n = 1
        while a + n * dr < s.h and y + n * dr >= 0 and b + n * dc < s.w and z + n * dc >= 0:
            for r, c in motif:
                i, j = r + n * dr, c + n * dc
                if s.inside(i, j):
                    if out[i][j] not in (s.bg, x):
                        return None
                    out[i][j] = x
            n += 1
    return None if remaining else out


def _cycle(s):
    """Find a single shared successor chain in all columns, skipping a mask color."""
    if len(s.colors) < 2 or s.h < len(s.colors) + 1:
        return None
    succ = {}
    for row, below in zip(s.g, s.g[1:]):
        for x, y in zip(row, below):
            if x != s.bg and y != s.bg and succ.setdefault(x, y) != y:
                return None
    starts, ends = set(s.colors) - set(succ.values()), set(s.colors) - set(succ)
    if len(starts) != 1 or len(ends) != 1:
        return None
    succ[ends.pop()] = s.bg
    succ[s.bg] = starts.pop()
    cycle = [s.bg]
    while succ[cycle[-1]] not in cycle:
        cycle.append(succ[cycle[-1]])
    if len(cycle) != len(s.colors) + 1 or succ[cycle[-1]] != s.bg:
        return None
    phase = {x: i for i, x in enumerate(cycle)}
    out = s.canvas()
    for c, col in enumerate(zip(*s.g)):
        offsets = {(phase[x] - r) % len(cycle) for r, x in enumerate(col) if x != s.bg}
        if len(offsets) != 1:
            return None
        offset = offsets.pop()
        for r in range(s.h):
            out[r][c] = cycle[(offset + r) % len(cycle)]
    return out


def _dotted_rings(s):
    if s.h != s.w or len(s.colors) < 2:
        return None
    n = s.h - 1
    rings = defaultdict(dict)
    for r, c in s.ink:
        u, v = min(r, n - r), min(c, n - c)
        d = min(u, v)
        if not max(u, v) < n / 2:
            return None
        if rings[d].setdefault((u, v), s.g[r][c]) != s.g[r][c]:
            return None
    out = s.canvas()
    for d, marks in rings.items():
        if (d, d) not in marks:
            return None
        end = n - d
        for r in (d, end):
            for c in (d, end):
                out[r][c] = marks[d, d]
        if len(marks) == 1:
            continue
        if len(marks) != 3:
            return None
        _, k = max(marks, key=lambda p: p[1])
        if k <= d or marks.get((k, d)) != marks.get((d, k)) or (end - d) % (k - d):
            return None
        for t in range(k, end, k - d):
            out[d][t] = out[end][t] = out[t][d] = out[t][end] = marks[d, k]
    return out


def _panel(s):
    """Transfer runs from the narrower panel, keeping margins to the closest side."""
    if s.h < 4 or s.w < 5:
        return None
    frame = s.g[0][0]
    if (
        s.bg == frame
        or set(s.g[0] + s.g[-1]) != {frame}
        or any(row[0] != frame or row[-1] != frame for row in s.g)
    ):
        return None
    dividers = [c for c in range(1, s.w - 1) if all(row[c] == frame for row in s.g)]
    if len(dividers) != 1:
        return None
    split = dividers[0]
    n, m = split - 1, s.w - split - 2
    if n < 3 or m <= n or any(set(row[split + 1 : -1]) != {s.bg} for row in s.g[1:-1]):
        return None
    paper = s.g[1][1]
    if paper in (frame, s.bg):
        return None
    out = s.canvas()
    for i, row in enumerate(s.g[1:-1], 1):
        j = 1
        while j <= n:
            x = row[j]
            k = j
            while k < n and row[k + 1] == x:
                k += 1
            if x != paper:
                left, right = j - 1, n - k
                start = j + (m - n if left > right else 0)
                stop = k + (m - n if right <= left else 0)
                out[i][split + start : split + stop + 1] = [x] * (stop - start + 1)
            j = k + 1
    return out


def _notches(s):
    if min(s.h, s.w) < 5 or len(s.colors) < 5:
        return None
    sides = [set(row[1:-1]) for row in (s.g[0], s.g[-1])]
    sides += [{row[c] for row in s.g[1:-1]} for c in (0, -1)]
    if any(len(colors) != 1 for colors in sides):
        return None
    labels = [next(iter(colors)) for colors in sides]
    if s.bg in labels or len(set(labels)) != 4:
        return None
    out = s.canvas()
    for part in s.objects(4, True):
        a, b, y, z = _box(part)
        if a == 0 or b == 0 or y == s.h - 1 or z == s.w - 1 or min(y - a, z - b) < 2:
            continue
        body = set(part)
        for dr, dc, label in zip((-1, 1, 0, 0), (0, 0, -1, 1), labels):
            for t in range(b + 1, z) if dr else range(a + 1, y):
                r, c = ((a if dr < 0 else y), t) if dr else (t, (b if dc < 0 else z))
                cross = [(r, c)] + [(r + u, c + v) for u, v in _STEPS[:4]]
                support = [(r - 2 * dr, c - 2 * dc), (r - dr + dc, c - dc + dr), (r - dr - dc, c - dc - dr)]
                if all(p in body for p in support) and all(out[i][j] == s.bg for i, j in cross):
                    for i, j in cross:
                        out[i][j] = label
    return out


def _corner_touch(s):
    """Mark diagonal contacts to the outer color, avoiding edge contacts."""
    if len(s.colors) != 2:
        return None
    outer = s.g[s.ink[0][0]][s.ink[0][1]]
    inner = next(x for x in s.colors if x != outer)
    a, b, y, z = _box(s.colors[outer])
    if not all(a < r < y and b < c < z for r, c in s.colors[inner]):
        return None
    out = s.canvas()
    for r, c in s.colors[outer]:
        for dr, dc in _STEPS[4:]:
            i, j = r + dr, c + dc
            if not s.inside(i, j) or s.g[i][j] != s.bg:
                continue
            if not any(s.inside(i + u, j + v) and s.g[i + u][j + v] != s.bg for u, v in _STEPS[:4]):
                out[i][j] = inner
    return out


def _mirrors(s):
    """Match each short vertical divider with a shape and one reflected color pin."""
    if len(s.colors) < 3:
        return None
    bulk = {x for x, points in s.colors.items() if len(points) > 1}
    pins = {cells[0]: x for x, cells in s.colors.items() if len(cells) == 1}
    if len(bulk) != 2 or not pins:
        return None
    shapes = {x: [] for x in bulk}
    for part in s.objects(4, True):
        r, c = part[0]
        if s.g[r][c] in bulk:
            shapes[s.g[r][c]].append(_box(part))
    walls = [
        x
        for x, boxes in shapes.items()
        if len(boxes) == len(pins) and all(a < y and b == z for a, b, y, z in boxes)
    ]
    if len(walls) != 1:
        return None
    wall = walls[0]
    source = (bulk - {wall}).pop()
    out, used = s.canvas(), set()
    for a, b, y, _ in shapes[wall]:
        keys = [
            (r, c) for r, c in pins if a <= r <= y and s.inside(r, 2 * b - c) and s.g[r][2 * b - c] == source
        ]
        if len(keys) != 1:
            return None
        ((i, j),) = keys
        x = pins.pop((i, j))
        for r, c in s.colors[source]:
            if a <= r <= y and (j - b) * (c - b) < 0 and s.inside(r, 2 * b - c):
                if out[r][2 * b - c] not in (s.bg, x) or (r, c) in used:
                    return None
                out[r][2 * b - c] = x
                used.add((r, c))
    return out if len(used) == len(s.colors[source]) else None


def _stroke_copies(s):
    """Use a full-width stroke as a template, allowing different initial run lengths."""
    if len(s.colors) != 1:
        return None
    parts = s.objects(8, False)
    if len(parts) < 2:
        return None
    out = s.canvas()
    for n, part in enumerate(parts):
        a, b, _y, z = _box(part)
        if b or n == 0 and z + 1 != s.w:
            return None
        cols = [set() for _ in range(z + 1)]
        for r, c in part:
            cols[c].add(r - a)
        span = next((c for c, col in enumerate(cols) if col != cols[0]), len(cols))
        if n == 0:
            pattern, head = cols, span
            continue
        if span < len(cols) and cols[0] != pattern[0]:
            return None
        if head == len(pattern):
            if span != len(cols):
                return None
            expected = [cols[0]] * s.w
        else:
            if span == len(cols):
                return None
            expected = [pattern[0]] * span + pattern[head:]
            if len(expected) < s.w or cols != expected[: len(cols)]:
                return None
        for c, rows in enumerate(expected[len(cols) : s.w], len(cols)):
            for r in rows:
                if not s.inside(a + r, c) or out[a + r][c] != s.bg:
                    return None
                out[a + r][c] = 10
    return out


def infer_copies(engine, pairs):
    for name, fn in (
        ('combine aligned monochrome fragments', _union),
        ('repeat motif toward neighboring fragments', _rays),
        ('repair masked columns using shared color cycle', _cycle),
        ('draw nested dotted rings from corner tokens', _dotted_rings),
        ('stretch centered runs between unequal panels', _panel),
        ('fit colored crosses to edge notches', _notches),
        ('mark diagonal contacts in the inner color', _corner_touch),
        ('mirror each shape in its marker color', _mirrors),
    ):
        engine.offer(name, 8, fn)
    if all(len(s.colors) == 1 for s, _ in pairs):
        engine.offer('complete shorter strokes with common suffix', 8, _stroke_copies, recolor='marks')
