"""Directional drawing and object movement inferred from marked endpoints."""

from collections import Counter

from .grid_search import _STEPS, _box


def _snake(s):
    """Grow a simple chain toward its dot and recolor an equal length of tail."""
    objects = s.objects(4, True)
    dots = {obj[0] for obj in objects if len(obj) == 1}
    if not dots or 2 * len(dots) != len(objects):
        return None
    out = s.canvas()
    used = set()
    for obj in objects:
        if len(obj) == 1:
            continue
        points = set(obj)
        adjacent = {
            (r, c): [(r + u, c + v) for u, v in _STEPS[:4] if (r + u, c + v) in points] for r, c in obj
        }
        tips = [p for p, n in adjacent.items() if len(n) == 1]
        if len(tips) != 2 or any(len(n) > 2 for n in adjacent.values()):
            return None
        moves = []
        for r, c in tips:
            ((i, j),) = adjacent[r, c]
            u, v = r - i, c - j
            i, j = r + u, c + v
            trail = []
            while s.inside(i, j) and s.g[i][j] == s.bg:
                trail.append((i, j))
                i, j = i + u, j + v
            if (i, j) in dots and 0 < len(trail) <= len(points):
                moves.append(((r, c), (i, j), trail))
        if len(moves) != 1:
            return None
        ((tip, dot, trail),) = moves
        if dot in used:
            return None
        used.add(dot)
        tips.remove(tip)
        tail = tips.pop()
        last = None
        for r, c in trail:
            if out[r][c] != s.bg:
                return None
            out[r][c] = s.g[tip[0]][tip[1]]
            out[tail[0]][tail[1]] = s.g[dot[0]][dot[1]]
            last, tail = tail, next((p for p in adjacent[tail] if p != last), None)
    return out


def _repeat(s):
    """Each strip at the edge requests a row or column of matching hollow tiles."""
    if len(s.colors) != 2:
        return None
    frames = []
    strips = []
    out = s.canvas()
    for obj in s.objects(4, True):
        a, b, y, z = _box(obj)
        if a == y and a in (0, s.h - 1) and z > b:
            strips.append((1, b, z, -1 if not a else 1))
        elif b == z and b in (0, s.w - 1) and y > a:
            strips.append((0, a, y, -1 if not b else 1))
        elif (
            min(y - a, z - b) >= 2
            and len(obj) == 2 * (y - a + z - b)
            and all(r in (a, y) or c in (b, z) for r, c in obj)
        ):
            frames.append(((a, b, y, z), obj))
            continue
        else:
            return None
        for r, c in obj:
            out[r][c] = s.bg
    if not strips or not frames:
        return None
    for axis, start, end, sign in strips:
        matches = [(box, obj) for box, obj in frames if box[axis::2] == (start, end)]
        if len(matches) != 1:
            return None
        (((a, b, y, z), obj),) = matches
        u, v = (sign * (y - a + 1), 0) if axis else (0, sign * (z - b + 1))
        i, j = u, v
        while a + i < s.h and y + i >= 0 and b + j < s.w and z + j >= 0:
            for r, c in obj:
                if s.inside(r + i, c + j):
                    if out[r + i][c + j] not in (s.bg, s.g[r][c]):
                        return None
                    out[r + i][c + j] = s.g[r][c]
            i, j = i + u, j + v
    return out


def _beads(s):
    """Repeat odd square motifs until a center lands on its matching solid panel."""
    tiles = []
    panels = {}
    for obj in s.objects(4, False):
        a, b, y, z = _box(obj)
        if len(obj) != (y - a + 1) * (z - b + 1):
            return None
        palette = Counter(s.g[r][c] for r, c in obj)
        if len(palette) == 1:
            panels.setdefault(s.g[a][b], set()).update(obj)
            continue
        i, j = (a + y) // 2, (b + z) // 2
        if len(palette) != 2 or y - a != z - b or (y - a) % 2 or palette[s.g[i][j]] != 1:
            return None
        tiles.append((i, j, y - a + 1, obj))
    if not tiles or not panels:
        return None
    out = s.canvas()
    for i, j, size, obj in tiles:
        goals = panels.get(s.g[i][j], set())
        moves = []
        for u, v in _STEPS[:4]:
            for k in range(size, max(s.h, s.w), size):
                r, c = i + k * u, j + k * v
                if not s.inside(r, c):
                    break
                if (r, c) in goals:
                    moves.append((u, v, k))
                    break
                if s.g[r][c] != s.bg:
                    break
        if len(moves) != 1:
            return None
        ((u, v, distance),) = moves
        for k in range(size, distance + 1, size):
            for r, c in obj:
                x, y = r + k * u, c + k * v
                if not s.inside(x, y) or (out[x][y] != s.bg and (x, y) not in goals):
                    return None
                out[x][y] = s.g[r][c]
    return out


def _pointer_box(obj):
    """Find a rectangular body followed by a thin, straight projection between the corners."""
    a, b, y, z = _box(obj)
    results = []
    for axis in (0, 1):
        heights = Counter(p[axis] for p in obj)
        left, right, top, bottom = (a, y, b, z) if not axis else (b, z, a, y)
        if bottom - top < 2:
            continue
        for side, sign in ((left, 1), (right, -1)):
            edge = side
            while heights[edge] == 1:
                edge += sign
            gap = abs(side - edge)
            if (
                gap == 0
                or right - left - gap < 1
                or len(obj) != (right - left - gap + 1) * (bottom - top + 1) + gap
            ):
                continue
            tail = {p[1 - axis] for p in obj if (p[axis] - edge) * sign < 0}
            if len(tail) != 1 or not top < next(iter(tail)) < bottom:
                continue
            u, v = (-gap * sign, 0) if not axis else (0, -gap * sign)
            results.append((u, v))
    return results


def _push(s):
    """Translate pointer-bearing blocks and reveal the stationary rectangles behind them."""
    movable = []
    fixed = []
    covered = set()
    for obj in s.objects(4, True):
        a, b, y, z = _box(obj)
        if min(y - a, z - b) < 1:
            return None
        color = s.g[obj[0][0]][obj[0][1]]
        moves = _pointer_box(obj)
        if len(moves) > 1:
            return None
        if moves:
            u, v = moves[0]
            movable.append((a + max(0, u), b + max(0, v), y + min(0, u), z + min(0, v), color))
            covered.update(obj)
        else:
            fixed.append((a, b, y, z, color))
    if not movable:
        return None
    out = s.canvas(blank=True)
    for layer in (fixed, movable):
        occupied = set()
        for a, b, y, z, color in layer:
            for r in range(a, y + 1):
                for c in range(b, z + 1):
                    if (r, c) in occupied or (
                        layer is fixed and s.g[r][c] != color and (r, c) not in covered
                    ):
                        return None
                    out[r][c] = color
                    occupied.add((r, c))
    return out


def _stencil(s):
    """Stamp the nonrectangular example at panel seeds and extend the long arms."""
    sample = None
    panels = []
    for obj in s.objects(4, False):
        a, b, y, z = _box(obj)
        if min(y - a, z - b) < 2:
            return None
        if len(obj) == (y - a + 1) * (z - b + 1):
            panels.append((a, b, y, z, obj))
        elif sample is None and (y - a) % 2 == (z - b) % 2 == 0:
            i, j = (a + y) // 2, (b + z) // 2
            if (i, j) not in obj:
                return None
            sample = {(r - i, c - j): s.g[r][c] for r, c in obj}
            radius = max(y - a, z - b) // 2
        else:
            return None
    if not sample or not panels:
        return None
    marker = sample[0, 0]
    arms = []
    for u, v in _STEPS[:4]:
        ink = sample.get((u, v))
        if ink is not None and all(sample.get((k * u, k * v)) == ink for k in range(1, radius + 1)):
            arms.append((u, v, ink))
    if not arms:
        return None
    out = s.canvas(blank=True)
    for a, b, y, z, obj in panels:
        seeds = [(r, c) for r, c in obj if s.g[r][c] == marker]
        if not seeds or len({s.g[r][c] for r, c in obj}) != 2:
            return None
        for r, c in obj:
            out[r][c] = s.g[r][c]
        for r, c in seeds:
            for u, v, ink in arms:
                i, j = r + u, c + v
                while a <= i <= y and b <= j <= z:
                    out[i][j] = ink
                    i, j = i + u, j + v
        for r, c in seeds:
            for (u, v), ink in sample.items():
                if a <= r + u <= y and b <= c + v <= z:
                    out[r + u][c + v] = ink
    return out


def infer_motion(engine, counts):
    if min(counts) < 2:
        return
    if counts == {2}:
        engine.offer('repeat hollow tiles toward aligned edge strips', 8, _repeat)
    engine.offer('grow paths to their dots and tint the opposite ends', 8, _snake)
    engine.offer('repeat square beads until their centers reach like colors', 8, _beads)
    engine.offer('move rectangular bodies by their pointer lengths', 8, _push)
    engine.offer('copy a stencil into panels and extend its longest arms', 8, _stencil)
