"""Spatially constrained connectors, seeded outlines, and edge projections."""

from itertools import combinations

from .grid_search import _STEPS, _box, _groups


def _extremes(s):
    if s.h < 3 or len(set(s.g[0])) != 1 or s.bg in s.g[0] or s.bg not in s.g[1]:
        return None
    depths = []
    for c in range(s.w):
        d = sum(row[c] == s.bg for row in s.g[1:])
        if not d or any(row[c] != s.bg for row in s.g[1 : d + 1]):
            return None
        depths.append((d, c))
    if len({d for d, _ in depths}) < 2:
        return None
    out = s.canvas()
    for mark, sign in enumerate((1, -1), 10):
        d, c = max(depths, key=lambda item: (sign * item[0], item[1]))
        for r in range(1, d + 1):
            out[r][c] = mark
    return out


def _bridge(s):
    if len(s.ink) != 2 or len(s.colors) != 2:
        return None
    (a, b), (y, z) = s.ink
    if a != y and b != z:
        return None
    dist = y - a + z - b
    if dist < 5 or dist % 2 == 0:
        return None
    out = s.canvas()
    for (r, c), sign in zip(s.ink, (1, -1)):
        dr, dc = (sign, 0) if b == z else (0, sign)
        length = dist // 2 - 1
        for k in range(length + 1):
            out[r + dr * k][c + dc * k] = s.g[r][c]
        for t in (-2, -1, 1, 2):
            i, j = r + dr * length + dc * t, c + dc * length + dr * t
            if not s.inside(i, j):
                return None
            out[i][j] = s.g[r][c]
            if abs(t) == 2:
                out[i + dr][j + dc] = s.g[r][c]
    return out


def _doglegs(s):
    if not 2 <= len(s.colors) <= s.w:
        return None
    out = s.canvas()
    for color, cells in s.colors.items():
        if len(cells) > 2 or cells[0][0] or len(cells) == 2 and cells[1][1] not in (0, s.w - 1):
            return None
        c = cells[0][1]
        y, z = cells[1] if len(cells) == 2 else (s.h - 1, c)
        for i, j in [(r, c) for r in range(y)] + [(y, j) for j in range(min(c, z), max(c, z) + 1)]:
            if out[i][j] not in (s.bg, color):
                return None
            out[i][j] = color
    return out


def _hull(s):
    if len(s.ink) != 2 or len(s.colors) != 1:
        return None
    (a, b), (y, z) = s.ink
    di, dj = abs(y - a), abs(z - b)
    sign = 1 if z > b else -1
    out = s.canvas()
    for start, step in (((a, b), 1), ((y, z), -1)):
        r, c = start
        for k in range(max(di, dj) - 1):
            r += step * (k < di)
            c += step * sign * (k < dj)
            out[r][c] = 10
    return out


def _crosslinks(s):
    if len(s.colors) != 1 or len(s.ink) % 5:
        return None
    centers = []
    for obj in s.objects(4, True):
        if len(obj) != 5:
            return None
        a, b, _y, _z = _box(obj)
        i, j = a + 1, b + 1
        if (i, j) not in obj or not all((i + dr, j + dc) in obj for dr, dc in _STEPS[:4]):
            return None
        centers.append((i, j))
    out = s.canvas()
    for (r, c), (i, j) in combinations(centers, 2):
        if abs(i - r) == abs(j - c):
            dr, dc = (1 if i > r else -1), (1 if j > c else -1)
            for d in range(1, abs(i - r)):
                if out[r + d * dr][c + d * dc] == s.bg:
                    out[r + d * dr][c + d * dc] = 10
    return out


def _tree(s):
    if len(s.colors) != 1 or len(s.ink) < 3:
        return None
    out = s.canvas()
    for vertical in (False, True):
        points = sorted((c, r) if vertical else (r, c) for r, c in s.ink)
        (a, b), (y, z) = points[0], points[-1]
        if b != z or points[1][0] == a or points[-2][0] == y:
            continue
        branch = [(i, b) for i in range(a + 1, y)]
        for r, c in points[1:-1]:
            branch.extend((r, k) for k in range(min(c, b) + 1, max(c, b)))
        for i, j in branch:
            r, c = (j, i) if vertical else (i, j)
            if out[r][c] == s.bg:
                out[r][c] = 10
        return out


def _rails(s):
    if not s.ink or len({r for r, c in s.ink}) != len(s.ink):
        return None
    markers = {r: s.g[r][c] for r, c in s.ink}
    out = s.canvas()
    for r, row in enumerate(out):
        nearest = min(markers, key=lambda i: (abs(i - r), i))
        x = markers[nearest]
        if r in markers or r in (0, s.h - 1):
            row[:] = [x] * s.w
        else:
            row[0] = row[-1] = x
    return out


def _framed(s):
    if len(s.colors) != 1:
        return None
    a, b, y, z = s.bounds
    if min(y - a, z - b) < 2:
        return None
    border = {(r, c) for r in range(a, y + 1) for c in range(b, z + 1) if r in (a, y) or c in (b, z)}
    if not border.issubset(s.ink):
        return None
    points = set(s.ink) - border
    if len(points) != 1:
        return None
    out = s.canvas()
    i, j = points.pop()
    for r in range(a + 1, y):
        for c in range(b + 1, z):
            if (r, c) != (i, j):
                out[r][c] = 10 + (max(abs(r - i), abs(c - j)) % 2 == 0)
    return out


def _halo(s):
    if len(s.colors) != 1:
        return None
    bg = [(r, c) for r in range(s.h) for c in range(s.w) if s.g[r][c] == s.bg]
    holes = set()
    for obj in _groups(s.g, bg, 4, False):
        if not any(r in (0, s.h - 1) or c in (0, s.w - 1) for r, c in obj):
            holes.update(obj)
    if not holes:
        return s.g
    out = s.canvas()
    for part in s.objects(4, False):
        if any((r + dr, c + dc) in holes for r, c in part for dr, dc in _STEPS[:4]):
            a, b, y, z = _box(part)
            for r, dr in ((a, 1), (y, -1)):
                for c, dc in ((b, 1), (z, -1)):
                    if (
                        s.g[r][c] == s.bg
                        and s.inside(r - dr, c - dc)
                        and {(r + dr, c), (r, c + dc), (r + dr, c + dc)}.issubset(part)
                        and s.g[r - dr][c - dc] == s.bg
                    ):
                        out[r - dr][c - dc] = 10
            for r, c in part:
                for dr, dc in _STEPS:
                    i, j = r + dr, c + dc
                    if s.inside(i, j) and s.g[i][j] == s.bg:
                        out[i][j] = 10 + ((i, j) in holes)
    return out


def _drift(s, color):
    if len(s.colors) != 2 or color not in s.colors:
        return None
    sources = s.colors[color]
    signals = next(cells for x, cells in s.colors.items() if x != color)
    for dr, dc in _STEPS[:4]:
        if not all(not s.inside(r - dr, c - dc) for r, c in sources):
            continue
        if not all(not s.inside(r + dc, c + dr) or not s.inside(r - dc, c - dr) for r, c in signals):
            continue
        out = s.canvas()
        commands = {(r if dr else c): (1 if (c if dr else r) == 0 else -1) for r, c in signals}
        for r, c in sources:
            while s.inside(r + dr, c + dc):
                r, c = r + dr, c + dc
                shift = commands.get(r if dr else c, 0)
                r += shift if dc else 0
                c += shift if dr else 0
                if not s.inside(r, c):
                    break
                if s.g[r][c] != s.bg:
                    return None
                out[r][c] = color
        return out


def _climb(s, color):
    if len(s.colors) != 2 or color not in s.colors or not all(r == s.h - 1 for r, c in s.colors[color]):
        return None
    out = s.canvas()
    for r, c in s.colors[color]:
        while r > 0:
            if s.g[r - 1][c] == s.bg:
                r -= 1
            elif c + 1 < s.w and s.g[r][c + 1] == s.bg:
                c += 1
            else:
                break
            out[r][c] = color
    return out


def _cannon(s):
    if len(s.colors) < 2 or 'common' not in s.color_roles:
        return None
    shell = s.color_roles['common']
    out = s.canvas()
    for x, pts in s.colors.items():
        if x == shell:
            continue
        if len(pts) != 1:
            return None
        ((r, c),) = pts
        directions = [
            (dr, dc) for dr, dc in _STEPS[:4] if s.inside(r + dr, c + dc) and s.g[r + dr][c + dc] == s.bg
        ]
        if len(directions) != 1:
            return None
        ((dr, dc),) = directions
        n = 0
        while s.inside(r + dr, c + dc):
            r, c = r + dr, c + dc
            n += 1
            if n % 2 == 0 and s.g[r][c] == s.bg:
                out[r][c] = x
        for k in range(s.w if dr else s.h):
            i, j = (r, k) if dr else (k, c)
            if s.g[i][j] != s.bg:
                return None
            out[i][j] = x if out[i][j] in (s.bg, x) else 10
    return out


def _echo(s, color):
    if len(s.colors) != 2 or len(s.colors.get(color, ())) != 1:
        return None
    obj = next(cells for x, cells in s.colors.items() if x != color)
    a, b, y, z = _box(obj)
    ((i, j),) = s.colors[color]
    if i in range(a, y + 1) and j in range(b, z + 1):
        return None
    rays = [(i - r, j - c) for r, c in obj if abs(i - r) == abs(j - c)]
    if not rays:
        return None
    dr, dc = max(rays, key=lambda p: abs(p[0]))
    out = s.canvas()
    for n in range(1, max(s.h, s.w)):
        for r, c in obj:
            u, v = r + n * dr, c + n * dc
            if s.inside(u, v) and out[u][v] == s.bg:
                out[u][v] = color
    return out


def _length_labels(s):
    """Place a learned bar-length category under a single header mark."""
    keys = [c for c, x in enumerate(s.g[0]) if x != s.bg]
    if len(keys) != 1 or len(s.ink) < 3:
        return None
    (col,) = keys
    out = s.canvas()
    for r, row in enumerate(s.g[1:], 1):
        cells = [c for c, x in enumerate(row) if x != s.bg]
        if not cells:
            continue
        if (row[col] != s.bg or len(cells) < 2 or cells[-1] - cells[0] + 1 != len(cells)
                or any(row[c] != row[cells[0]] for c in cells)):
            return None
        # Only lengths witnessed in a labeled example acquire a real color.
        out[r][col] = 10 + len(cells)
    return out


def infer_lines(engine, pairs):
    if all(sum(x != s.bg for x in s.g[0]) == 1 for s, _ in pairs):
        sizes = {sum(x != s.bg for x in row) for s, _ in pairs for row in s.g[1:]}
        if len(sizes - {0}) >= 2:
            engine.offer('label bar lengths in the marked column', 7, _length_labels,
                         recolor='marks', mask='occupancy')
    for name, fn in (
        ('connect paired marks around central gap', _bridge),
        ('connect header keys to side markers', _doglegs),
        ('extend marked rows with nearest-color edge rails', _rails),
    ):
        engine.offer(name, 7, fn)
    for name, fn in (
        ('highlight shortest and longest vertical spans', _extremes),
        ('draw both extremal shortest eight-way paths', _hull),
        ('link diagonally aligned crosses', _crosslinks),
        ('join marks to spanning axis', _tree),
        ('fill frame with periodic square rings', _framed),
        ('mark inside and outside of closed outlines', _halo),
        ('fire dashed rays and paint destination borders', _cannon),
    ):
        engine.offer(name, 7, fn, recolor='marks')
    if all(len(s.colors) == 2 for s, _ in pairs):
        for color in sorted(set.intersection(*(set(s.colors) for s, _ in pairs))):
            engine.offer(f'drift {color} away from side marks', 7, lambda s, color=color: _drift(s, color))
            engine.offer(f'climb {color} with right sidesteps', 7, lambda s, color=color: _climb(s, color))
        engine.offer('repeat shape toward adjacent marker', 7, lambda s: _echo(s, s.color_roles.get('rare')))
