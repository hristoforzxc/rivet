"""Recover missing tiles from repeated shapes, color keys, and local constraints."""

from collections import Counter

from .grid_search import _STEPS, _box


def _corner_sets(s):
    if min(s.h, s.w) < 5 or s.h % 2 == 0 or s.w % 2 == 0:
        return None
    h, w = s.h // 2, s.w // 2
    if len(s.colors) > h * w or any(r == h or c == w for r, c in s.ink):
        return None
    target, quadrants = Counter(), []
    for i in (0, h + 1):
        for j in (0, w + 1):
            cells = [(r, c) for r in range(i, i + h) for c in range(j, j + w)]
            holes = [(r, c) for r, c in cells if s.g[r][c] == s.bg]
            if len(holes) != 1:
                return None
            counts = Counter(s.g[r][c] for r, c in cells if s.g[r][c] != s.bg)
            target |= counts
            quadrants.append((holes[0], counts))
    if sum(target.values()) != h * w:
        return None
    out = s.canvas()
    for (r, c), counts in quadrants:
        out[r][c] = next(iter(target - counts))
    return out


def _empty_squares(s):
    if len(s.colors) != 1:
        return None
    sizes = [[0] * (s.w + 1) for _ in range(s.h + 1)]
    cells = []
    for r in reversed(range(s.h)):
        for c in reversed(range(s.w)):
            if s.g[r][c] == s.bg:
                n = 1 + min(sizes[r + 1][c], sizes[r][c + 1], sizes[r + 1][c + 1])
                sizes[r][c] = n
                if n >= 2:
                    cells.append((-n, r, c))
    out = s.canvas()
    for neg, r, c in sorted(cells):
        n = -neg
        if all(out[i][j] == s.bg for i in range(r, r + n) for j in range(c, c + n)):
            for i in range(r, r + n):
                out[i][c : c + n] = [10] * n
    return out


def _reflect_rare(s, guide):
    if len(s.colors) < 3 or guide not in s.colors:
        return None
    line = set(s.colors[guide])
    a, b, y, z = _box(line)
    if a == y and len(line) == s.w:
        reflect = lambda r, c: (2 * a - r, c)
    elif b == z and len(line) == s.h:
        reflect = lambda r, c: (r, 2 * b - c)
    elif len(line) == s.h == s.w and all(r + c == s.h - 1 for r, c in line):
        reflect = lambda r, c: (s.h - 1 - c, s.w - 1 - r)
    elif len(line) == s.h == s.w and all(r == c for r, c in line):
        reflect = lambda r, c: (c, r)
    else:
        return None
    counts = sorted((len(pts), x) for x, pts in s.colors.items() if x != guide)
    if counts[0][0] == counts[1][0]:
        return None
    x = counts[0][1]
    out = s.canvas()
    for r, c in s.colors[x]:
        i, j = reflect(r, c)
        if not s.inside(i, j) or out[i][j] != s.bg:
            return None
        out[i][j] = x
    return out


def _dotted_frame(s):
    if len(s.ink) != 4 or len(s.colors) != 2:
        return None
    a, b, y, z = s.bounds
    if y - a < 4 or z - b < 4 or set(s.ink) != {(a, b), (a, z), (y, b), (y, z)}:
        return None
    out = s.canvas()
    for r, c in s.ink:
        if s.g[r][c] != s.g[a + y - r][b + z - c]:
            return None
        for dr, dc in _STEPS:
            if s.inside(r + dr, c + dc):
                out[r + dr][c + dc] = s.g[r][b + z - c]
    for i in range(a + 2, y - 1):
        if min(i - a, y - i) % 2 == 0:
            out[i][b] = out[i][z] = 10
    for j in range(b + 2, z - 1):
        if min(j - b, z - j) % 2 == 0:
            out[a][j] = out[y][j] = 10
    return out


def _fans(s):
    if len(s.colors) < 2:
        return None
    out = s.canvas()
    for x, pts in s.colors.items():
        a, b, y, z = _box(pts)
        n = y - a + 1
        if b == z or len(pts) != 2 * n or any(c not in (b, z) for r, c in pts):
            return None
        for r in range(s.h):
            d = max(a - r, r - y, 0)
            if d > 0:
                delta = (d + n - 1) // n
                for c in (b - delta, z + delta):
                    if s.inside(r, c):
                        out[r][c] = x if out[r][c] == s.bg else 10
    return out


def _forks(s):
    if len(s.colors) != 2 or 'rare' not in s.color_roles:
        return None
    pin, fill = s.color_roles['rare'], s.color_roles['common']
    out = s.canvas()
    for part in s.objects(4, False):
        a, b, y, z = _box(part)
        markers = [(r, c) for r, c in part if s.g[r][c] == pin]
        if len(part) != (y - a + 1) * (z - b + 1) or len(markers) != 1:
            return None
        ((i, j),) = markers
        dr, dc = (i == y) - (i == a), (j == z) - (j == b)
        if abs(dr) + abs(dc) != 1:
            return None
        radius = y - a if dr else z - b
        while s.inside(i + dr, j + dc):
            i, j = i + dr, j + dc
            for k in range(-radius, radius + 1):
                r, c = i + dc * k, j + dr * k
                if s.inside(r, c) and out[r][c] == s.bg:
                    out[r][c] = pin if k == 0 else fill
    return out


def _flip_handles(s):
    if len(s.colors) != 1:
        return None
    out = s.canvas()
    for part in s.objects(4, False):
        a, b, y, z = _box(part)
        ends = [
            (r, c)
            for r, c in part
            if sum(s.inside(r + dr, c + dc) and s.g[r + dr][c + dc] != s.bg for dr, dc in _STEPS[:4]) == 1
        ]
        if len(ends) != 1:
            return None
        ((i, j),) = ends
        dr, dc = (i == y) - (i == a), (j == z) - (j == b)
        if abs(dr) + abs(dc) != 1:
            return None
        for r, c in part:
            u = 2 * (a - 1 if dr > 0 else y + 1) - r if dr else r
            v = 2 * (b - 1 if dc > 0 else z + 1) - c if dc else c
            if s.inside(u, v) and out[u][v] == s.bg:
                out[u][v] = 10 + bool(dr)
    return out


def _boards(s):
    if 'common' not in s.color_roles or len(s.colors) < 2:
        return None
    frame = s.color_roles['common']
    key, panels = {}, []
    for part in s.objects(4, True):
        if s.g[part[0][0]][part[0][1]] != frame:
            continue
        a, b, y, z = _box(part)
        if min(y - a, z - b) < 4:
            return None
        rows = [r for r in range(a, y + 1) if all(s.g[r][c] == frame for c in range(b, z + 1))]
        cols = [c for c in range(b, z + 1) if all(s.g[r][c] == frame for r in range(a, y + 1))]
        if len(rows) != 3 or len(cols) != 3 or (a, b, y, z) != (rows[0], cols[0], rows[-1], cols[-1]):
            return None
        for i in range(2):
            for j in range(2):
                cells = [
                    (r, c) for r in range(rows[i] + 1, rows[i + 1]) for c in range(cols[j] + 1, cols[j + 1])
                ]
                colors = {s.g[r][c] for r, c in cells}
                if len(colors) != 1:
                    return None
                x = colors.pop()
                if x != s.bg and key.setdefault((i, j), x) != x:
                    return None
                panels.append((i, j, cells))
    if len(key) != 4 or len(panels) < 8:
        return None
    out = s.canvas()
    for i, j, cells in panels:
        for r, c in cells:
            out[r][c] = key[i, j]
    return out


def _repeat(s, period):
    if len(s.colors) != 1:
        return None
    a, b, y, z = s.bounds
    if min(y - a, z - b) < 1 or z + 2 >= s.w:
        return None
    out = s.canvas()
    for n, j in enumerate(range(b, s.w, z - b + 2), 1):
        drop = n % period == 0
        for i in range(a, s.h if drop else a + 1, y - a + 2):
            for r, c in s.ink:
                if s.inside(i + r - a, j + c - b):
                    out[i + r - a][j + c - b] = 10 if drop else s.g[r][c]
    return out


def _ticks(s):
    if len(s.colors) != 2 or 'rare' not in s.color_roles:
        return None
    key = s.color_roles['rare']
    obj = s.colors[s.color_roles['common']]
    fixed = s.colors[key]
    a, b, y, z = _box(fixed)
    if len(fixed) < 2 or a != y and b != z:
        return None
    rows = [r for r, c in obj] if a == y else [c for r, c in obj]
    center = a if a == y else b
    lower = [x for x in rows if x > center]
    upper = [x for x in rows if x < center]
    bases = [xs[0] for xs in (lower, upper) if len(set(xs)) == 1 and len(xs) == len(fixed)]
    if len(bases) != 1:
        return None
    mirror = center + bases[0]
    if not all((mirror - r, c) in obj if a == y else (r, mirror - c) in obj for r, c in fixed):
        return None
    out = s.canvas()
    for r, c in obj:
        i, j = (mirror - r, c) if a == y else (r, mirror - c)
        if not s.inside(i, j) or out[i][j] not in (s.bg, key):
            return None
        out[i][j] = key
    return out


def _partition_boxes(s):
    if len(s.colors) < 2 or 'common' not in s.color_roles:
        return None
    wall = s.color_roles['common']
    rows = [i for i, row in enumerate(s.g) if wall not in row]
    cols = [j for j, col in enumerate(zip(*s.g)) if wall not in col]
    if min(len(rows), len(cols)) < 2:
        return None
    out = s.canvas()
    for color, cells in s.colors.items():
        if color == wall:
            continue
        if len(cells) < 2:
            return None
        a, b, y, z = _box(cells)
        a = max((r for r in rows if r <= a), default=-1)
        b = max((c for c in cols if c <= b), default=-1)
        y = min((r for r in rows if r >= y), default=s.h)
        z = min((c for c in cols if c >= z), default=s.w)
        if not s.inside(a, b) or not s.inside(y, z):
            return None
        for i in range(a, y + 1):
            for j in range(b, z + 1):
                if out[i][j] == s.bg and (i in (a, y) or j in (b, z) or i not in rows and j not in cols):
                    out[i][j] = color
    return out


def _keyed_shapes(s):
    palette = {}
    for part in s.objects(4, False):
        a, b, y, z = _box(part)
        if b or z != 1 or len(part) != 2 * (y - a + 1):
            continue
        x, t = s.g[a][:2]
        if x == t or not all(s.g[r][:2] == [x, t] for r in range(a, y + 1)):
            return None
        palette[x] = t
    if not palette:
        return None
    out = s.canvas()
    for part in s.objects(8, True):
        a, b, y, z = _box(part)
        x = s.g[part[0][0]][part[0][1]]
        if x not in palette or b == 0:
            continue
        exterior = {(a - 1, b - 1)}
        queue = list(exterior)
        for r, c in queue:
            for dr, dc in _STEPS[:4]:
                i, j = r + dr, c + dc
                if (
                    a - 1 <= i <= y + 1
                    and b - 1 <= j <= z + 1
                    and (i, j) not in exterior
                    and (not s.inside(i, j) or s.g[i][j] == s.bg)
                ):
                    queue.append((i, j))
                    exterior.add((i, j))
        for i, j in exterior:
            if s.inside(i, j) and s.g[i][j] == s.bg:
                out[i][j] = palette[x]
    return out


def _legend(s, vertical):
    points = [(r, c) if vertical else (c, r) for r, c in s.ink]
    if len(points) < 5:
        return None
    key = min(c for r, c in points)
    pins = sorted(r for r, c in points if c == key)
    obj = [(r, c) for r, c in points if c != key]
    if len(pins) < 2 or len(obj) < 3:
        return None

    def get(r, c):
        return s.g[r][c] if vertical else s.g[c][r]

    colors = {get(r, c) for r, c in obj}
    if len(colors) != 1:
        return None
    x = colors.pop()
    if get(pins[0], key) != x:
        pins.reverse()
    if get(pins[0], key) != x:
        return None
    n = max(r for r, c in obj) - min(r for r, c in obj)
    out = s.canvas()
    for k, pin in enumerate(pins[1:], 1):
        step = pin - pins[0] + k * n * (1 if pins[0] < pins[-1] else -1)
        for r, c in obj:
            i, j = (r + step, c) if vertical else (c, r + step)
            if not s.inside(i, j) or out[i][j] != s.bg:
                return None
            out[i][j] = get(pin, key)
    return out


def infer_tiles(engine, pairs):
    for label, fn in (
        ('complete corner tiles with missing palette entries', _corner_sets),
        ('extend marked rectangles into centered stripes', _forks),
        ('transfer quadrant colors across divided frames', _boards),
        ('reflect motif between matching tick rows', _ticks),
        ('fill cells between paired grid markers', _partition_boxes),
        ('shade around shapes using left-hand swatches', _keyed_shapes),
    ):
        engine.offer(label, 7, fn)
    for label, fn in (
        ('pack empty square patches largest first', _empty_squares),
        ('opposite corner colors with dotted perimeter', _dotted_frame),
        ('reflect handled boxes away from their handles', _flip_handles),
    ):
        engine.offer(label, 7, fn, recolor='marks')
    if all(len(s.colors) == 1 for s, _ in pairs):
        for period in (2, 3, 4):
            engine.offer(
                f'repeat motif and cascade every {period} copies',
                7,
                lambda s, period=period: _repeat(s, period),
                recolor='marks',
            )
    if all(len(s.colors) >= 2 for s, _ in pairs):
        engine.offer(
            'repeat shape at relative legend intervals', 7, lambda s: _legend(s, True) or _legend(s, False)
        )
        for color in sorted(set.intersection(*(set(s.colors) for s, _ in pairs))):
            engine.offer(
                f'reflect least frequent color across divider {color}',
                7,
                lambda s, color=color: _reflect_rare(s, color),
            )
