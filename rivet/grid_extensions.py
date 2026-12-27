"""Learn additions that extend a stroke, a marked sequence, or an outline."""

from collections import Counter
from itertools import pairwise, product

from .grid_search import _box, _groups


def _shortest(s):
    lines = []
    for r, row in enumerate(s.g):
        cols = [c for c, x in enumerate(row) if x != s.bg]
        if cols:
            if len(cols) != 2 or row[cols[0]] != row[cols[1]]:
                return None
            lines.append((cols[1] - cols[0], r, *cols))
    if len(lines) < 2:
        return None
    size = min(lines)[0]
    out = s.canvas()
    for length, r, a, b in lines:
        if length == size:
            out[r][a:b] = [out[r][a]] * length
    return out


def _flare(s):
    if s.h < 3 or len(s.colors) != 2 or s.bounds[0] != s.h - 2 or s.bg in s.g[-1]:
        return None
    outer = s.g[-1][0]
    core = [i for i, x in enumerate(s.g[-1]) if x != outer]
    if not core or core[-1] == s.w - 1 or core[-1] - core[0] + 1 != len(core):
        return None
    if any(x != (outer if c in core else s.bg) for c, x in enumerate(s.g[-2])):
        return None
    out = s.canvas()
    for d in range(1, s.h - 1):
        for c in (core[0] - d, core[-1] + d):
            if 0 <= c < s.w:
                out[-2 - d][c] = out[-1][core[0]]
    return out


def _summary(s):
    if s.w % 2 == 0 or s.w == 1 or not s.bounds:
        return None
    r = s.bounds[2]
    if not 0 < r < s.h - 1 or len(set(s.g[r])) != 1 or s.g[r][0] == s.bg:
        return None
    counts = Counter(x for row in s.g[:r] for x in row if x != s.bg).most_common()
    if not counts or len(counts) > 1 and counts[0][1] == counts[1][1]:
        return None
    out = s.canvas()
    out[-1][s.w // 2] = counts[0][0]
    return out


def _prefix(s):
    if not s.ink or s.g[0][0] == s.bg or s.bounds[2] >= s.h - 1:
        return None
    n = sum(row[0] != s.bg for row in s.g)
    if any(row[0] != s.g[0][0] for row in s.g[:n]):
        return None
    start = s.bounds[2] + 1
    if any(all(x == s.bg for x in row[1:]) for row in s.g[:start]):
        return None
    out = s.canvas()
    for i in range(start, s.h):
        out[i][1:] = s.g[(i - start) % n][1:]
    return out


def _pointer(s):
    if s.h % 2 or s.w % 3 or s.w < 6 or not s.ink:
        return None
    h, w = s.h // 2, s.w // 3
    if any(not w <= c < 2 * w for r, c in s.ink):
        return None
    lead = [c for c, x in enumerate(s.g[h]) if x != s.bg]
    if len(lead) != 1 or 2 * lead[0] == s.w - 1:
        return None
    dest = 0 if 2 * lead[0] < s.w - 1 else 2 * w
    out = s.canvas()
    for row in out[:h]:
        row[dest : dest + w] = row[w : 2 * w][::-1]
    return out


def _sum_bars(s, negative):
    cols = sorted({c for r, c in s.ink})
    if len(cols) < 2:
        return None
    step = cols[1] - cols[0]
    dest = cols[-1] + step
    if dest >= s.w or any(b - a != step for a, b in pairwise(cols)):
        return None
    total = 0
    for c in cols:
        height = sum(row[c] != s.bg for row in s.g)
        color = s.g[-1][c]
        if color == s.bg or any(row[c] != color for row in s.g[-height:]):
            return None
        total += -height if color in negative else height
    if not 0 <= total <= s.h:
        return None
    out = s.canvas()
    for r in range(s.h - total, s.h):
        out[r][dest] = 10
    return out


def _dashes(s):
    if len(s.colors) != 1 or min(s.h, s.w) < 2:
        return None
    ring = (
        [(0, c) for c in range(s.w)]
        + [(r, s.w - 1) for r in range(1, s.h)]
        + [(s.h - 1, c) for c in reversed(range(s.w - 1))]
        + [(r, 0) for r in reversed(range(1, s.h - 1))]
    )
    n = len(s.ink)
    if len(ring) % (2 * n):
        return None
    filled = [s.g[r][c] != s.bg for r, c in ring]
    starts = [i for i, x in enumerate(filled) if x and not filled[i - 1]]
    if len(starts) != 1 or sum(filled) != n:
        return None
    out = s.canvas()
    for i, (r, c) in enumerate(ring):
        if (i - starts[0]) % (2 * n) < n:
            out[r][c] = next(iter(s.colors))
    return out


def _slope(s):
    if len(s.colors) != 1:
        return None
    a, b, y, z = s.bounds
    if a != y or b or z + 1 != len(s.ink):
        return None
    out = s.canvas()
    for r in range(s.h):
        if r != a:
            n = max(0, min(s.w, z + 1 + a - r))
            out[r][:n] = [10 + (r > a)] * n
    return out


def _triangle(s):
    if len(s.ink) != 4 or len(s.colors) != 1:
        return None
    a, b, y, z = s.bounds
    missing = {(a, b), (a, z), (y, b), (y, z)}.difference(s.ink)
    if y - a != z - b or y - a < 2 or len(missing) != 1:
        return None
    i, j = missing.pop()
    dr, dc = 1 if i == a else -1, 1 if j == b else -1
    if (i + dr, j + dc) not in s.ink:
        return None
    out = s.canvas()
    for d in range(y - a + 1):
        for r, c in ((i + dr * d, j), (i, j + dc * d), (i + dr * d, j + dc * (y - a - d))):
            if out[r][c] == s.bg:
                out[r][c] = 10
    return out


def _elbows(s, reverse, priority):
    out = s.canvas()

    def order(obj):
        r, c = obj[0]
        return (s.g[r][c] in reverse) != priority

    for obj in sorted(s.objects(4, True), key=order):
        a, b, y, z = _box(obj)
        if len(obj) != 3 or y - a != 1 or z - b != 1:
            return None
        i, j = {(a, b), (a, z), (y, b), (y, z)}.difference(obj).pop()
        color = s.g[obj[0][0]][obj[0][1]]
        sign = -1 if color in reverse else 1
        dr, dc = (2 * i - y - a) * sign, (2 * j - z - b) * sign
        for r, c in obj:
            if s.inside(r + dr, c + dc) and out[r + dr][c + dc] == s.bg:
                out[r + dr][c + dc] = 10 + color
    return out


def _edge_diagonal(s):
    if s.h != s.w or len(s.colors) != 1 or s.ink != [(r, 0) for r in range(s.h)]:
        return None
    out = s.canvas()
    for c in range(1, s.w):
        out[-1][c] = 10
        out[-1 - c][c] = 11
    return out


def _corners(s):
    out = s.canvas()
    for obj in s.objects(4, True):
        a, b, y, z = _box(obj)
        if y == a or y - a != z - b or len(obj) != 4 * (y - a):
            continue
        if not all(r in (a, y) or c in (b, z) for r, c in obj):
            continue
        for r, dr in ((a, -1), (y, 1)):
            for c, dc in ((b, -1), (z, 1)):
                for i, j in ((r + dr, c), (r, c + dc)):
                    if s.inside(i, j) and out[i][j] == s.bg:
                        out[i][j] = 10
    return out


def _frequency(s):
    bands = [i for i, row in enumerate(s.g) if any(x != s.bg for x in row)]
    if len(bands) != 3 or bands[0] != 0:
        return None
    _, mid, last = bands
    key = [x for x in s.g[0] if x != s.bg]
    if len(set(key)) != 1 or len(set(s.g[mid])) != 1 or len(key) >= mid or s.bg in s.g[last]:
        return None
    out = s.canvas()
    counts = Counter(s.g[last])
    for c, x in enumerate(s.g[last]):
        if counts[x] == len(key):
            for r in range(mid - len(key), mid):
                out[r][c] = x
    return out


def _waves(s, period):
    if len(s.ink) != s.w or len(s.colors) != 1:
        return None
    points = sorted((c, r) for r, c in s.ink)
    if any(d - c != 1 or abs(r - i) != 1 for (c, r), (d, i) in pairwise(points)):
        return None
    cells = [(r, c) for c in range(s.w) for r in range(s.h) if s.g[r][c] == s.bg]
    out = s.canvas()
    for i, part in enumerate(_groups(s.g, cells, 4, False)):
        if i % period == 0:
            for r, c in part:
                out[r][c] = 10
    return out


def _descent(s, rules):
    if not s.ink or s.bounds[2] != 0:
        return None
    out = s.canvas()
    for r in range(1, s.h):
        prev = out[r - 1]
        for c in range(1, s.w - 1):
            a, b = prev[c - 1], prev[c + 1]
            if s.bg not in (a, b):
                if (a, b) not in rules:
                    return None
                out[r][c] = rules[a, b]
    return out


def _rings(s, successor):
    if len(s.ink) != 1:
        return None
    i, j = s.ink[0]
    colors = [s.g[i][j]]
    for _ in range(max(i, s.h - 1 - i) + max(j, s.w - 1 - j)):
        if colors[-1] not in successor:
            return None
        colors.append(successor[colors[-1]])
    return [[colors[abs(r - i) + abs(c - j)] for c in range(s.w)] for r in range(s.h)]


def _posts(s, heights):
    if not s.ink or len(s.ink) != s.w or s.bounds[0] != s.bounds[2]:
        return None
    base = s.color_roles.get('common')
    if base is None:
        return None
    out = s.canvas()
    for r, c in s.ink:
        x = s.g[r][c]
        if x != base:
            n = heights.get(x, 0)
            if not 0 < n <= r:
                return None
            out[r - n][c] = x
            for i in range(r - n + 1, r):
                out[i][c] = base
    return out


def _learn_sequences(engine, pairs):
    if all(len(s.ink) == 1 for s, _ in pairs):
        successor = {}
        for s, target in pairs:
            i, j = s.ink[0]
            for r in range(s.h):
                for c in range(s.w):
                    if (r, c) == (i, j):
                        continue
                    prev = (
                        target[r + (1 if r < i else -1)][c] if r != i else target[r][c + (1 if c < j else -1)]
                    )
                    if successor.setdefault(prev, target[r][c]) != target[r][c]:
                        return
        engine.offer('grow Manhattan rings by learned color successor', 7, lambda s: _rings(s, successor))
    if all(s.ink and s.bounds[2] == 0 for s, _ in pairs):
        rules = {}
        for s, target in pairs:
            for prev, row in pairwise(target):
                for a, b, value in zip(prev, prev[2:], row[1:]):
                    if s.bg not in (a, b) and rules.setdefault((a, b), value) != value:
                        return
        engine.offer(
            'evolve paired diagonal neighbors downwards', 6 + len(rules), lambda s: _descent(s, rules)
        )
    if all(len(s.ink) == s.w and s.bounds[0] == s.bounds[2] for s, _ in pairs):
        heights = {}
        for s, target in pairs:
            for r, c in s.ink:
                x = s.g[r][c]
                if x == s.color_roles.get('common'):
                    continue
                tops = [i for i in range(r) if target[i][c] == x]
                if len(tops) != 1 or heights.setdefault(x, r - tops[0]) != r - tops[0]:
                    return
        engine.offer(
            'raise marked posts with color-dependent height', 6 + len(heights), lambda s: _posts(s, heights)
        )


def _beam(s, color):
    if len(s.colors) != 2 or len(s.colors.get(color, ())) != 2:
        return None
    (a, b), (y, z) = s.colors[color]
    if abs(y - a) + abs(z - b) != 1:
        return None
    dr, dc = y - a, z - b
    r, c = y, z
    if s.inside(a - dr, b - dc):
        if s.inside(y + dr, z + dc):
            return None
        dr, dc = -dr, -dc
        r, c = a, b
    out, seen = s.canvas(), set()
    while s.inside(r + dr, c + dc):
        state = (r, c, dr, dc)
        if state in seen:
            return None
        seen.add(state)
        i, j = r + dr, c + dc
        if s.g[i][j] in (s.bg, color):
            out[i][j] = color
            r, c = i, j
        else:
            slopes = {
                u * v
                for u in (-1, 1)
                for v in (-1, 1)
                if s.inside(i + u, j + v) and s.g[i + u][j + v] == s.g[i][j]
            }
            if len(slopes) != 1:
                return None
            sign = slopes.pop()
            dr, dc = sign * dc, sign * dr
    return out


def infer_extensions(engine, pairs, changes):
    from .grid_extension_masks import infer_masks

    infer_masks(engine, pairs, changes)
    if all(len(s.colors) == 2 for s, _ in pairs):
        from .grid_extension_tiles import _fans

        engine.offer('extend paired strips with outward steps', 7, _fans, recolor='marks')
    if not changes or any(x != s.bg for s, x, _ in changes):
        return
    for name, transform in (
        ('join shortest matching rows', _shortest),
        ('flare diagonals out from a capped stripe', _flare),
        ('write dominant color below divider', _summary),
        ('repeat marked prefix after last occupied row', _prefix),
        ('reflect top panel toward lower pointer', _pointer),
        ('repeat equal dashes and gaps around perimeter', _dashes),
        ('raise columns with indicated frequency', _frequency),
    ):
        engine.offer(name, 6, transform)
    for name, transform in (
        ('extend bar into tapering wedge', _slope),
        ('trace triangle facing a missing corner', _triangle),
        ('complete edge and opposite diagonal', _edge_diagonal),
        ('mark outside corners of square frames', _corners),
    ):
        engine.offer(name, 6, transform, recolor='marks')
    if all(len(s.ink) == s.w for s, _ in pairs):
        for period in (2, 3, 4):
            engine.offer(
                f'mark every {period} regions of zigzag',
                7,
                lambda s, period=period: _waves(s, period),
                recolor='marks',
            )
    colors = sorted({x for s, _ in pairs for x in s.colors})
    if 0 < len(colors) <= 3:
        bars = all(len(s.ink) >= 2 and s.bounds[2] == s.h - 1 for s, _ in pairs)
        elbows = all(s.ink and len(s.ink) % 3 == 0 for s, _ in pairs)
        if bars or elbows:
            for flags in product((0, 1), repeat=len(colors)):
                reverse = tuple(x for x, flag in zip(colors, flags) if flag)
                if bars:
                    engine.offer(
                        f'sum heights with negative colors {reverse}',
                        7,
                        lambda s, reverse=reverse: _sum_bars(s, reverse),
                        recolor='marks',
                    )
                if elbows:
                    for priority in (True, False) if 0 < len(reverse) < len(colors) else (True,):
                        engine.offer(
                            f'offset elbows away from gaps for {reverse}, priority {priority}',
                            7,
                            lambda s, reverse=reverse, priority=priority: _elbows(s, reverse, priority),
                            recolor='marks',
                        )
        if len(colors) == 2:
            for color in colors:
                engine.offer(
                    f'reflect edge ray {color} at diagonal mirrors', 7, lambda s, color=color: _beam(s, color)
                )
    _learn_sequences(engine, pairs)
    from .grid_extension_paths import infer_paths

    infer_paths(engine, pairs, changes)
    from .grid_extension_lines import infer_lines

    infer_lines(engine, pairs)
    from .grid_extension_tiles import infer_tiles

    infer_tiles(engine, pairs)
    from .grid_extension_copies import infer_copies

    infer_copies(engine, pairs)
    from .grid_extension_routes import infer_routes

    infer_routes(engine, pairs)
