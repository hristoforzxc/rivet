"""Extend marked paths and repeating outlines on a fixed canvas."""

from collections import Counter

from .grid_search import _STEPS, _box, _groups, _transpose


def _stair(s):
    seeds = [(r, c) for r, c in s.ink if r == s.h - 1]
    if len(seeds) != 1:
        return None
    ((r, c),) = seeds
    color = s.g[r][c]
    if len(s.colors[color]) != 1:
        return None
    out = s.canvas()
    while r and c < s.w:
        if out[r - 1][c] == s.bg:
            r -= 1
            out[r][c] = color
        c += 1
        if c < s.w:
            if out[r][c] != s.bg:
                return None
            out[r][c] = color
    return out


def _votes(s):
    if len(s.colors) < 3 or 'common' not in s.color_roles:
        return None
    wall = s.color_roles['common']
    out = s.canvas()
    cells = [(r, c) for r in range(s.h) for c in range(s.w) if s.g[r][c] == s.bg]
    for part in _groups(s.g, cells, 4, False):
        a, b, y, z = _box(part)
        if len(part) != (y - a + 1) * (z - b + 1):
            return None
        votes = Counter(
            s.g[r + dr][c + dc]
            for r, c in part
            for dr, dc in _STEPS[:4]
            if s.inside(r + dr, c + dc) and s.g[r + dr][c + dc] not in (s.bg, wall)
        )
        order = votes.most_common()
        if not order or len(order) > 1 and order[0][1] == order[1][1]:
            return None
        for r, c in part:
            out[r][c] = order[0][0]
    return out


def _strips(s, key):
    if key not in s.colors:
        return None
    out = s.canvas()
    for part in s.objects(4, False):
        a, b, y, z = _box(part)
        guide = [(r, c) for r, c in part if s.g[r][c] == key]
        if len(guide) < 2 or a == y or b == z:
            return None
        vertical = all(c == b for r, c in guide)
        if not vertical and not all(r == a for r, c in guide):
            return None
        if len(guide) != (y - a + 1 if vertical else z - b + 1):
            return None
        block = [row[b : z + 1] for row in s.g[a : y + 1]]
        if not vertical:
            block = _transpose(block)
        pattern = [i for i, row in enumerate(block) if any(x != s.bg for x in row[1:])]
        if not pattern or pattern[-1] - pattern[0] + 1 != len(pattern):
            return None
        if pattern[0] and pattern[-1] != len(block) - 1:
            return None
        if any(s.bg in block[i] for i in pattern):
            return None
        block = [block[pattern[(i - pattern[0]) % len(pattern)]] for i in range(len(block))]
        if not vertical:
            block = _transpose(block)
        for i, row in enumerate(block):
            out[a + i][b : z + 1] = row
    return out


def _fold(s):
    if not s.ink or s.h % 2 or s.w % 2:
        return None
    a, b, _, _ = s.bounds
    h, w = s.h // 2 - a, s.w // 2 - b
    if min(h, w) < 2:
        return None
    model = [(i, j, s.g[a + i][b + j]) for i in range(h) for j in range(w)]
    if any(x == s.bg for i, j, x in model) or len({x for i, j, x in model}) < 2:
        return None
    out = s.canvas()
    for bottom, right in ((0, 1), (1, 0), (1, 1)):
        cells = [
            (s.h - 1 - a - i if bottom else a + i, s.w - 1 - b - j if right else b + j, x)
            for i, j, x in model
        ]
        palette = {}
        for r, c, x in cells:
            color = s.g[r][c]
            if color != s.bg and palette.setdefault(x, color) != color:
                return None
        if not palette or len(set(palette.values())) != len(palette):
            return None
        for r, c, x in cells:
            out[r][c] = palette.get(x, s.bg)
    return out


def _frames(s):
    if len(s.colors) != 1:
        return None
    objs = sorted(s.objects(4, False), key=len)
    if not 2 <= len(objs) <= 15:
        return None
    boxes = list(map(_box, objs))
    delta = tuple(y - x for x, y in zip(*boxes[:2]))
    steps = {abs(x) for x in delta if x}
    if len(steps) != 1 or min(steps) < 2 or any(x * y < 0 for x, y in zip(delta, (-1, -1, 1, 1))):
        return None
    if any(not d and edge != fixed for d, edge, fixed in zip(delta, boxes[0], (0, 0, s.h - 1, s.w - 1))):
        return None
    out = s.canvas()
    ink = next(iter(s.colors))
    for n in range(max(s.h, s.w)):
        a, b, y, z = (x + n * d for x, d in zip(boxes[0], delta))
        line = set()
        for r, d in ((a, delta[0]), (y, delta[2])):
            if d and 0 <= r < s.h:
                line.update((r, c) for c in range(max(b, 0), min(z + 1, s.w)))
        for c, d in ((b, delta[1]), (z, delta[3])):
            if d and 0 <= c < s.w:
                line.update((r, c) for r in range(max(a, 0), min(y + 1, s.h)))
        if n < len(objs) and line != set(objs[n]):
            return None
        if not line:
            break
        for r, c in line:
            out[r][c] = ink
    return [[10 if x == s.bg else x for x in row] for row in out]


def _corner_rings(s):
    corners = {(0, 0), (0, s.w - 1), (s.h - 1, 0), (s.h - 1, s.w - 1)}
    if not 2 <= len(s.ink) <= 4 or not corners.issuperset(s.ink):
        return None
    out = s.canvas()
    for r in range(s.h):
        for c in range(s.w):
            nearest = sorted((abs(r - i) + abs(c - j), i, j) for i, j in s.ink)
            d, i, j = nearest[0]
            if d < nearest[1][0] and max(abs(r - i), abs(c - j)) % 2 == 0:
                out[r][c] = s.g[i][j]
    return out


def _star(s, period):
    if len(s.ink) != 5 or len(s.colors) != 1:
        return None
    i, j = s.ink[2]
    if not all((i + dr, j + dc) in s.ink for dr, dc in _STEPS[:4]):
        return None
    out = s.canvas()
    for dr, dc in _STEPS:
        diagonal = dr and dc
        for k in range(1 if diagonal else 2, max(s.h, s.w)):
            r, c = i + k * dr, j + k * dc
            if not s.inside(r, c):
                break
            out[r][c] = 10 if diagonal else 11 + ((k - 1) % period == 0)
    return out


def _project(s, frame):
    if s.h != s.w or s.w % 2 != 1 or frame not in s.colors:
        return None
    mid = s.w // 2
    if not mid or not all(
        s.g[r][c] == frame for r in range(s.h) for c in (abs(r - mid), 2 * mid - abs(r - mid))
    ):
        return None
    out = s.canvas()
    for r, c in s.ink:
        if abs(r - mid) + abs(c - mid) <= mid:
            continue
        for dr, dc in _STEPS[:4]:
            if s.inside(r - dr, c - dc):
                continue
            i, j = r + dr, c + dc
            while s.inside(i, j) and abs(i - mid) + abs(j - mid) >= mid:
                i, j = i + dr, j + dc
            while s.inside(i, j) and abs(i - mid) + abs(j - mid) < mid and out[i][j] == s.bg:
                out[i][j] = s.g[r][c]
                i, j = i + dr, j + dc
    return out


def _spiral(s, color):
    if len(s.colors.get(color, ())) != 1:
        return None
    ((r, c),) = s.colors[color]
    out = s.canvas()
    for n in range(2 * max(s.h, s.w) + 1):
        dr, dc = _STEPS[(n - 1) % 4]
        for _ in range(2 * (1 + n // 2)):
            r, c = r + dr, c + dc
            if not s.inside(r, c):
                continue
            if out[r][c] != s.bg:
                return out
            out[r][c] = color
    return out


def _vectors(s, offsets, diagonal):
    out = s.canvas()
    for r, c in s.ink:
        x = s.g[r][c]
        if len(s.colors[x]) != 1 or x not in offsets:
            return None
        dr, dc = offsets[x]
        if not s.inside(r + dr, c + dc):
            return None
        path = [(r, c + k * (1 if dc > 0 else -1)) for k in range(1, abs(dc) + 1)]
        path += [(r + k * (1 if dr > 0 else -1), c + dc) for k in range(1, abs(dr) + 1)]
        for i, j in path[:-1]:
            if out[i][j] == 10:
                u, v = diagonal
                while s.inside(i, j):
                    if out[i][j] not in (s.bg, 10, 11):
                        return None
                    out[i][j] = 11
                    i, j = i + u, j + v
            elif out[i][j] == s.bg:
                out[i][j] = 10
            else:
                return None
        out[r + dr][c + dc] = x
    return out


def _learn_vectors(engine, pairs):
    if not all(s.ink and len(s.ink) == len(s.colors) for s, _ in pairs):
        return
    offsets = {}
    for s, target in pairs:
        for i, j in s.ink:
            color = s.g[i][j]
            ends = [
                (r - i, c - j)
                for r, row in enumerate(target)
                for c, x in enumerate(row)
                if x == color and (r, c) != (i, j)
            ]
            if len(ends) != 1 or offsets.setdefault(color, ends[0]) != ends[0]:
                return
    for direction in _STEPS[4:]:
        engine.offer(
            f'copy by color offset with crossing ray {direction}',
            8 + len(offsets),
            lambda s, direction=direction: _vectors(s, offsets, direction),
            recolor='marks',
        )


def infer_paths(engine, pairs, changes):
    for name, transform in (
        ('climb from bottom and sidestep obstacles', _stair),
        ('fill rectangular cells by majority edge marks', _votes),
        ('reflect motif into quadrants using local palettes', _fold),
        ('draw even square rings in nearest corner sectors', _corner_rings),
    ):
        engine.offer(name, 7, transform)
    engine.offer('extend nested outlines and shade remainder', 7, _frames, recolor='marks')
    if all(len(s.ink) == 5 for s, _ in pairs):
        for period in (2, 3, 4):
            engine.offer(
                f'grow diagonal and axial rays every {period} from plus',
                7,
                lambda s, period=period: _star(s, period),
                recolor='marks',
            )
    common = set.intersection(*(set(s.colors) for s, _ in pairs))
    added = {y for _, _, y in changes}
    for color in sorted(common):
        if added == {color}:
            engine.offer(
                f'grow square spiral from {color} until blocked', 7, lambda s, color=color: _spiral(s, color)
            )
        if all(len(s.colors[color]) > 1 for s, _ in pairs):
            engine.offer(f'repeat strips along guide {color}', 7, lambda s, color=color: _strips(s, color))
            engine.offer(
                f'project edge colors into diamond {color}', 7, lambda s, color=color: _project(s, color)
            )
    _learn_vectors(engine, pairs)
