"""Grid routing by edge directions, obstacle turns, and paired openings."""

import itertools

from .grid_search import _STEPS, _box, _groups

_ROUTE_STATE_LIMIT = 2048


def _weave(s, color, left):
    if len(s.colors.get(color, ())) != 1 or len(s.colors) < 2:
        return None
    ((r, c),) = s.colors[color]
    axes = [(u, v) for u, v in _STEPS[:4] if not s.inside(r - u, c - v)]
    if len(axes) != 1:
        return None
    ((u, v),) = axes
    out = s.canvas()
    while s.inside(r + u, c + v):
        obstacle = s.g[r + u][c + v]
        if obstacle == s.bg:
            r, c = r + u, c + v
        else:
            dr, dc = (v, -u) if obstacle in left else (-v, u)
            r, c = r + dr, c + dc
            if not s.inside(r, c) or s.g[r][c] != s.bg or out[r][c] == color:
                return None
        out[r][c] = color
    return out


def _dogleg(s, color):
    """Parallel end segments point along a clear track with two right angle turns."""
    if len(s.colors) != 3 or len(s.colors.get(color, ())) != 2:
        return None
    targets = [pts for x, pts in s.colors.items() if x != color and len(pts) == 2]
    if len(targets) != 1:
        return None
    source = s.colors[color]
    dest = targets[0]
    dr, dc = source[1][0] - source[0][0], source[1][1] - source[0][1]
    if abs(dr) + abs(dc) != 1 or (dest[1][0] - dest[0][0], dest[1][1] - dest[0][1]) != (dr, dc):
        return None
    candidates = []
    for k in (0, 1):
        r, c = source[k]
        u, v = (dr, dc) if k else (-dr, -dc)
        path = []
        while s.inside(r + u, c + v) and s.g[r + u][c + v] == s.bg:
            r, c = r + u, c + v
            path.append((r, c))
        if not path or not s.inside(r + u, c + v) or (r + u, c + v) in dest:
            continue
        a, b = dest[0]
        if (a - r) * v + (b - c) * u == 0:
            continue
        i, j = (r, b) if u else (a, c)
        segment = [(x, y) for x in range(min(i, r), max(i, r) + 1) for y in range(min(j, c), max(j, c) + 1)]
        if any(s.g[x][y] != s.bg for x, y in segment):
            continue
        path.extend(segment)
        dy, dx = (dr, dc) if (a - i) * dr + (b - j) * dc > 0 else (-dr, -dc)
        while s.inside(i + dy, j + dx) and s.g[i + dy][j + dx] == s.bg:
            i, j = i + dy, j + dx
            path.append((i, j))
        if (i + dy, j + dx) in dest:
            candidates.append(path)
    if len(candidates) != 1:
        return None
    out = s.canvas()
    for i, j in candidates[0]:
        out[i][j] = color
    return out


def _split(s, color):
    """At each wall, fan out along the wall and turn through its first gap."""
    if len(s.colors.get(color, ())) != 1 or len(s.colors) != 2:
        return None
    ((y, z),) = s.colors[color]
    starts = [(y, z, u, v) for u, v in _STEPS[:4] if not s.inside(y - u, z - v)]
    if len(starts) != 1:
        return None
    out, seen = s.canvas(), set()
    for r, c, u, v in starts:
        while s.inside(r + u, c + v) and (r, c, u, v) not in seen:
            seen.add((r, c, u, v))
            if s.g[r + u][c + v] not in (s.bg, color):
                for dr, dc in ((v, -u), (-v, u)):
                    i, j = r, c
                    while s.inside(i + dr, j + dc) and s.g[i + dr][j + dc] in (s.bg, color):
                        i, j = i + dr, j + dc
                        out[i][j] = color
                        if s.g[i + u][j + v] == s.bg:
                            starts.append((i, j, u, v))
                            break
                break
            r, c = r + u, c + v
            out[r][c] = color
    return out


def _signals(s):
    """Cross centers send rays beyond their arms. Vertical signals take precedence."""
    if len(s.colors) < 2 or 'common' not in s.color_roles:
        return None
    arms = set(s.colors[s.color_roles['common']])
    if len(arms) % 4:
        return None
    pins = []
    for i, j in sorted(arms):
        r, c = i + 1, j
        if (r, c) not in arms and all((r + dr, c + dc) in arms for dr, dc in _STEPS[:4]):
            pins.append((r, c))
    if len(pins) * 4 != len(arms) or set(s.ink) - arms - set(pins):
        return None
    out = s.canvas()
    for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        for i, j in pins:
            r, c = i + dr, j + dc
            while s.inside(r + dr, c + dc) and s.g[r + dr][c + dc] == s.bg and (r + dr, c + dc) not in pins:
                r, c = r + dr, c + dc
                out[r][c] = s.g[i][j]
    return out


def _arms(s):
    """A solid square emits diagonal rays and orthogonal staircases until blocked."""
    if len(s.colors) != 2:
        return None
    sources = []
    for pts in s.colors.values():
        a, b, y, z = _box(pts)
        if y - a == z - b and (y - a) % 2 == 0 and y > a and len(pts) == (y - a + 1) ** 2:
            sources.append((a, b, y, z))
    if len(sources) != 1:
        return None
    ((a, b, y, z),) = sources
    n = y - a
    out = s.canvas()
    for dr, dc in _STEPS[4:]:
        r, c = (a if dr < 0 else y), (b if dc < 0 else z)
        while s.inside(r + dr, c + dc) and s.g[r + dr][c + dc] == s.bg:
            if s.g[r + dr][c] != s.bg and s.g[r][c + dc] != s.bg:
                break
            r, c = r + dr, c + dc
            out[r][c] = 10
    for dr, dc in _STEPS[:4]:
        r, c = (a + y + dr * n) // 2, (b + z + dc * n) // 2
        turns = ((dr, dc), (dc, -dr))
        step = 0
        while s.inside(r + dr, c + dc) and s.g[r + dr][c + dc] == s.bg:
            r, c = r + dr, c + dc
            out[r][c] = 11
            step += 1
            dr, dc = turns[step // n % 2]
    return out


def _aperture(s):
    if len(s.colors) != 2 or 'rare' not in s.color_roles:
        return None
    color = s.color_roles['rare']
    if len(s.colors[color]) != 1:
        return None
    ((i, j),) = s.colors[color]
    a, b, y, z = _box(s.colors[s.color_roles['common']])
    if not a < i < y or not b < j < z:
        return None
    out = s.canvas()
    for dr, dc in _STEPS[:4]:
        for t in range(b, z + 1) if dr else range(a, y + 1):
            r, c = (i, t) if dr else (t, j)
            if s.g[r][c] in (s.bg, color):
                out[r][c] = color
                while s.inside(r + dr, c + dc) and s.g[r + dr][c + dc] == s.bg:
                    r, c = r + dr, c + dc
                    out[r][c] = color
    return out


def _regions(s):
    if len(s.colors) != 1 or s.g[-1][0] != s.bg:
        return None
    points = [(r, c) for r in range(s.h) for c in range(s.w) if s.g[r][c] == s.bg]
    regions = list(_groups(s.g, points, 4, False))
    if len(regions) < 2:
        return None
    index = {point: k for k, pts in enumerate(regions) for point in pts}
    adjacent = [set() for _ in regions]
    for r, c in s.ink:
        for u, v in _STEPS[:2]:
            x, y = index.get((r - u, c - v)), index.get((r + u, c + v))
            if x is not None and y is not None and x != y:
                adjacent[x].add(y)
                adjacent[y].add(x)
    start = index[s.h - 1, 0]
    colors, queue = {start: 10}, [start]
    for k in queue:
        for i in adjacent[k]:
            if i in colors:
                if colors[i] == colors[k]:
                    return None
            else:
                colors[i] = 21 - colors[k]
                queue.append(i)
    if len(colors) != len(regions):
        return None
    out = s.canvas()
    for (r, c), k in index.items():
        out[r][c] = colors[k]
    return out


def _linked_tiles(s):
    if len(s.colors) < 3 or 'common' not in s.color_roles:
        return None
    frame = s.color_roles['common']
    counts = sorted((len(pts), x) for x, pts in s.colors.items() if x != frame)
    if counts[-1][0] == counts[-2][0]:
        return None
    out = s.canvas()
    for _, x in counts[:-1]:
        boxes = [_box(p) for p in _groups(s.g, s.colors[x], 4, False)]
        if len(boxes) != 4:
            return None
        rows = sorted({(a, y) for a, b, y, z in boxes})
        cols = sorted({(b, z) for a, b, y, z in boxes})
        if len(rows) != 2 or len(cols) != 2 or len(set(boxes)) != 4:
            return None
        for a, b, y, z in boxes:
            if not all(s.g[r][c] == x for r in range(a, y + 1) for c in range(b, z + 1)):
                return None
        for a, y in rows:
            for r in range(a, y + 1):
                for c in range(cols[0][1] + 1, cols[1][0]):
                    if out[r][c] == s.bg:
                        out[r][c] = x
        for b, z in cols:
            for c in range(b, z + 1):
                for r in range(rows[0][1] + 1, rows[1][0]):
                    if out[r][c] == s.bg:
                        out[r][c] = x
    return out


def _rooms(s):
    """Fill connected rooms on either side of a clear gap and bridge their doors."""
    if len(s.colors) != 2 or 'common' not in s.color_roles:
        return None
    wall, fill = s.color_roles['common'], s.color_roles['rare']
    for axis in (0, 1):
        coords = sorted({p[axis] for p in s.ink})
        gaps = [(a, b) for a, b in itertools.pairwise(coords) if b - a > 1]
        if len(gaps) != 1:
            continue
        out = s.canvas()
        doors = []
        for side, edge in zip((-1, 1), gaps[0]):
            pts = [p for p in s.ink if side * (p[axis] - edge) >= 0]
            a, b, y, z = _box(pts)
            queue = [(r, c) for r, c in pts if s.g[r][c] == fill]
            if not queue:
                break
            for r, c in queue:
                for u, v in _STEPS[:4]:
                    i, j = r + u, c + v
                    if a <= i <= y and b <= j <= z and out[i][j] == s.bg:
                        out[i][j] = fill
                        queue.append((i, j))
            openings = [
                p
                for p in queue
                if p[axis] == edge
                and all(
                    s.inside(p[0] + axis * t, p[1] + (1 - axis) * t)
                    and s.g[p[0] + axis * t][p[1] + (1 - axis) * t] == wall
                    for t in (-1, 1)
                )
            ]
            if len(openings) != 1:
                break
            doors.extend(openings)
        if len(doors) != 2:
            continue
        a, b, y, z = _box(doors)
        for r in range(a + 1 - axis, y + axis):
            for c in range(b + axis, z + 1 - axis):
                out[r][c] = fill
        return out


def _polyline(scene, color, tick):
    """Choose a unique simple track, minimizing bends first and then length."""
    pins = frozenset(scene.colors[color])
    rows = {r for r, c in pins}
    cols = {c for r, c in pins}
    turns = {(r, c) for r in rows for c in cols if scene.g[r][c] in (scene.bg, color)}
    frontier = {(p, axis, frozenset({p})) for p in pins for axis in (0, 1)}
    segments = {}
    budget = _ROUTE_STATE_LIMIT
    while frontier:
        following, answers = set(), set()
        for p, axis, track in frontier:
            budget -= 1
            if budget < 0:
                return None
            if not budget % 32:
                tick()
            if (p, axis) not in segments:
                options = []
                r, c = p
                for i, j in turns:
                    if (i, j) == p or (i, j)[axis] != p[axis]:
                        continue
                    span = frozenset(
                        (a, b)
                        for a in range(min(r, i), max(r, i) + 1)
                        for b in range(min(c, j), max(c, j) + 1)
                    )
                    if span.isdisjoint(pins) or any(scene.g[a][b] not in (scene.bg, color) for a, b in span):
                        continue
                    options.append(((i, j), span - {p}))
                segments[p, axis] = options
            for end, cells in segments[p, axis]:
                if not cells.isdisjoint(track):
                    continue
                joined = track | cells
                if pins <= joined:
                    if end in pins:
                        answers.add(joined)
                elif not answers and len(following) <= _ROUTE_STATE_LIMIT:
                    following.add((end, 1 - axis, joined))
        if answers:
            low = min(map(len, answers))
            best = [path for path in answers if len(path) == low]
            return best[0] if len(best) == 1 else None
        # Finish this layer before applying the cap to the next one.
        if len(following) > budget:
            return None
        frontier = following
    return None


def _connect_fragments(s, walls, tick):
    if len(s.colors) < 2 or not set(s.colors) & walls:
        return None
    out = s.canvas()
    for x, pins in s.colors.items():
        if x in walls or len(pins) < 2:
            continue
        if len(pins) > 8:
            return None
        route = _polyline(s, x, tick)
        if not route:
            return None
        for i, j in route:
            if out[i][j] not in (s.bg, x):
                return None
            out[i][j] = x
    return out


def infer_routes(engine, pairs):
    if all(len(s.colors) == 1 for s, _ in pairs):
        engine.offer('alternate region colors across separating walls', 8, _regions, recolor='marks')
    if all(len(s.colors) == 2 for s, _ in pairs):
        engine.offer('fill rays visible through the source aperture', 8, _aperture)
        engine.offer('fill rooms and bridge opposing doors', 8, _rooms)
        engine.offer(
            'split at barriers and follow first opening', 8, lambda s: _split(s, s.color_roles.get('rare'))
        )
        engine.offer('emit staircases and diagonals from a solid square', 8, _arms, recolor='marks')
    if all(len(s.colors) >= 2 for s, _ in pairs):
        engine.offer('extend cross centers and erase empty rays', 8, _signals)
        walls = set.intersection(*(set(s.colors) for s, _ in pairs))
        for s, target in pairs:
            walls.difference_update(y for a, b in zip(s.g, target) for x, y in zip(a, b) if x != y)
        if walls and all(
            any(1 < len(pts) <= 8 and x not in walls for x, pts in s.colors.items()) for s, _ in pairs
        ):
            engine.offer(
                'join color fragments with the fewest turns',
                9,
                lambda s: _connect_fragments(s, walls, engine.tick),
            )
    if all(len(s.colors) >= 3 for s, _ in pairs):
        engine.offer('link colored corner tiles across empty gutters', 8, _linked_tiles)
    if all(len(s.colors) == 3 for s, _ in pairs):
        shared = sorted(set.intersection(*(set(s.colors) for s, _ in pairs)))
        for color in shared:
            if all(len(s.colors[color]) == 2 for s, _ in pairs):
                engine.offer(
                    f'route parallel pairs from {color} at the first obstacle',
                    8,
                    lambda s, color=color: _dogleg(s, color),
                )
            if all(len(s.colors[color]) == 1 for s, _ in pairs):
                for left in sorted(set(shared) - {color}):
                    engine.offer(
                        f'weave edge ray {color}, turning left at {left}',
                        8,
                        lambda s, color=color, left=left: _weave(s, color, {left}),
                    )
