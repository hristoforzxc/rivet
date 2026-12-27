"""Local correspondence rules for keys, frame contents and disjoint panels."""
from collections import Counter
from functools import partial
from itertools import combinations
from math import atan2

from .grid_assembly import _frames
from .grid_regions import _regions
from .grid_search import _STEPS, _box, _groups


def _match_axis(centers, coordinates):
    """Assign the requested group sizes in order, rejecting ties across groups."""
    order = sorted(range(len(centers)), key=centers.__getitem__)
    groups = sorted(coordinates)
    answer = [None] * len(order)
    for k, i in enumerate(order):
        if k and groups[k] != groups[k-1] and centers[i] == centers[order[k-1]]:
            return None
        answer[i] = groups[k]
    return answer


def _spatial_key(s, degree=4):
    parts = s.objects(degree, False)
    if not 3 <= len(parts) <= 65:
        return None
    keys = [p for p in parts if len({s.g[r][c] for r, c in p}) > 1]
    if len(keys) != 1:
        return None
    key, = keys
    a, b, y, z = _box(key)
    if len(key) != (y-a+1)*(z-b+1):
        return None
    color, count = Counter(s.g[r][c] for r, c in key).most_common(1)[0]
    if 2*count <= len(key):
        return None
    marks = {(r, c): s.g[r][c] for r, c in key if s.g[r][c] != color}
    others = [p for p in parts if p is not key]
    if len(marks) != len(others):
        return None
    boxes = [_box(p) for p in others]
    rows = _match_axis([a+y for a, _, y, _ in boxes], [r for r, _ in marks])
    cols = _match_axis([b+z for _, b, _, z in boxes], [c for _, c in marks])
    if rows is None or cols is None or set(zip(rows, cols)) != set(marks):
        return None
    out = s.canvas()
    for p, position in zip(others, zip(rows, cols)):
        for r, c in p:
            out[r][c] = marks[position]
    return out


def _next_rod(s):
    base = s.color_roles.get('common')
    if len(s.colors) != 2 or base is None:
        return None
    accent = s.color_roles['rare']
    parts = s.objects(4, False)
    if len(parts) < 2 or any(len(p) % 2 for p in parts):
        return None
    if not any(all(len({point[axis] for point in part}) == 1 for part in parts) for axis in (0, 1)):
        return None
    sources = [p for p in parts if any(s.g[r][c] == accent for r, c in p)]
    if len(sources) != 1:
        return None
    rod = sorted(sources[0])
    first = s.g[rod[0][0]][rod[0][1]] == accent
    if any((s.g[r][c] == accent) != ((i < len(rod)//2) == first) for i, (r, c) in enumerate(rod)):
        return None
    length = min((len(p) for p in parts if len(p) > len(rod)), default=None)
    targets = [p for p in parts if len(p) == length]
    if len(targets) != 1:
        return None
    target = sorted(targets[0])
    out = s.canvas()
    for r, c in rod:
        out[r][c] = base
    for r, c in (target[:length//2] if first else target[length//2:]):
        out[r][c] = accent
    return out


def _frame_crosses(s):
    border = s.g[0][0]
    if (border == s.bg or min(s.h, s.w) < 5 or
            any(x != border for x in s.g[0] + s.g[-1]) or
            any(row[0] != border or row[-1] != border for row in s.g)):
        return None
    out = s.canvas()
    seen = set()
    for part in s.objects(4, True):
        color = s.g[part[0][0]][part[0][1]]
        if color == border:
            continue
        a, b, y, z = _box(part)
        if min(y-a, z-b) < 2 or len(part) != y-a + z-b + 1:
            return None
        r = Counter(r for r, _ in part).most_common(1)[0][0]
        c = Counter(c for _, c in part).most_common(1)[0][0]
        if not a < r < y or not b < c < z or any(i != r and j != c for i, j in part):
            return None
        vertical, horizontal = r-a != y-r, c-b != z-c
        if vertical == horizontal:
            return None
        if vertical:
            ends = [(0, c), (s.h-1, c)]
            reverse = r-a > y-r
        else:
            ends = [(r, 0), (r, s.w-1)]
            reverse = c-b > z-c
        if seen.intersection(ends):
            return None
        seen.update(ends)
        for (i, j), value in zip(ends, (10, color) if reverse else (color, 10)):
            out[i][j] = value
    return out if seen else None


def _miniature(s, target):
    sections = _regions(s)
    if not sections or any(len(axis) % 2 == 0 or len(axis[len(axis)//2]) != len(axis) for axis in sections):
        return None
    rows, cols = sections
    ys, xs = rows[len(rows)//2], cols[len(cols)//2]
    center = [(r, c) for r in ys for c in xs]
    counts = Counter(s.g[r][c] for r, c in center)
    if len(counts) != 2 or min(counts.values()) != 1:
        return None
    base, mark = (x for x, _ in counts.most_common())
    if target in counts:
        return None
    hits = [(i, j, r, c) for i, band in enumerate(rows) for j, strip in enumerate(cols)
            for r in band for c in strip if s.g[r][c] == target]
    if len(hits) != 1:
        return None
    i, j, r, c = hits[0]
    out = s.canvas()
    for y, x in center:
        out[y][x] = base
    out[r][c] = out[ys[i]][xs[j]] = mark
    return out


def _ring_colors(s, step):
    frames = list(_frames(s))
    if not 3 <= len(frames) <= 32:
        return None
    objects = []
    occupied = set()
    for _, (a, b, y, z) in frames:
        area = {(r, c) for r in range(a, y+1) for c in range(b, z+1)}
        if occupied.intersection(area):
            return None
        occupied.update(area)
        cells = [(r, c) for r in range(a+1, y) for c in range(b+1, z)
                 if s.g[r][c] not in (s.bg, s.g[a][b])]
        colors = {s.g[r][c] for r, c in cells}
        if len(colors) != 1:
            return None
        objects.append((a+y, b+z, cells, colors.pop()))
    n = len(objects)
    sy = sum(obj[0] for obj in objects)
    sx = sum(obj[1] for obj in objects)
    angles = [atan2(n*r-sy, n*c-sx) for r, c, _, _ in objects]
    if any((n*r, n*c) == (sy, sx) for r, c, _, _ in objects) or len(set(angles)) != n:
        return None
    order = sorted(range(n), key=angles.__getitem__)
    out = s.canvas()
    for i, index in enumerate(order):
        color = objects[order[(i+step) % n]][3]
        for r, c in objects[index][2]:
            out[r][c] = color
    return out


def _bands(lines, bg):
    runs = []
    for i, line in enumerate(lines):
        if all(x == bg for x in line):
            continue
        if not runs or runs[-1][-1]+1 < i:
            runs.append([])
        runs[-1].append(i)
    return runs


def _panel_union(s):
    if len(s.colors) != 1:
        return None
    ys, xs = _bands(s.g, s.bg), _bands(zip(*s.g), s.bg)
    if (not 3 <= len(ys)*len(xs) <= 64 or
            any(len(set(map(len, runs))) != 1 for runs in (ys, xs))):
        return None
    panels = [(rows[0], cols[0]) for rows in ys for cols in xs]
    masks = [frozenset((i, j) for i in range(len(ys[0])) for j in range(len(xs[0]))
                       if s.g[r+i][c+j] != s.bg) for r, c in panels]
    size = max(map(len, masks))
    results = [m for m in masks if len(m) == size]
    if len(results) != 1:
        return None
    target = results[0]
    # Identical panels are interchangeable as sources. Pick their first occurrence.
    subsets = list(dict.fromkeys(m for m in masks if m and m < target))
    pairs = [(a, b) for a, b in combinations(subsets, 2) if a | b == target]
    if len(pairs) != 1:
        return None
    out = s.canvas()
    for mask in (*pairs[0], target):
        r, c = panels[masks.index(mask)]
        for i, j in mask:
            out[r+i][c+j] = 11 if mask == target else 10
    return out


def _layers(s):
    """Reveal occluded straight lines and rectangles against an intact foreground."""
    out = s.canvas()
    below = {color: set() for color in s.colors}
    changed = set()
    for color, cells in s.colors.items():
        a, b, y, z = _box(cells)
        if len(cells) < 2 or len(cells) == (y-a+1)*(z-b+1):
            continue
        if all(r-c == a-b for r, c in cells):
            full = [(r, b+r-a) for r in range(a, y+1)]
        elif all(r+c == a+z for r, c in cells):
            full = [(r, z-r+a) for r in range(a, y+1)]
        else:
            full = [(r, c) for r in range(a, y+1) for c in range(b, z+1)]
        if any(s.g[r][c] == s.bg for r, c in full):
            # An irregular visible occluder is allowed, disconnected fragments
            # with no explanation are not.
            if len(list(_groups(s.g, cells, 8, False))) > 1:
                return None
            continue
        for r, c in full:
            if s.g[r][c] == color:
                continue
            if (r, c) in changed:
                return None
            below[color].add(s.g[r][c])
            changed.add((r, c))
            out[r][c] = color
    # A cycle cannot be produced by opaque layers painted in a single order.
    for v in below:
        for edges in below.values():
            if v in edges:
                edges.update(below[v])
    if changed and not any(x in edges for x, edges in below.items()):
        return out


def _merge_pieces(s, direction):
    """Fit two complementary fragments together by translation, anchored at one side."""
    parts = s.objects(4, True)
    if not 2 <= len(parts) <= 18:
        return None
    out = s.canvas()
    changed = False
    for color, cells in s.colors.items():
        pair = [p for p in parts if s.g[p[0][0]][p[0][1]] == color]
        if len(pair) == 1:
            continue
        if len(pair) != 2:
            return None
        dr, dc = direction
        def projection(part):
            a, b, y, z = _box(part)
            return dr*(a+y)+dc*(b+z)
        first, last = sorted(pair, key=projection)
        if projection(first) == projection(last):
            return None
        a, b, y, z = _box(last)
        length = y-a+1 if dc else z-b+1
        if len(cells) % length:
            return None
        depth = len(cells)//length
        if dr == -1:
            y = a+depth-1
        elif dr == 1:
            a = y-depth+1
        elif dc == -1:
            z = b+depth-1
        else:
            b = z-depth+1
        if not s.inside(a, b) or not s.inside(y, z):
            return None
        rect = {(r, c) for r in range(a, y+1) for c in range(b, z+1)}
        rest = rect.difference(last)
        if not rest or len(rest) != len(first):
            return None
        dy, dx = (u-v for u, v in zip(min(rest), min(first)))
        if any((r+dy, c+dx) not in rest for r, c in first):
            return None
        for r, c in first:
            out[r][c] = s.bg
        for r, c in rest:
            if out[r][c] != s.bg:
                return None
            out[r][c] = color
        changed = True
    return out if changed else None


def _stacked_squares(s):
    """Read a palette strip and color a diagonal stack from back to front."""
    groups = s.objects(4, False)
    strips = [g for g in groups if len({s.g[r][c] for r, c in g}) > 1]
    if len(strips) != 1 or len(groups) < 2:
        return None
    strip, = strips
    if len({r for r, _ in strip}) != 1:
        return None
    palette = [s.g[r][c] for r, c in sorted(strip)]
    out = s.canvas()
    for group in groups:
        if group is strip:
            continue
        a, b, y, z = _box(group)
        if y-a != z-b:
            return None
        top = [c for r, c in group if r == a]
        size = len(top)
        if not 2 <= size <= y-a or (b in top) == (z in top):
            return None
        right = b in top
        steps = y-a+1-size
        if len(group) != size**2 + steps*(2*size-1):
            return None
        for r, c in group:
            u, v = r-a, c-b if right else z-c
            if abs(u-v) >= size:
                return None
            out[r][c] = palette[min(u, v, steps) % len(palette)]
    return out


def _arm_marks(s, marker, base):
    """Complete the one plus sign per cluster whose remaining cells have the base color."""
    marks = s.colors.get(marker, ())
    if not 2 <= len(marks) <= 180:
        return None
    out = s.canvas()
    offsets = ((0, 0),) + _STEPS[:4]
    for part in _groups(s.g, marks, 8, False):
        if not 2 <= len(part) <= 5:
            return None
        options = []
        a, b = part[0]
        for i, j in offsets:
            r, c = a+i, b+j
            if not s.inside(r, c):
                continue
            shape = {(r+u, c+v) for u, v in offsets if s.inside(r+u, c+v)}
            missing = shape.difference(part)
            if shape.issuperset(part) and all(s.g[y][x] == base for y, x in missing):
                options.append(missing)
        if len(options) != 1:
            return None
        for r, c in options[0]:
            out[r][c] = 10
    return out


def _region_votes(s, wall):
    """Color isolated dots by the most frequent junction color around their room."""
    if wall not in s.colors or len(s.colors) < 3:
        return None
    parts = s.objects(4, False)
    lines = [part for part in parts if len(part) > 1]
    if len(lines) != 1 or len(parts) < 2:
        return None
    border = set(lines[0])
    if any(s.g[r][c] != wall for r, c in s.ink if (r, c) not in border):
        return None
    open_cells = [(r, c) for r in range(s.h) for c in range(s.w) if (r, c) not in border]
    out = s.canvas()
    for room in _groups(s.g, open_cells, 4, False):
        dots = [(r, c) for r, c in room if s.g[r][c] == wall]
        if not dots:
            continue
        adjacent = {(r+i, c+j) for r, c in room for i, j in _STEPS}.intersection(border)
        counts = Counter(s.g[r][c] for r, c in adjacent if s.g[r][c] != wall).most_common(2)
        if not counts or (len(counts) == 2 and counts[0][1] == counts[1][1]):
            return None
        for r, c in dots:
            out[r][c] = counts[0][0]
    return out


def infer_spatial(engine, pairs, changes):
    if engine.groups:
        return
    if all(x != s.bg for s, x, _ in changes):
        if all(len(s.colors) == 1 for s, _ in pairs):
            engine.offer('highlight two panels and their unique strict union', 7,
                         _panel_union, recolor='marks', mask='occupancy')
        if all(len(s.colors) == 2 for s, _ in pairs):
            engine.offer('move accent to same end of next longer rod', 6, _next_rod)
        if all(len(s.colors) >= 2 for s, _ in pairs):
            for degree in (4, 8):
                engine.offer(f'color {degree}-connected objects by ordered centers in miniature', 6,
                             partial(_spatial_key, degree=degree))
            engine.offer('reveal hidden diagonals and rectangular layers', 7, _layers)
            engine.offer('color a diagonal stack of offset squares', 7, _stacked_squares)
            engine.offer('project unequal cross arms to opposite borders', 6,
                         _frame_crosses, recolor='marks')
            for step in (-1, 1):
                engine.offer(f'cycle interior colors around frame centers, step={step}', 7,
                             partial(_ring_colors, step=step))
        bases = {x for _, x, _ in changes}
        if len(bases) == 1:
            base, = bases
            engine.offer(f'color isolated {base} by border majority', 7, partial(_region_votes, wall=base))
            if len({y for _, _, y in changes}) == 1:
                for marker in sorted(set.intersection(*(set(s.colors) for s, _ in pairs)) - bases):
                    engine.offer(f'complete crosses at {marker} on {base}', 7,
                                 partial(_arm_marks, marker=marker, base=base), recolor='marks')
    if all(Counter(v for row in out for v in row) == Counter(v for row in s.g for v in row)
           for s, out in pairs):
        for direction in _STEPS[:4]:
            engine.offer(f'assemble rectangular pieces toward {direction}', 7,
                         partial(_merge_pieces, direction=direction))
    if not engine.extra and all(min(s.h, s.w) >= 7 for s, _ in pairs):
        for color in sorted(set.intersection(*[{x for scene, x, _ in changes if scene is s} for s, _ in pairs])):
            engine.offer(f'mark panel containing {color} on center miniature', 7,
                         partial(_miniature, target=color))
