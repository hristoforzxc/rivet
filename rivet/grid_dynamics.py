"""Infer rearrangements of cells on the same canvas from labeled examples."""
from collections import Counter
from math import isqrt

from .grid_assembly import infer_assembly, infer_charts, infer_transfers
from .grid_motion import _place
from .grid_search import _box, _shape, _STEPS, _transpose


def _reverse_path(s):
    """A simple open chain has a unique reversal, independent of the endpoint chosen."""
    if len(s.colors) < 2 or len(s.ink) < 3:
        return None
    ink = set(s.ink)
    links = {p: [(p[0]+dy, p[1]+dx) for dy, dx in _STEPS[:4]
                 if (p[0]+dy, p[1]+dx) in ink] for p in s.ink}
    ends = [p for p in links if len(links[p]) == 1]
    if len(ends) != 2 or any(len(v) not in (1, 2) for v in links.values()):
        return None
    chain = [ends[0]]
    for pos in chain:
        previous = chain[-2] if len(chain) > 1 else None
        chain.extend(x for x in links[pos] if x != previous)
    if len(chain) != len(ink):
        return None
    g = s.canvas()
    for (r, c), (u, v) in zip(chain, reversed(chain)):
        g[r][c] = s.g[u][v]
    return g


def _halves(s):
    if min(s.h, s.w) != 1:
        return None
    seq = s.g[0] if s.h == 1 else [row[0] for row in s.g]
    n = len(seq)//2
    if n < 2:
        return None
    values = seq[:n][::-1] + seq[n:-n] + seq[-n:][::-1]
    return [values] if s.h == 1 else [[x] for x in values]


def _reflect_colors(s, axis):
    def moves():
        for points in s.colors.values():
            bounds = _box(points)
            pivot = bounds[axis] + bounds[axis+2]
            for p in points:
                shift = pivot-2*p[axis]
                yield [p], 0 if axis else shift, shift if axis else 0
    return _place(s, moves())


def _spin(s, bars):
    """Rotate odd bars about their midpoint, or counterrotate two sublattices."""
    grid = s.canvas(blank=True)
    for obj in s.objects(4, bars):
        a, b, y, z = _box(obj)
        if bars:
            if a != y and b != z or len(obj)%2 != 1:
                return None
        elif y-a != z-b or a == y or (y-a)%2:
            return None
        r0, c0 = (a+y)//2, (b+z)//2
        for r, c in obj:
            dr, dc = r-r0, c-c0
            if bars or (dr+dc)%2:
                u, v = r0+dc, c0-dr
            else:
                u, v = r0-dc, c0+dr
            if not s.inside(u, v) or grid[u][v] != s.bg:
                return None
            grid[u][v] = s.g[r][c]
    return grid


def _slide_rows(s, axis, bottom, *, slope=0, period=()):
    rows = _transpose(s.g) if axis else s.g
    if bottom:
        rows = rows[::-1]
    out, start = [], None
    for i, row in enumerate(rows):
        if all(x == s.bg for x in row):
            out.append(row[:])
            continue
        if start is None:
            start = i
        offset = period[(i-start)%len(period)] if period else slope*(i-start)
        shifted = [s.bg]*len(row)
        for j, x in enumerate(row):
            if 0 <= j+offset < len(row):
                shifted[j+offset] = x
            elif period and x != s.bg:
                return None
        out.append(shifted)
    if bottom:
        out.reverse()
    return _transpose(out) if axis else out


def _learn_wave(engine, pairs, axis, bottom):
    """Support each phase of a periodic displacement on at least two lines."""
    observations = []
    for s, answer in pairs:
        source = _transpose(s.g) if axis else s.g
        target = _transpose(answer) if axis else answer
        if bottom:
            source, target = source[::-1], target[::-1]
        start = None
        for i, (before, after) in enumerate(zip(source, target)):
            src = [(j, x) for j, x in enumerate(before) if x != s.bg]
            dst = [(j, x) for j, x in enumerate(after) if x != s.bg]
            if len(src) != len(dst):
                return
            if not src:
                continue
            if start is None:
                start = i
            delta = dst[0][0]-src[0][0]
            if abs(delta) > 3 or any((j+delta, x) != p for (j, x), p in zip(src, dst)):
                return
            observations.append((i-start, delta))
    if len({d for _, d in observations}) < 2:
        return
    for n in range(2, 7):
        phases = {}
        count = Counter()
        for i, delta in observations:
            if phases.setdefault(i%n, delta) != delta:
                break
            count[i%n] += 1
        else:
            if len(count) == n and min(count.values()) >= 2:
                shifts = tuple(phases[i] for i in range(n))
                edge = ('left' if axis else 'top', 'right' if axis else 'bottom')[bottom]
                engine.offer(f'shift successive lines from {edge} by {shifts}', 4+n,
                             lambda s: _slide_rows(s, axis, bottom, period=shifts))
                return


def _pyramid(s):
    """Pack vertical streams in order, centering each row about its source column."""
    streams = {}
    for r, c in s.ink:
        streams.setdefault(c, []).append(s.g[r][c])
    g = s.canvas(blank=True)
    for center, colors in streams.items():
        height = isqrt(len(colors)-1)+1
        for i in range(height):
            row = colors[i*i:(i+1)**2]
            left = center-len(row)//2
            for c, color in enumerate(row, left):
                r = s.h-height+i
                if not s.inside(r, c) or g[r][c] != s.bg:
                    return None
                g[r][c] = color
    return g


def _histogram(s, order=None):
    if len(s.colors) > s.w or any(len(p) > s.h for p in s.colors.values()):
        return None
    if order is not None and not s.colors.keys() <= set(order):
        return None
    g = s.canvas(blank=True)
    colors = sorted(s.colors) if order is None else [x for x in order if x in s.colors]
    for col, x in enumerate(colors):
        for r in range(s.h-len(s.colors[x]), s.h):
            g[r][col] = x
    return g


def _arrange(s):
    """Sort pieces by area along the bottom edge, ignoring an outer frame."""
    pieces = []
    for part in s.objects(4, True):
        a, b, y, z = _box(part)
        if (a, b, y, z) == (0, 0, s.h-1, s.w-1) and all(
                r in (a, y) or c in (b, z) for r, c in part) and len(part) == 2*(s.h+s.w-2):
            continue
        pieces.append((len(part), b, z, y, part))
    if len(pieces) < 2:
        return None
    col, moves = 0, []
    for _, b, z, y, part in sorted(pieces):
        moves.append((part, s.h-1-y, col-b))
        col += z-b+1
    return _place(s, moves)


def _pack(s, objects, axis, direction):
    """Resolve contacts within a group from its leading edge, allowing groups to pass."""
    moves = []
    if len(objects) > 100 or len(set(direction.values())) != 2:
        return None
    stationary = {p for part in objects if not direction[part[0]] for p in part}
    moves.append((stationary, 0, 0))
    for sign in (-1, 1):
        dr, dc = (0, sign) if axis else (sign, 0)
        occupied = stationary.copy()
        moving = [p for p in objects if direction[p[0]] == sign]
        for part in sorted(moving, key=lambda obj: max(sign*p[axis] for p in obj), reverse=True):
            n = 0
            while all(s.inside(r+dr*(n+1), c+dc*(n+1)) and
                      (r+dr*(n+1), c+dc*(n+1)) not in occupied for r, c in part):
                n += 1
            occupied.update((r+dr*n, c+dc*n) for r, c in part)
            moves.append((part, dr*n, dc*n))
    return _place(s, moves)


def _settle(s, mode):
    """Classify pieces by their outline or area before applying gravity."""
    objects = s.objects(4, True)
    def up(part):
        a, b, y, z = _box(part)
        return (a < y-1 and b < z-1 and len(part) == 2*(y-a+z-b)
                and all(r in (a, y) or c in (b, z) for r, c in part))
    if mode == 'frames':
        direction = {part[0]: (-1 if up(part) else 1) for part in objects}
    else:
        direction = {part[0]: int(len(part) >= mode) for part in objects}
    return _pack(s, objects, 0, direction)


def _opposing(s, axis, sign):
    """Touching bands of different colors shear in opposite directions."""
    moves = []
    for part in s.objects(4, False):
        colors = {s.g[r][c] for r, c in part}
        if len(colors) != 2:
            return None
        groups = sorted(([p for p in part if s.g[p[0]][p[1]] == color] for color in colors),
                        key=lambda points: min(p[axis] for p in points))
        if max(p[axis] for p in groups[0]) >= min(p[axis] for p in groups[1]):
            return None
        for points, delta in zip(groups, (sign, -sign)):
            moves.append((points, delta if axis else 0, 0 if axis else delta))
    return _place(s, moves)


def _anchor_alignment(s, color, axis):
    if color not in s.colors:
        return None
    start = min(p[axis] for p in s.colors[color])
    moves = []
    for points in s.colors.values():
        delta = start-min(p[axis] for p in points)
        moves.append((points, 0 if axis else delta, delta if axis else 0))
    return _place(s, moves)


def _nearest(s, anchors, diagonal):
    """Each satellite moves to its nearest visible anchor. Off-axis points stay put."""
    if not anchors < s.colors.keys():
        return None
    fixed = {p for color in anchors for p in s.colors[color]}
    if len(s.ink)-len(fixed) > 100:
        return None
    moves = [(fixed, 0, 0)]
    for r, c in s.ink:
        if (r, c) in fixed:
            continue
        options = set()
        for dr, dc in _STEPS[:8 if diagonal else 4]:
            for n in range(1, max(s.h, s.w)):
                y, x = r+n*dr, c+n*dc
                if not s.inside(y, x):
                    break
                if (y, x) in fixed:
                    options.add((n, (n-1)*dr, (n-1)*dc))
                    break
        n, dy, dx = min(options, default=(0, 0, 0))
        if sum(d == n for d, _, _ in options) > 1:
            return None
        moves.append(([(r, c)], dy, dx))
    return _place(s, moves)


def _attract(s, anchors, corners, diagonal_first=False):
    """Pull points to the nearest side or corner of a compact rectangle."""
    if not anchors or not anchors < s.colors.keys():
        return None
    fixed = {p for color in anchors for p in s.colors[color]}
    points = [p for p in s.ink if p not in fixed]
    if len(points) > 100:
        return None
    boxes = []
    for part in s.objects(4, True):
        if part[0] in fixed:
            a, b, y, z = _box(part)
            if a == y or b == z or len(part) != (y-a+1)*(z-b+1):
                return None
            boxes.append((a, b, y, z))
    if len(boxes)*len(points) > 1024:
        return None
    if diagonal_first:
        # A point with a shorter path can already occupy the preferred contact.
        def nearest_distance(point):
            r, c = point
            return min(max(a-r, r-y, 0)**2 + max(b-c, c-z, 0)**2 for a, b, y, z in boxes)
        points.sort(key=nearest_distance)
    moves = [(fixed, 0, 0)]
    occupied = fixed.copy()
    for r, c in points:
        options = []
        for i, (a, b, y, z) in enumerate(boxes):
            dy, dx = max(a, min(y, r))-r, max(b, min(z, c))-c
            distance = dy**2+dx**2 if corners else max(abs(dy), abs(dx))
            if dy and dx and not corners:
                dy = dx = 0
            if diagonal_first and min(abs(dy), abs(dx)) > 1:
                # Take king moves towards the closest block cell. Stop on
                # first contact. If taken, try the adjacent outer corner.
                n = max(abs(dy), abs(dx)) - 1
                dr = max(-n, min(n, dy))
                dc = max(-n, min(n, dx))
                if (r+dr, c+dc) not in occupied:
                    options.append((distance, i, dr, dc))
                    continue
            dy -= (dy > 0) - (dy < 0)
            dx -= (dx > 0) - (dx < 0)
            if (r+dy, c+dx) not in occupied:
                options.append((distance, i, dy, dx))
        if not options:
            return None
        _, _, dr, dc = min(options)
        occupied.add((r+dr, c+dc))
        moves.append(([(r, c)], dr, dc))
    return _place(s, moves)


def _push(s, color):
    """Launch each touching component outward normal to its contact with an anchor."""
    if color not in s.colors:
        return None
    fixed = set(s.colors[color])
    moves = [(fixed, 0, 0)]
    for part in s.objects(4, True):
        if part[0] in fixed:
            continue
        forces = Counter((dr, dc) for r, c in part for dr, dc in _STEPS[:4]
                         if (r-dr, c-dc) in fixed)
        if len(forces) != 1:
            return None
        (dr, dc), = forces
        a, b, y, z = _box(part)
        moves.append((part, -a if dr < 0 else s.h-y-1 if dr else 0,
                      -b if dc < 0 else s.w-z-1 if dc else 0))
    return _place(s, moves)


def _swap_sides(s, color):
    """Reflect across the nearest one of a pair of facing brackets."""
    pieces = [part for part in s.objects(4, True) if s.g[part[0][0]][part[0][1]] == color]
    if len(pieces) != 2:
        return None
    axes = []
    for axis in (0, 1):
        intervals = [sorted({p[axis] for p in part}) for part in pieces]
        if intervals[0][-1] < intervals[1][0] or intervals[1][-1] < intervals[0][0]:
            axes.append(axis)
    if len(axes) != 1:
        return None
    axis, = axes
    pieces.sort(key=lambda part: min(p[axis] for p in part))
    a = min(p[axis] for p in pieces[0])
    b = max(p[axis] for p in pieces[1])
    moves = [(s.colors[color], 0, 0)]
    for p in s.ink:
        if s.g[p[0]][p[1]] == color:
            continue
        if 2*p[axis] == a+b:
            return None
        center = a if 2*p[axis] < a+b else b
        delta = 2*(center-p[axis])
        moves.append(([p], 0 if axis else delta, delta if axis else 0))
    return _place(s, moves)


def _move_ring(s, key):
    if key not in s.colors or len(s.colors) != 2:
        return None
    color, = s.colors.keys()-{key}
    a, b, y, z = _box(s.colors[color])
    if (y-a)%2 or (z-b)%2 or len(s.colors[color]) != 2*(y-a+z-b):
        return None
    if any(r not in (a, y) and c not in (b, z) for r, c in s.colors[color]):
        return None
    beads = s.colors[key]
    center = ((a+y)//2, (b+z)//2)
    if center not in beads or len(beads) < 2:
        return None
    for axis in (0, 1):
        if all(p[1-axis] == center[1-axis] for p in beads):
            next_pos = min((p[axis] for p in beads if p[axis] > center[axis]), default=None)
            if next_pos is not None:
                delta = next_pos-center[axis]
                return _place(s, [(s.colors[color], 0 if axis else delta, delta if axis else 0),
                                  (beads, 0, 0)])


def _flank(s):
    if s.w < 2 or any(row[0] != s.g[0][0] or row[-1] != s.g[0][-1] for row in s.g):
        return None
    left, right = s.g[0][0], s.g[0][-1]
    if left != right and s.colors.keys() == {left, right}:
        objects = s.objects(8, True)
        directions = {obj[0]: -1 if s.g[obj[0][0]][obj[0][1]] == left else 1 for obj in objects}
        return _pack(s, objects, 1, directions)


def _straighten(s):
    """Push the upper rim of each slanted closed loop one cell to the right."""
    moves = []
    for part in s.objects(8, True):
        a, b, y, z = _box(part)
        if a+1 >= y or b+1 >= z:
            return None
        counts = Counter(r for r, _ in part)
        if (counts[a] < 2 or counts[a] != counts[y] or
                any(counts[r] != 2 for r in range(a+1, y))):
            return None
        for p in part:
            moves.append(([p], 0, int(p[0] != y and p[1] != z)))
    return _place(s, moves)


def _mirror_contact(s):
    """Slide the irregular shape up to a solid block, then imprint its mirror."""
    if len(s.colors) != 2:
        return None
    solid = []
    for key, points in s.colors.items():
        a, b, y, z = _box(points)
        if (y-a+1)*(z-b+1) == len(points):
            solid.append(key)
    if len(solid) != 1:
        return None
    key, = solid
    shape, = (v for color, v in s.colors.items() if color != key)
    fixed = s.colors[key]
    if len(shape) != len(fixed):
        return None
    box, dst = _box(shape), _box(fixed)
    options = []
    for axis in (0, 1):
        if box[axis+2] < dst[axis]:
            options.append((axis, dst[axis]-1-box[axis+2], 2*dst[axis]-1))
        elif box[axis] > dst[axis+2]:
            options.append((axis, dst[axis+2]+1-box[axis], 2*dst[axis+2]+1))
    if len(options) != 1:
        return None
    axis, delta, pivot = options[0]
    g = s.canvas(blank=True)
    for r, c in shape:
        u, v = (r, c+delta) if axis else (r+delta, c)
        i, j = (u, pivot-v) if axis else (pivot-u, v)
        if not s.inside(i, j) or not s.inside(u, v):
            return None
        g[u][v], g[i][j] = s.g[r][c], key
    return g


def _sliding_gate(s):
    """A projectile separates the halves of a wider rectangular obstacle."""
    if len(s.colors) != 3:
        return None
    outcomes = []
    for key, shot in s.colors.items():
        for dr, dc in _STEPS[:4]:
            axis = int(dr != 0)
            if not any(s.inside(r-dr, c-dc) and s.g[r-dr][c-dc] not in (s.bg, key) for r, c in shot):
                continue
            center = min(p[axis] for p in shot)+max(p[axis] for p in shot)
            span = max(p[axis] for p in shot)-min(p[axis] for p in shot)+1
            if span%2:
                continue
            for color, bar in s.colors.items():
                a, b, y, z = _box(bar)
                if color == key or len(bar) != (y-a+1)*(z-b+1):
                    continue
                lo, hi = min(p[axis] for p in bar), max(p[axis] for p in bar)
                if (lo+hi != center or hi-lo+1 <= span or
                        min(dr*r+dc*c for r, c in bar) <= max(dr*r+dc*c for r, c in shot)):
                    continue
                launcher, = (v for x, v in s.colors.items() if x not in (key, color))
                a, b, y, z = _box(shot)
                moves = [(launcher, 0, 0), (shot, -a if dr < 0 else s.h-1-y if dr else 0,
                                            -b if dc < 0 else s.w-1-z if dc else 0)]
                for p in bar:
                    shift = (-1 if 2*p[axis] < center else 1)*(span//2)
                    moves.append(([p], 0 if axis else shift, shift if axis else 0))
                result = _place(s, moves)
                if result:
                    outcomes.append(result)
    if len(outcomes) == 1:
        return outcomes[0]


def _push_off(s, key):
    """A single dot takes another's place and drives it off the end of a platform."""
    if len(s.colors) != 3 or len(s.colors.get(key, ())) != 1:
        return None
    points = [p[0] for x, p in s.colors.items() if x != key and len(p) == 1]
    if len(points) != 1:
        return None
    (u, v), = points
    (r, c), = s.colors[key]
    platform, = (p for p in s.colors.values() if len(p) > 1)
    a, b, y, z = _box(platform)
    if r != u or r != a-1 or not (b <= c <= z and b <= v <= z):
        return None
    target = b-1 if v < c else z+1
    return _place(s, [(platform, 0, 0), ([(r, c)], 0, v-c), (points, s.h-1-u, target-v)])


def _dock(s, key):
    """A body enters a corner bracket and exits the opposing one in the same lane."""
    if len(s.colors) != 2 or key not in s.colors:
        return None
    other, = (p for color, p in s.colors.items() if color != key)
    brackets = [p for p in s.objects(4, True) if s.g[p[0][0]][p[0][1]] == key]
    if len(brackets) != 2:
        return None
    a, b, y, z = _box(other)
    for axis, size in enumerate((s.h, s.w)):
        src, dst = sorted(map(_box, brackets), key=lambda box: box[axis])
        lateral = 1-axis
        if src[axis] or dst[axis+2] != size-1:
            continue
        if src[lateral+2]-src[lateral] != dst[lateral+2]-dst[lateral]:
            continue
        if src[lateral+2]-src[lateral] < 2 or src[axis+2]-src[axis] >= src[lateral+2]-src[lateral]:
            continue
        if all(src[lateral] < p[lateral] < src[lateral+2] for p in other):
            src, dst = dst, src
        if not all(dst[lateral] < p[lateral] < dst[lateral+2] for p in other):
            return None
        along = size-1-(z if axis else y) if src[axis] == 0 else -(b if axis else a)
        across = src[lateral]-dst[lateral]
        return _place(s, [(s.colors[key], 0, 0), (other, across if axis else along, along if axis else across)])


def _complete_block(s):
    """Join two complementary pieces at a corner to form a solid rectangle."""
    moves = []
    for color, points in s.colors.items():
        parts = [p for p in s.objects(4, True) if s.g[p[0][0]][p[0][1]] == color]
        if len(parts) == 1:
            moves.append((points, 0, 0))
            continue
        if len(parts) != 2:
            return None
        options = []
        for anchor, piece in (parts, parts[::-1]):
            a, b, y, z = _box(anchor)
            if a != 0 and y != s.h-1 or b != 0 and z != s.w-1:
                continue
            for h in range(y-a+1, s.h+1):
                w, rem = divmod(len(points), h)
                if rem or w > s.w or w < z-b+1:
                    continue
                r0, c0 = (0 if a == 0 else s.h-h), (0 if b == 0 else s.w-w)
                free = {(r, c) for r in range(r0, r0+h) for c in range(c0, c0+w)}-set(anchor)
                if free and _shape(piece) == _shape(free):
                    r, c, _, _ = _box(piece)
                    u, v, _, _ = _box(free)
                    options.append([(anchor, 0, 0), (piece, u-r, v-c)])
        if len(options) != 1:
            return None
        moves.extend(options[0])
    return _place(s, moves)


def _corner_magnets(s):
    """Snap isolated dots to the closest side of a like-colored corner rectangle."""
    moves = []
    for color, points in s.colors.items():
        bodies = [p for p in s.objects(4, True) if s.g[p[0][0]][p[0][1]] == color]
        rect = max(bodies, key=len)
        a, b, y, z = _box(rect)
        if (a == y or b == z or (y-a+1)*(z-b+1) != len(rect) or
                (a != 0 and y != s.h-1) or (b != 0 and z != s.w-1)):
            return None
        moves.append((rect, 0, 0))
        fixed = set(rect)
        for r, c in points:
            if (r, c) in fixed:
                continue
            u, v = max(a, min(r, y)), max(b, min(c, z))
            if abs(u-r) > abs(v-c):
                u += 1 if r > u else -1
            elif abs(u-r) < abs(v-c):
                v += 1 if c > v else -1
            else:
                return None
            moves.append(([(r, c)], u-r, v-c))
    return _place(s, moves)


def _compare_lines(s):
    """Route each dot according to whether it matches the reference across a divider."""
    walls = [(axis, i) for axis, lines in enumerate((s.g, zip(*s.g)))
             for i, row in enumerate(lines) if len(set(row)) == 1 and row[0] != s.bg]
    if len(walls) != 1:
        return None
    (axis, wall), = walls
    rows = _transpose(s.g) if axis else s.g
    if wall in (0, len(rows)-1):
        return None
    color = rows[wall][0]
    sides = [sign for sign in (-1, 1) if rows[wall+sign][0] == rows[wall+sign][-1] == color]
    if len(sides) != 1:
        return None
    side, = sides
    ref = rows[wall+side]
    out = [row[:] for row in rows]
    points = [(i, j, x) for i, row in enumerate(rows) if (wall-i)*side > 0
              for j, x in enumerate(row) if x != s.bg]
    if not points or len({j for _, j, _ in points}) != len(points):
        return None
    for i, j, x in points:
        out[i][j] = s.bg
        target = wall-side if ref[j] == x else (0 if side > 0 else len(rows)-1)
        out[target][j] = x
    return _transpose(out) if axis else out


def _slide_and_repaint(s, step):
    """Move the foreground, painting all exposed ground with a learned color."""
    dr, dc = step
    out = [[10]*s.w for _ in range(s.h)]
    for r, c in s.ink:
        if s.inside(r+dr, c+dc):
            out[r+dr][c+dc] = s.g[r][c]
    return out


def _turn_pairs(s, key):
    """Rotate each satellite a quarter turn about its nearest aligned pivot."""
    if len(s.colors) != 2 or key not in s.colors or len(s.colors[key])*2 != len(s.ink):
        return None
    if len(s.colors[key]) > 64:
        return None
    out = s.canvas(blank=True)
    available = set(s.colors[key])
    for i, j in s.colors[key]:
        out[i][j] = key
    # Resolve forced pairs first, then take the closest unambiguous alignment.
    moving, = (part for color, part in s.colors.items() if color != key)
    def links(p):
        r, c = p
        return sorted((abs(i-r)+abs(j-c), i, j) for i, j in available if r == i or c == j)
    for r, c in sorted(moving, key=lambda p: len(links(p))):
        options = links((r, c))
        if not options or len(options) > 1 and options[0][0] == options[1][0]:
            return None
        _, i, j = options[0]
        available.remove((i, j))
        u, v = i-c+j, j+r-i
        if s.inside(u, v):
            if out[u][v] != s.bg:
                return None
            out[u][v] = 10
    return out


def _collect_wall(s, key, absorb):
    """Collapse dots against a broken rail, or absorb their mass into a solid band."""
    if len(s.colors) != 2 or key not in s.colors:
        return None
    a, b, y, z = _box(s.colors[key])
    if absorb:
        if len(s.colors[key]) != (y-a+1)*(z-b+1) or (s.h == y-a+1) == (s.w == z-b+1):
            return None
        vertical = s.h == y-a+1
    else:
        if (a == y) == (b == z):
            return None
        vertical = b == z
    rows = s.g if vertical else _transpose(s.g)
    out = [[s.bg]*len(row) for row in rows]
    for line, row in zip(out, rows):
        bars = [j for j, x in enumerate(row) if x == key]
        if not bars:
            continue
        lo, hi = bars[0], bars[-1]
        line[lo:hi+1] = [key]*(hi-lo+1)
        for indices in (range(lo-1, -1, -1), range(hi+1, len(row))):
            dots = [row[j] for j in indices if row[j] != s.bg]
            if dots:
                if absorb:
                    for j in indices[:len(dots)]:
                        line[j] = key
                else:
                    line[indices[0]] = dots[0]
    return out if vertical else _transpose(out)


def _fissures(s, key):
    """A one-cell crack across a rectangle separates both halves by one step."""
    if len(s.colors) != 2 or key not in s.colors:
        return None
    moves = []
    for part in s.objects(4, False):
        a, b, y, z = _box(part)
        marks = [p for p in part if s.g[p[0]][p[1]] == key]
        if len(part) != (y-a+1)*(z-b+1) or not marks:
            return None
        options = [axis for axis, size in enumerate((z-b+1, y-a+1))
                   if len(marks) == len({p[1-axis] for p in marks}) == size]
        if len(options) != 1:
            return None
        axis, = options
        seam = {p[1-axis]:p[axis] for p in marks}
        for p in part:
            diff = p[axis]-seam[p[1-axis]]
            if diff:
                shift = 1 if diff > 0 else -1
                moves.append(([p], 0 if axis else shift, shift if axis else 0))
    return _place(s, moves)


def _edge_bars(s, key):
    """Double each short edge strip, then detach and recolor fully grown strips."""
    if len(s.colors) != 2 or key not in s.colors:
        return None
    a, b, y, z = _box(s.colors[key])
    if a == y and a in (0, s.h-1) and len(s.colors[key]) == s.w:
        rows, vertical, reverse = _transpose(s.g), True, a != 0
    elif b == z and b in (0, s.w-1) and len(s.colors[key]) == s.h:
        rows, vertical, reverse = s.g, False, b != 0
    else:
        return None
    other, = s.colors.keys()-{key}
    if len(rows[0]) < 3:
        return None
    out = []
    for row in rows:
        if reverse:
            row = row[::-1]
        n = row.count(other)
        if n > 2 or row[1:1+n] != [other]*n:
            return None
        line = [key]+[s.bg]*(len(row)-1)
        if n == 1:
            line[1:3] = [other]*2
        elif n == 2:
            line[-2:] = [key]*2
        out.append(line[::-1] if reverse else line)
    return _transpose(out) if vertical else out


def _through_gates(s, key):
    """A projectile replaces an equal target, marking gaps bounded on both sides."""
    if len(s.colors) != 3 or key not in s.colors:
        return None
    movers = s.colors[key]
    a, b, y, z = _box(movers)
    if len(movers) != (y-a+1)*(z-b+1):
        return None
    pairs = []
    for color, body in s.colors.items():
        if color == key or len(body) != len(movers) or _shape(body) != _shape(movers):
            continue
        u, v, i, j = _box(body)
        if a == u or b == v:
            pairs.append((color, body, (u, v, i, j)))
    if len(pairs) != 1:
        return None
    (target, body, (u, v, i, j)), = pairs
    gate, = s.colors.keys()-{key, target}
    out = s.canvas()
    for r, c in movers:
        out[r][c] = s.bg
    for r, c in body:
        out[r][c] = key
    if a == u:
        if a == 0 or y == s.h-1:
            return None
        for c in range(min(j, z)+1, max(b, v)):
            if s.g[a-1][c] == s.g[y+1][c] == gate:
                for r in range(a, y+1):
                    out[r][c] = 10
    else:
        if b == 0 or z == s.w-1:
            return None
        for r in range(min(i, y)+1, max(a, u)):
            if s.g[r][b-1] == s.g[r][z+1] == gate:
                for c in range(b, z+1):
                    out[r][c] = 10
    return out


def _draw_toward_marker(s, key):
    """A control dot on one edge draws all pixels toward it and marks the lane behind."""
    if len(s.colors) != 2 or len(s.colors.get(key, ())) != 1:
        return None
    (r, c), = s.colors[key]
    if int(r in (0, s.h-1))+int(c in (0, s.w-1)) != 1:
        return None
    axis = r in (0, s.h-1)
    ink, = s.colors.keys()-{key}
    towards_end = r == s.h-1 or c == s.w-1
    out = []
    for row in (_transpose(s.g) if axis else s.g):
        n = row.count(ink)
        marked = key in row
        result = ([key] if marked else [])+[ink]*n+([10]*n if marked else [])
        result = result[:len(row)]+[s.bg]*max(0, len(row)-len(result))
        out.append(result[::-1] if towards_end else result)
    return _transpose(out) if axis else out


def _compress_channel(s, key):
    """Center conserved ink on the midline between two rails that close around it."""
    if len(s.colors) != 2 or key not in s.colors:
        return None
    for axis, lines in enumerate((s.g, _transpose(s.g))):
        rails = [i for i, row in enumerate(lines) if row.count(key) == len(row)]
        if len(rails) == 2:
            break
    else:
        return None
    low, high = rails
    ink, = s.colors.keys()-{key}
    n = len(s.colors[ink])
    width = len(lines[0])
    if ((low+high)%2 or n > width or (width-n)%2 or
            any(not low < p[axis] < high for p in s.colors[ink])):
        return None
    mid = (low+high)//2
    crossing = [j for j in range(width) if all(row[j] == key for i, row in enumerate(lines)
                                               if i < low or i > high)]
    if len(crossing) != 1:
        return None
    out = [[s.bg]*width for _ in lines]
    for row in out:
        row[crossing[0]] = key
    out[mid-1], out[mid+1] = [key]*width, [key]*width
    start = (width-n)//2
    out[mid][start:start+n] = [ink]*n
    return _transpose(out) if axis else out


def _relay(s, key):
    """Project dots onto a pair of opposing rails, preserving relative row indices."""
    if len(s.colors) != 2 or key not in s.colors or s.w < 3:
        return None
    rails = [sorted(r for r, c in s.colors[key] if c == x) for x in (0, s.w-1)]
    if (len(rails[0]) != len(rails[1]) or len(rails[0])*2 != len(s.colors[key]) or
            any(not rows or rows[-1]-rows[0]+1 != len(rows) for rows in rails)):
        return None
    color, = s.colors.keys()-{key}
    out = s.canvas()
    for r, c in s.colors[color]:
        if (r in rails[0]) == (r in rails[1]) or c in (0, s.w-1):
            return None
        side = int(r in rails[1])
        other = r-rails[side][0]+rails[1-side][0]
        for j in (range(c+1, s.w-1) if side else range(1, c)):
            if s.g[r][j] != s.bg:
                return None
            out[r][j] = color
        out[r][c] = 10
        out[other] = [color if x == s.bg else x for x in out[other]]
    return out


def _transfer_group(s, pivot, key):
    """Copy a possibly disconnected motif using a common origin and target dots."""
    if len(s.colors) != 3 or len(s.colors.get(pivot, ())) != 1 or key not in s.colors or pivot == key:
        return None
    (u, v), = s.colors[pivot]
    ink, = s.colors.keys()-{pivot, key}
    targets = s.colors[key]
    if len(targets)*len(s.colors[ink]) > 2*s.w*s.h:
        return None
    out = s.canvas(blank=True)
    for r, c in targets:
        for i, j in s.colors[ink]:
            if not s.inside(r+i-u, c+j-v):
                return None
            out[r+i-u][c+j-v] = ink
    return out


def _overlay_line(s, key):
    """Connect a pair of marks with a line that changes color over obstacles."""
    if len(s.colors) != 2 or len(s.colors.get(key, ())) != 2:
        return None
    (a, b), (y, z) = s.colors[key]
    dy, dx = y-a, z-b
    if dy and dx and abs(dy) != abs(dx):
        return None
    n = max(abs(dy), abs(dx))
    out = s.canvas()
    for i in range(1, n):
        r, c = a+i*dy//n, b+i*dx//n
        out[r][c] = key if s.g[r][c] == s.bg else 10
    return out


def _beam(s, key, mirrors):
    """Trace a diagonal ray from the boundary, bouncing off designated solid edges."""
    beam = s.colors.get(key, ())
    if len(beam) < 2:
        return None
    barriers = {}
    for bar in s.objects(4, True):
        color = s.g[bar[0][0]][bar[0][1]]
        if color != key:
            a, b, y, z = _box(bar)
            if (a != y and b != z) or len(bar) != y-a+z-b+1:
                return None
            if color in mirrors:
                barriers.update((p, a == y) for p in bar)
    start = [p for p in beam if p[0] in (0, s.h-1) or p[1] in (0, s.w-1)]
    if len(start) != 1 or start[0] not in (beam[0], beam[-1]):
        return None
    if start[0] == beam[-1]:
        beam = beam[::-1]
    r, c = beam[0]
    dr, dc = beam[1][0]-r, beam[1][1]-c
    if abs(dr) != 1 or abs(dc) != 1 or any(p != (r+i*dr,c+i*dc) for i, p in enumerate(beam)):
        return None
    out = s.canvas()
    r, c = beam[-1]
    seen = set()
    while s.inside(r+dr, c+dc):
        state = r, c, dr, dc
        if state in seen:
            return None
        seen.add(state)
        hit = r+dr, c+dc
        if hit in barriers:
            if barriers[hit]:
                dr = -dr
            else:
                dc = -dc
        r, c = r+dr, c+dc
        if not s.inside(r, c):
            break
        out[r][c] = key
    return out


def _enter_blocks(s, key, absorb):
    """Slide touching dots to the centerline, or split the dots and remove their block."""
    if key not in s.colors or absorb not in s.colors or key == absorb:
        return None
    out = s.canvas(blank=True)
    markers = set(s.colors[key])
    hits = set()
    for body in s.objects(4, True):
        if body[0] in markers:
            continue
        color = s.g[body[0][0]][body[0][1]]
        a, b, y, z = _box(body)
        if (min(y-a, z-b) < 2 or (y-a)%2 or (z-b)%2
                or len(body) != (y-a+1)*(z-b+1)):
            return None
        if color == absorb:
            for r, c in body:
                out[r][c] = color
        for r, c in body:
            for dy, dx in _STEPS[:4]:
                pos = r+dy, c+dx
                if pos in markers:
                    if pos in hits:
                        return None
                    hits.add(pos)
                    if color == absorb:
                        out[(a+y)//2 if dy else r][(b+z)//2 if dx else c] = key
                    else:
                        out[r][c] = out[pos[0]][pos[1]] = key
    return out if hits == markers else None


def _sliding_period(s, *, vertical=False):
    """Continue a period cut off at the right and lower edges, one step ahead."""
    if len(s.colors) < 2 or not s.bounds:
        return None
    a, b, y, z = s.bounds
    if a or b or y == s.h-1 or z == s.w-1 or (y+1)*(z+1) != len(s.ink):
        return None
    rows = [row[:z+1] for row in s.g[:y+1]]
    sy = next((n for n in range(1, len(rows)//2+1) if rows[n:] == rows[:-n]), None)
    sx = next((n for n in range(1, (z+1)//2+1)
               if all(row[n:] == row[:-n] for row in rows)), None)
    if sy and sx:
        dy, dx = (1, 0) if vertical else (0, 1)
        return [[rows[(r+dy)%sy][(c+dx)%sx] for c in range(s.w)] for r in range(s.h)]


def _join_centers(s):
    """Exchange a line and a set of repeated symbols, connecting their centers."""
    if len(s.colors) != 2:
        return None
    parts = s.objects(8, True)
    if not 3 <= len(parts) <= 20:
        return None
    options = [p for p in parts if len(p) == len(s.colors[s.g[p[0][0]][p[0][1]]])]
    if len(options) != 1:
        return None
    line, = options
    ink = s.g[line[0][0]][line[0][1]]
    mark, = s.colors.keys()-{ink}
    if len(line) < 2:
        return None
    ends = min(line), max(line)
    (a, b), (y, z) = ends
    dy, dx = (y-a)//(len(line)-1), (z-b)//(len(line)-1)
    if {(a+i*dy, b+i*dx) for i in range(len(line))} != set(line):
        return None
    centers, template = [], None
    for part in parts:
        if part is line:
            continue
        a, b, y, z = _box(part)
        if (y-a)%2 or (z-b)%2:
            return None
        i, j = (a+y)//2, (b+z)//2
        shape = {(r-i, c-j) for r, c in part}
        if template is not None and template != shape:
            return None
        centers.append((i, j))
        template = shape
    out = s.canvas(blank=True)
    for k, (r, c) in enumerate(centers):
        for i, j in centers[:k]:
            dy, dx = i-r, j-c
            if dy and dx and abs(dy) != abs(dx):
                return None
            n = max(abs(dy), abs(dx))
            for t in range(n+1):
                out[r+t*dy//n][c+t*dx//n] = ink
    for r, c in ends:
        for i, j in template:
            if not s.inside(r+i, c+j) or out[r+i][c+j] == ink:
                return None
            out[r+i][c+j] = mark
    return out


def _junctions(s, key, rings):
    """Project rays across parallel lines and frame each crossing with a square."""
    if len(s.colors) != 2 or key not in s.colors or min(s.h, s.w) < 3:
        return None
    marker, = s.colors.keys()-{key}
    anchors = []
    for axis, rows in enumerate((s.g, _transpose(s.g))):
        walls = [i for i, row in enumerate(rows) if all(x == key or rings and x == marker for x in row)]
        if walls:
            anchors.append((axis, rows, walls))
    if len(anchors) != 1:
        return None
    (axis, rows, walls), = anchors
    height, width = len(rows), len(rows[0])
    if not 0 < walls[0] <= walls[-1] < height-1:
        return None
    out = [row[:] for row in rows]
    paths = set()
    if rings:
        for part in s.objects(4, True):
            if s.g[part[0][0]][part[0][1]] != marker:
                continue
            a, b, y, z = _box(part)
            if len(part) != 8 or y-a != 2 or z-b != 2 or s.g[a+1][b+1] != key:
                return None
            r, c = (b+1, a+1) if axis else (a+1, b+1)
            if r not in walls:
                return None
            for i in range(height):
                if rows[i][c] == s.bg:
                    out[i][c] = 10
            paths.update((i, c) for i in walls if rows[i][c-1] != marker)
    else:
        for r, c in s.colors[marker]:
            if axis:
                r, c = c, r
            if c in (0, width-1):
                return None
            for step in (-1, 1):
                wall = next((i for i in range(r+step, height if step > 0 else -1, step) if i in walls), None)
                if wall is not None:
                    paths.add((wall, c))
                    for i in range(r, wall+step, step):
                        out[i][c] = marker
    for r, c in paths:
        for dr, dc in _STEPS:
            out[r+dr][c+dc] = 10 if rings else key
    return _transpose(out) if axis else out


def _link_blocks(s):
    """Run a stem from each hollow cross to the matching block, widening at contact."""
    out = s.canvas()
    for color in s.colors:
        parts = [part for part in s.objects(4, True) if s.g[part[0][0]][part[0][1]] == color]
        blocks = [part for part in parts if len(part) > 1]
        if len(blocks) != 1 or len(parts) < 2:
            return None
        block, = blocks
        a, b, y, z = _box(block)
        if a == y or b == z or len(block) != (y-a+1)*(z-b+1):
            return None
        for part in parts:
            if part is block:
                continue
            (r, c), = part
            u, v = max(a, min(r, y)), max(b, min(c, z))
            if (u != r) == (v != c):
                return None
            n = abs(u-r)+abs(v-c)
            dr, dc = (u-r)//n, (v-c)//n
            line = {(r+i*dr, c+i*dc) for i in range(1, n)}
            line.update((r+i, c+j) for i, j in _STEPS[:4])
            line.update((u-dr+k*dc, v-dc+k*dr) for k in (-1, 1))
            for i, j in line:
                if s.inside(i, j):
                    if out[i][j] not in (s.bg, color):
                        return None
                    out[i][j] = color
            out[r][c] = s.bg
    return out


def _parallel_diagonals(s, marker):
    """Draw a parallel two cells beyond each adjoining triangular marker."""
    if len(s.colors) != 2 or marker not in s.colors:
        return None
    key, = s.colors.keys()-{marker}
    if len(s.colors[key]) < 2:
        return None
    for sign in (-1, 1):
        offsets = {c-sign*r for r, c in s.colors[key]}
        if len(offsets) == 1:
            break
    else:
        return None
    offset, = offsets
    if sum(0 <= offset+sign*r < s.w for r in range(s.h)) != len(s.colors[key]):
        return None
    levels = Counter(c-sign*r-offset for r, c in s.colors[marker])
    for side in (-1, 1):
        width = max((k*side for k in levels if k*side > 0), default=0)
        if width:
            if any(levels[k*side] != width+1-k for k in range(1, width+1)):
                return None
            offsets.add(offset+side*(width+2))
    return [[key if c-sign*r in offsets else s.bg for c in range(s.w)] for r in range(s.h)]


def _cross_squares(s):
    """Extend the center axes of solid squares, interrupting them where colors cross."""
    rows, cols = {}, {}
    for color, points in s.colors.items():
        if len(points) < 9:
            continue
        for r, c in points:
            if not (0 < r < s.h-1 and 0 < c < s.w-1):
                continue
            if all(s.g[r+i][c+j] == color for i, j in _STEPS):
                if r in rows or c in cols:
                    return None
                rows[r] = cols[c] = color
    if not rows:
        return None
    out = s.canvas()
    for r in range(s.h):
        for c in range(s.w):
            if r in rows and c in cols and rows[r] != cols[c]:
                out[r][c] = s.bg
            else:
                out[r][c] = rows.get(r, cols.get(c, out[r][c]))
    return out


def _paint_motion(engine, pairs):
    engine.offer('link hollow crosses to matching blocks', 7, _link_blocks)
    if all(any(len(p) >= 9 for p in s.colors.values()) for s, _ in pairs):
        engine.offer('extend axes of solid squares and clear crossings', 6, _cross_squares)
    common = set.intersection(*(set(s.colors) for s, _ in pairs))
    fixed = {key for key in common if all(all(target[r][c] == key for r, c in s.colors[key])
                                          for s, target in pairs)}
    if fixed and all(len(s.colors) >= 2 for s, _ in pairs):
        mirrors = {x for s, _ in pairs for x in s.colors}
        mirrors = {x for x in mirrors if all(all(target[r][c] == x for r, c in s.colors.get(x, ()))
                                             for s, target in pairs)}
        for key in sorted(fixed):
            if all(len(s.colors[key]) >= 2 for s, _ in pairs):
                engine.offer(f'trace diagonal ray of {key} off mirrors {sorted(mirrors-{key})}', 6,
                             lambda s: _beam(s, key, mirrors-{key}))
    if all(2 <= len(s.colors) <= 3 for s, _ in pairs):
        for key in sorted(common):
            for absorb in sorted(common-{key}):
                engine.offer(f'move dots of {key} into blocks of {absorb} and split on others', 6,
                             lambda s: _enter_blocks(s, key, absorb))
    if all(len(s.colors) == 2 for s, _ in pairs):
        engine.offer('swap line endpoints and repeated symbols, connect their centers', 7, _join_centers)
        for marker in sorted(common):
            engine.offer(f'draw parallels beyond triangles of {marker}', 6,
                         lambda s: _parallel_diagonals(s, marker))
        for key in sorted(common):
            for rings in (False, True):
                engine.offer(f'project onto lines of {key}, from rings={rings}', 6,
                             lambda s: _junctions(s, key, rings), recolor='marks')
            engine.offer(f'join dots of {key} and repaint crossings', 5,
                         lambda s: _overlay_line(s, key), recolor='marks')
            engine.offer(f'turn marked pairs around {key} and repaint', 6,
                         lambda s: _turn_pairs(s, key), recolor='marks')
            engine.offer(f'collapse dots against rail of {key}', 5, lambda s: _collect_wall(s, key, False))
            engine.offer(f'absorb dots into band of {key}', 5, lambda s: _collect_wall(s, key, True))
            engine.offer(f'separate bodies at fissures of {key}', 6, lambda s: _fissures(s, key))
            engine.offer(f'grow and release strips against edge of {key}', 6, lambda s: _edge_bars(s, key))
            engine.offer(f'relay lines between paired rails of {key}', 6,
                         lambda s: _relay(s, key), recolor='marks')
            engine.offer(f'pack against edge marker {key} and paint its trail', 5,
                         lambda s: _draw_toward_marker(s, key), recolor='marks')
            engine.offer(f'press rails of {key} around centered line', 6,
                         lambda s: _compress_channel(s, key))
    if all(len(s.colors) == 3 for s, _ in pairs):
        for key in sorted(common):
            for pivot in sorted(common-{key}):
                if all(len(s.colors[pivot]) == 1 for s, _ in pairs):
                    engine.offer(f'copy motif from origin {pivot} to dots of {key}', 6,
                                 lambda s: _transfer_group(s, pivot, key))
            engine.offer(f'pass {key} through parallel gates to the matching target', 6,
                         lambda s: _through_gates(s, key), recolor='marks')
    if all(all(s.bg not in row for row in target) for s, target in pairs):
        engine.offer('continue repeating rectangle one column ahead', 5, _sliding_period)
        engine.offer('continue repeating rectangle one row ahead', 6, lambda s: _sliding_period(s, vertical=True))
        for step in _STEPS[:4]:
            engine.offer(f'translate one step along {step} and repaint background', 4,
                         lambda s: _slide_and_repaint(s, step), recolor='marks')


def _rearrangements(engine, pairs):
    engine.offer('reverse colors along a nonbranching path', 2, _reverse_path)
    engine.offer('reverse both halves of a line', 3, _halves)
    engine.offer('rotate each straight bar around its midpoint', 4, lambda s: _spin(s, True))
    engine.offer('counterrotate odd and even offsets of square objects', 6, lambda s: _spin(s, False))
    engine.offer('group colors at matching left and right borders', 4, _flank)
    engine.offer('draw vertical counts by increasing color', 4, _histogram)
    # The bottom row can name a fixed ordering independent of pigment IDs.
    scene, target = pairs[0]
    order = tuple(x for x in target[-1] if x != scene.bg)
    if (len(order) == len(set(order)) and order != tuple(sorted(order))
            and all(s.colors.keys() == set(order) for s, _ in pairs)):
        engine.offer('draw vertical counts by shared palette order', 5, lambda s: _histogram(s, order))
    engine.offer('pack centered pyramid at bottom', 5, _pyramid)
    engine.offer('straighten slanted rims to the right', 5, _straighten)
    engine.offer('fit detached pieces into a solid block in a corner', 6, _complete_block)
    engine.offer('snap dots to the nearest side of their corner block', 6, _corner_magnets)
    if all(len(s.colors) == 2 for s, _ in pairs):
        engine.offer('mirror a shape into a solid block on contact', 6, _mirror_contact)
    if all(len(s.colors) == 3 for s, _ in pairs):
        engine.offer('shoot through a sliding gate', 7, _sliding_gate)
        for key in sorted(set.intersection(*(set(s.colors) for s, _ in pairs))):
            engine.offer(f'push a dot off a platform with {key}', 6, lambda s: _push_off(s, key))
    engine.offer('send mismatches across divider to opposite edge', 6, _compare_lines)
    if all(1 < len(s.objects(4, True)) <= 100 for s, _ in pairs):
        engine.offer('frames rise and other objects sink', 5, lambda s: _settle(s, 'frames'))
        for n in range(2, 6):
            engine.offer(f'objects with area at least {n} sink', 5, lambda s: _settle(s, n))
    if any(len(s.colors) > 1 for s, _ in pairs):
        for axis, label in enumerate(('rows', 'columns')):
            engine.offer(f'reverse {label} per color', 4, lambda s: _reflect_colors(s, axis))
            for sign in (-1, 1):
                engine.offer(f'shift adjoining pairs of {label} in opposite directions, first {sign}', 6,
                             lambda s: _opposing(s, axis, sign))
    for axis in (0, 1):
        for bottom in (False, True):
            _learn_wave(engine, pairs, axis, bottom)
    anchors = set.intersection(*({x for x, points in s.colors.items()
                                  if all(answer[r][c] == x for r, c in points)} for s, answer in pairs))
    if not anchors:
        return
    for diagonal in (False, True):
        engine.offer(f'pull aligned points to {sorted(anchors)}, diagonal={diagonal}', 5+diagonal,
                     lambda s: _nearest(s, anchors, diagonal))
        engine.offer(f'pull points to nearest block of {sorted(anchors)}, corners={diagonal}', 6+diagonal,
                     lambda s: _attract(s, anchors, diagonal))
    engine.offer(f'approach blocks of {sorted(anchors)} diagonally until first contact', 8,
                 lambda s: _attract(s, anchors, True, diagonal_first=True))
    for key in sorted(anchors):
        engine.offer(f'push touching objects from {key} to edge', 5, lambda s: _push(s, key))
        engine.offer(f'reflect across paired brackets of {key}', 5, lambda s: _swap_sides(s, key))
        if all(len(s.colors) == 2 for s, _ in pairs):
            engine.offer(f'move ring to next bead of line {key}', 5, lambda s: _move_ring(s, key))
            engine.offer(f'drop and swap sides, preserving {key}', 5, lambda s: _dock(s, key))
        for axis, label in enumerate(('top', 'left')):
            engine.offer(f'align at {label} edge of color {key}', 5,
                         lambda s: _anchor_alignment(s, key, axis))


def infer_dynamics(engine, pairs):
    if not all(s.ink for s, _ in pairs):
        return
    infer_charts(engine, pairs)
    infer_transfers(engine, pairs)
    _paint_motion(engine, pairs)
    exact = True
    for s, out in pairs:
        counts = Counter(x for row in out for x in row if x != s.bg)
        if any(n > len(s.colors.get(x, ())) for x, n in counts.items()):
            return
        exact &= sum(counts.values()) == len(s.ink)
    for axis, label in enumerate(('rows', 'columns')):
        for bottom in (False, True):
            for slope in (-1, 1):
                engine.offer(f'shear {label} by {slope}, from last={bottom}', 5,
                             lambda s: _slide_rows(s, axis, bottom, slope=slope))
    engine.offer('sort objects by area along bottom, drop framing border', 5, _arrange)
    infer_assembly(engine, pairs, exact)
    if exact:
        _rearrangements(engine, pairs)
