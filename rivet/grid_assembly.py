"""Bounded placement of pieces, markers and frames in a shared coordinate system."""
from collections import Counter
from functools import partial
from itertools import groupby

from .grid_motion import _place
from .grid_search import _box, _crop, _GEOMETRY, _groups, _shape, _transpose


def _frames(s):
    """Yield closed rectangular perimeters with any unpainted interior."""
    for part in s.objects(4, True):
        if len(part) < 8:
            continue
        a, b, y, z = _box(part)
        if a+1 >= y or b+1 >= z or len(part) < 2*(y-a+z-b) or len(part) == (y-a+1)*(z-b+1):
            continue
        if sum(r in (a, y) or c in (b, z) for r, c in part) == 2*(y-a+z-b):
            yield part, (a, b, y, z)


def _fill_pieces(s, drop, tick):
    """Fill holes without rotations. Only accept a single unambiguous coloring."""
    frames = list(_frames(s))
    if not frames:
        return None
    holes = {(r, c) for _, (a, b, y, z) in frames
             for r in range(a+1, y) for c in range(b+1, z) if s.g[r][c] == s.bg}
    if not holes or len(holes) > 160:
        return None
    fixed = {part[0] for part, _ in frames}
    pieces = [part for part in s.objects(4, True)
              if part[0] not in fixed and s.g[part[0][0]][part[0][1]] not in drop]
    if not 1 <= len(pieces) <= 36:
        return None
    g = s.canvas()
    for color in drop:
        for r, c in s.colors.get(color, ()):
            g[r][c] = s.bg
    # Extra pieces can remain in place only with a unique exact shape match.
    if sum(map(len, pieces)) != len(holes):
        available = {}
        for part in pieces:
            available.setdefault(_shape(part), []).append(part)
        for hole in _groups(s.g, sorted(holes), 4, False):
            options = available.pop(_shape(hole), [])
            if len(options) > 1:
                options = [part for part in options if len(part) == len(s.colors[s.g[part[0][0]][part[0][1]]])]
            if len(options) != 1:
                return None
            part, = options
            ink = s.g[part[0][0]][part[0][1]]
            for r, c in part:
                g[r][c] = s.bg
            for r, c in hole:
                g[r][c] = ink
        return g
    # Multiple pieces can touch in one cavity. A top-left remaining cell must be
    # occupied by the first cell of a piece, limiting the branching factor.
    inventory = Counter()
    for part in pieces:
        r, c = min(part)
        shape = tuple(sorted((u-r, v-c) for u, v in part))
        inventory[(s.g[r][c], shape)] += 1
        for u, v in part:
            g[u][v] = s.bg
    visits = 0
    answers = set()

    def cover(free):
        nonlocal visits
        visits += 1
        if visits > 512 or len(answers) > 1:
            return
        if visits % 16 == 0:
            tick()
        if not free:
            answers.add(tuple(map(bytes, g)))
            return
        r, c = min(free)
        for key, count in inventory.items():
            ink, shape = key
            if not count or len(shape) > len(free):
                continue
            positions = {(r+u, c+v) for u, v in shape}
            if not positions <= free:
                continue
            for u, v in positions:
                g[u][v] = ink
            inventory[key] -= 1
            cover(free-positions)
            inventory[key] += 1
            if visits > 512 or len(answers) > 1:
                return

    cover(holes)
    if visits <= 512 and len(answers) == 1:
        return list(map(list, answers.pop()))


def _checker(s, *, bottom=False, right=False):
    """Assign each scattered color to a frame by the number of alternating slots."""
    frames = list(_frames(s))
    if not frames:
        return None
    fixed = {p for part, _ in frames for p in part}
    free = Counter(s.g[r][c] for r, c in s.ink if (r, c) not in fixed)
    if len(free) != len(frames):
        return None
    g = s.canvas(blank=True)
    for r, c in fixed:
        g[r][c] = s.g[r][c]
    for _, (a, b, y, z) in frames:
        i, j = y if bottom else a, z if right else b
        slots = [(r, c) for r in range(a+1, y) for c in range(b+1, z) if (r+c-i-j)%2 == 0]
        candidates = [x for x, n in free.items() if n == len(slots)]
        if len(candidates) != 1:
            return None
        color, = candidates
        del free[color]
        for r, c in slots:
            if g[r][c] != s.bg:
                return None
            g[r][c] = color
    return g


def _corners(s):
    """Send each mark inside a frame to the opposite exterior corner."""
    g = s.canvas()
    for _, (a, b, y, z) in _frames(s):
        if y-a < 3 or z-b < 3:
            return None
        for r, u in ((a+1, y+1), (y-1, a-1)):
            for c, v in ((b+1, z+1), (z-1, b-1)):
                if s.g[r][c] == s.bg:
                    continue
                if not s.inside(u, v) or g[u][v] != s.bg:
                    return None
                g[u][v], g[r][c] = s.g[r][c], s.bg
    return g


def _center_cells(s, key):
    """Use a regular Cartesian grid of dots as vertices, extending past the last dot."""
    dots = s.colors.get(key, ())
    if len(dots) < 4:
        return None
    rows, cols = [sorted(set(values)) for values in zip(*dots)]
    if min(len(rows), len(cols)) < 2 or len(rows)*len(cols) != len(dots):
        return None
    sy, sx = rows[1]-rows[0], cols[1]-cols[0]
    if (min(sy, sx) < 3 or rows != list(range(rows[0], rows[-1]+1, sy)) or
            cols != list(range(cols[0], cols[-1]+1, sx))):
        return None
    moves = [(dots, 0, 0)]
    for part in s.objects(4, True):
        if s.g[part[0][0]][part[0][1]] == key:
            continue
        a, b, y, z = _box(part)
        r, c = a-(a-rows[0])%sy, b-(b-cols[0])%sx
        if a == r or b == c or y >= r+sy or z >= c+sx:
            return None
        moves.append((part, r+(sy-y+a)//2-a, c+(sx-z+b)//2-b))
    return _place(s, moves)


def _band_pack(s, ink, left, right):
    """Recover the two supporting bands from unobscured rows or columns."""
    for vertical in (False, True):
        lines = _transpose(s.g) if vertical else s.g
        bases = [set(row)-{ink} for row in lines]
        if all(len(x) == 1 and x <= {left, right} for x in bases):
            break
    else:
        return None
    bases = [next(iter(x)) for x in bases]
    result = []
    for r, row in enumerate(s.g):
        surface = bases if vertical else [bases[r]]*s.w
        out = []
        for color, group in groupby(zip(surface, row), key=lambda p: p[0]):
            values = [v for _, v in group]
            n = values.count(ink)
            bar = [ink]*n + [color]*(len(values)-n)
            out.extend(bar if color == left else bar[::-1])
        result.append(out)
    return result


def _tracks(s, step):
    """Use the color of a straight rail as a destination, including open-corner walls."""
    tracks, fixed = {}, set()
    for axis, lines in enumerate((s.g, _transpose(s.g))):
        if len(lines) < 3 or len(lines[0]) < 4:
            return None
        for i, row in enumerate(lines):
            lo = 1 if i in (0, len(lines)-1) and row[0] == row[-1] == s.bg else 0
            bar = row[lo:len(row)-lo]
            if bar[0] == s.bg or len(set(bar)) != 1:
                continue
            if bar[0] in tracks:
                return None
            tracks[bar[0]] = (axis, i)
            fixed.update((j, i) if axis else (i, j) for j in range(lo, len(row)-lo))
    if not tracks:
        return None
    moves = [(fixed, 0, 0)]
    for p in s.ink:
        if p in fixed:
            continue
        ink = s.g[p[0]][p[1]]
        if ink not in tracks:
            if step:
                moves.append(([p], 0, 0))
            continue
        axis, dest = tracks[ink]
        delta = dest-p[axis]
        sign = (delta > 0) - (delta < 0)
        shift = sign if step and abs(delta) > 1 else delta-sign
        moves.append(([p], 0 if axis else shift, shift if axis else 0))
    return _place(s, moves)


def _marked_cross(s):
    """A corner marker pushes both axes away by its area."""
    if len(s.colors) != 2:
        return None
    for color, part in s.colors.items():
        if len(part) != s.h+s.w-1:
            continue
        rows = [r for r, row in enumerate(s.g) if row.count(color) == s.w]
        cols = [c for c, row in enumerate(zip(*s.g)) if row.count(color) == s.h]
        if len(rows) != 1 or len(cols) != 1:
            continue
        marks, = (points for x, points in s.colors.items() if x != color)
        corners = [(r, c) for r, c in marks if r in (0, s.h-1) and c in (0, s.w-1)]
        if len(corners) != 1:
            return None
        (a, b), = corners
        y, z = rows[0]+(-1 if a else 1)*len(marks), cols[0]+(-1 if b else 1)*len(marks)
        if s.inside(y, z):
            return [[color if r == y or c == z else s.bg for c in range(s.w)] for r in range(s.h)]


def _bands(lines, separator):
    """Return ranges of equal-width panels, with optional separators at the edges."""
    bands = []
    for solid, group in groupby(enumerate(lines), key=lambda p: all(x == separator for x in p[1])):
        if not solid:
            bands.append([i for i, _ in group])
    if bands and len({len(g) for g in bands}) == 1:
        return bands


def _order_panels(s, key, descending=False):
    ys, xs = _bands(s.g, s.bg), _bands(zip(*s.g), s.bg)
    if not ys or not xs or not 2 <= len(ys)*len(xs) <= 64:
        return None
    panels = [(rows, cols) for rows in ys for cols in xs]
    pieces = [[[s.g[r][c] for c in cols] for r in rows] for rows, cols in panels]
    if key == 'direction':
        if len(ys) != 3 or len(xs) != 3:
            return None
        counts = Counter(x for piece in pieces for row in piece for x in row)
        base = counts.most_common(1)[0][0]
        ranked = {}
        for piece in pieces:
            marks = [(r, c) for r, row in enumerate(piece) for c, x in enumerate(row) if x != base]
            if not marks:
                return None
            a, b, y, z = _box(marks)
            dr, dc = a+y+1-len(piece), b+z+1-len(piece[0])
            rank = ((dr > 0)-(dr < 0), (dc > 0)-(dc < 0))
            if rank in ranked:
                return None
            ranked[rank] = piece
        pieces = [ranked[k] for k in sorted(ranked)]
    else:
        def score(piece):
            if key == 'area':
                return sum(x != s.bg for row in piece for x in row)
            return sum(row.count(key) for row in piece)
        pieces.sort(key=score, reverse=descending)
        if len(ys) > 1 and len(xs) > 1:
            # Read the bar chart left to right, starting at its bottom row.
            panels = [(rows, cols) for rows in reversed(ys) for cols in xs]
    out = s.canvas()
    for (rows, cols), piece in zip(panels, pieces):
        for r, row in zip(rows, piece):
            out[r][cols[0]:cols[-1]+1] = row
    return out


def _stack_by_color(s):
    """Read objects from left to right, stacking like colors from the floor."""
    groups = {}
    parts = sorted(s.objects(4, True), key=lambda part: min(c for _, c in part))
    if not 2 <= len(parts) <= 48:
        return None
    for part in parts:
        groups.setdefault(s.g[part[0][0]][part[0][1]], []).append(part)
    moves, col = [], 0
    for pieces in groups.values():
        bottom, width = s.h-1, 0
        for part in pieces:
            a, b, y, z = _box(part)
            width = max(width, z-b+1)
            moves.append((part, bottom-y, col-b))
            bottom -= y-a+2
        col += width+1
    return _place(s, moves)


def _bar_permutation(s, shift):
    """Cycle the heights of a histogram and its palette in opposite directions."""
    bars = []
    for j, col in enumerate(zip(*s.g)):
        ink = [x for x in col if x != s.bg]
        if not ink:
            continue
        if len(set(ink)) != 1 or tuple(ink) != col[-len(ink):]:
            return None
        bars.append((j, ink[0], len(ink)))
    if len(bars) < 2:
        return None
    out = s.canvas(blank=True)
    for i, (col, _, _) in enumerate(bars):
        color = bars[(i-shift)%len(bars)][1]
        for r in range(s.h-bars[(i+shift)%len(bars)][2], s.h):
            out[r][col] = color
    return out


def infer_charts(engine, pairs):
    if all(len(s.colors) > 1 and {x for row in out for x in row} <= s.colors.keys() | {s.bg}
           for s, out in pairs):
        for shift in (-1, 1):
            engine.offer(f'cycle bar heights by {-shift} and colors by {shift}', 5,
                         lambda s: _bar_permutation(s, shift))


def _draw(g, s, pixels):
    for r, c, x in pixels:
        if not s.inside(r, c) or g[r][c] not in (s.bg, x):
            return None
        g[r][c] = x
    return g


def _copy_marked(s, how):
    """Copy a template to isolated points using its center or a common landmark."""
    figures, dots = [], []
    for part in s.objects(8, False):
        if len(part) == 1:
            dots.append(part[0])
        else:
            figures.append(part)
    if not dots or not figures or len(figures) > 12 or len(dots) > 48:
        return None
    if how == 'center' and len(figures) != 1:
        return None
    out = s.canvas(blank=how == 'move')
    for r, c in dots:
        out[r][c] = s.bg
    matched = False
    for part in figures:
        if how == 'center':
            a, b, y, z = _box(part)
            if (y-a)%2 or (z-b)%2:
                return None
            u, v = (a+y)//2, (b+z)//2
            targets = dots
        else:
            colors = {s.g[r][c] for r, c in dots}
            marks = [(r, c) for r, c in part if s.g[r][c] in colors]
            if len(marks) != 1:
                return None
            (u, v), = marks
            targets = [(r, c) for r, c in dots if s.g[r][c] == s.g[u][v]]
        for r, c in targets:
            pixels = ((r+i-u, c+j-v, s.g[i][j]) for i, j in part
                      if how != 'hollow' or (i, j) != (u, v))
            if not _draw(out, s, pixels):
                return None
            matched = True
    return out if matched else None


def _stamp_across_wall(s, axis):
    """The isolated block behind a divider supplies a template for all marked cells."""
    rows = _transpose(s.g) if axis else s.g
    walls = [i for i, row in enumerate(rows) if len(set(row)) == 1 and row[0] != s.bg]
    if len(walls) != 1 or walls[0] in (0, len(rows)-1):
        return None
    wall, = walls
    parts = [p for p in s.objects(8, False) if all(pt[axis] != wall for pt in p)]
    dots = [p[0] for p in parts if len(p) == 1]
    if not dots or len(dots) > 48 or not (all(p[axis] > wall for p in dots) or
                                         all(p[axis] < wall for p in dots)):
        return None
    src = [(r, c) for r, c in s.ink if ((r, c)[axis]-wall)*(dots[0][axis]-wall) < 0]
    if not src or len(src)*len(dots) > s.h*s.w:
        return None
    a, b, y, z = _box(src)
    if (y-a)%2 or (z-b)%2:
        return None
    u, v = (a+y)//2, (b+z)//2
    out = s.canvas()
    for r, c in dots:
        out[r][c] = s.bg
        if not _draw(out, s, ((r+i-u, c+j-v, s.g[i][j]) for i, j in src)):
            return None
    return out


def _swap_glyphs(s):
    """Exchange two motifs with equal extents at every occurrence."""
    parts = s.objects(8, True)
    if len(s.colors) != 2 or len(parts) > 64:
        return None
    glyphs = {}
    for p in parts:
        x = s.g[p[0][0]][p[0][1]]
        shape = _shape(p)
        if glyphs.setdefault(x, shape) != shape:
            return None
    if len(set(glyphs.values())) != 2 or len({_box(shape) for shape in glyphs.values()}) != 1:
        return None
    out = s.canvas(blank=True)
    for p in parts:
        x, = glyphs.keys()-{s.g[p[0][0]][p[0][1]]}
        r, c, _, _ = _box(p)
        if not _draw(out, s, ((r+i, c+j, x) for i, j in glyphs[x])):
            return None
    return out


def _rigid_markers(s, tick):
    """Move decorated shapes to matching constellations of colored landmarks."""
    parts = s.objects(8, False)
    if not 2 <= len(parts) <= 40 or not 3 <= len(s.colors) <= 8:
        return None
    sources = []
    targets = {}
    for part in parts:
        counts = Counter(s.g[r][c] for r, c in part)
        if len(counts) >= 3 and sum(n > 1 for n in counts.values()) == 1:
            body = max(counts, key=counts.get)
            marks = {x for x in counts if x != body}
            sources.append((part, marks))
        else:
            for r, c in part:
                targets.setdefault(s.g[r][c], set()).add((r, c))
    if not 1 <= len(sources) <= 8 or not targets or sum(map(len, targets.values())) > 48:
        return None
    out = s.canvas(blank=True)
    for part, marks in sources:
        if not marks <= targets.keys():
            return None
        anchor = min(marks, key=lambda x: (len(targets[x]), x))
        tile = _crop(s.g, _box(part))
        if sum(x != s.bg for row in tile for x in row) != len(part):
            return None
        possible = set()
        for _, transform in _GEOMETRY:
            tick()
            pixels = [(i, j, x) for i, row in enumerate(transform(tile)) for j, x in enumerate(row) if x != s.bg]
            u, v = next((i, j) for i, j, x in pixels if x == anchor)
            for a, b in targets[anchor]:
                if all((a+i-u, b+j-v) in targets[x] for i, j, x in pixels if x in marks):
                    possible.add(tuple((a+i-u, b+j-v, x) for i, j, x in pixels))
        if len(possible) != 1:
            return None
        placement = possible.pop()
        if not _draw(out, s, placement):
            return None
        for r, c, x in placement:
            if x in marks:
                targets[x].remove((r, c))
    if not any(targets.values()):
        return out


def _ring_to_cross(s):
    out = s.canvas()
    found = False
    for part, (a, b, y, z) in _frames(s):
        if (y-a)%2 or (z-b)%2 or len(part) != 2*(y-a+z-b):
            continue
        found = True
        for r in range(a, y+1):
            for c in range(b, z+1):
                out[r][c] = 10 if 2*r == a+y or 2*c == b+z else s.bg
    return out if found else None


def _frame_interior(s):
    out = s.canvas(blank=True)
    found = False
    for _, (a, b, y, z) in _frames(s):
        found = True
        for r in range(a+1, y):
            out[r][b+1:z] = [10]*(z-b-1)
    return out if found else None


def _fill_from_sample(s):
    frames = list(_frames(s))
    if len(frames) != 1:
        return None
    (frame, (a, b, y, z)), = frames
    points = sorted(set(s.ink)-set(frame))
    if not points:
        return None
    u, v, i, j = _box(points)
    if i-u >= y-a-1 or j-v >= z-b-1:
        return None
    color = s.g[u][points[0][1]]
    if any(s.g[r][c] != color for r, c in points):
        return None
    full = len(points) == (i-u+1)*(j-v+1)
    rows, cols = Counter(r for r, _ in points), Counter(c for _, c in points)
    full_rows = {r for r, n in rows.items() if n == j-v+1}
    full_cols = {c for c, n in cols.items() if n == i-u+1}
    if not full and (not full_rows or not full_cols or
                     any(r not in full_rows and c not in full_cols for r, c in points)):
        return None
    bars_y = {a+1+round((r-u)*(y-a-2)/max(1, i-u)) for r in full_rows}
    bars_x = {b+1+round((c-v)*(z-b-2)/max(1, j-v)) for c in full_cols}
    out = s.canvas(blank=True)
    for r, c in frame:
        out[r][c] = s.g[r][c]
    for r in range(a+1, y):
        for c in range(b+1, z):
            if full or r in bars_y or c in bars_x:
                out[r][c] = color
    return out


def _corner_quadrants(s):
    if len(s.ink) < 8:
        return None
    out = s.canvas(blank=True)
    for part in s.objects(8, False):
        a, b, y, z = _box(part)
        if min(y-a, z-b) < 3 or not (y-a)%2 or not (z-b)%2:
            return None
        if any(s.g[r][c] == s.bg for r in (a, y) for c in (b, z)):
            return None
        middle = {s.g[r][c] for r in range(a+1, y) for c in range(b+1, z)}
        if len(middle) != 1 or s.bg in middle or len(part) != 4+(y-a-1)*(z-b-1):
            return None
        for r in range(a+1, y):
            for c in range(b+1, z):
                out[r][c] = s.g[a if 2*r < a+y else y][b if 2*c < b+z else z]
    return out


def _staircase(s):
    parts = sorted(s.objects(4, True), key=lambda p: min(c for _, c in p))
    if not 2 <= len(parts) <= 30:
        return None
    out = s.canvas(blank=True)
    r, c = 0, 0
    for part in parts:
        a, b, y, z = _box(part)
        if y != s.h-1 or len(part) != (y-a+1)*(z-b+1) or not s.inside(r+y-a, c+z-b):
            return None
        for i, j in part:
            out[r+i-a][c+j-b] = s.g[i][j]
        r += y-a
        c += z-b
    return out


def _retract(s):
    """A narrow tether shortens until the two solid bodies touch."""
    if len(s.colors) != 2:
        return None
    for key, anchor in s.colors.items():
        a, b, y, z = _box(anchor)
        if len(anchor) != (y-a+1)*(z-b+1):
            continue
        part, = (p for x, p in s.colors.items() if x != key)
        for axis in (0, 1):
            counts = Counter(p[axis] for p in part)
            if min(counts.values()) != 1 or max(counts.values()) < 2:
                continue
            body = [p for p in part if counts[p[axis]] > 1]
            u, v, i, j = _box(body)
            if len(body) != (i-u+1)*(j-v+1):
                continue
            lo, hi, top, end = (b, z, v, j) if axis else (a, y, u, i)
            shift = hi+1-top if top > hi else lo-1-end if end < lo else 0
            if shift and abs(shift) == len(part)-len(body):
                return _place(s, [(anchor, 0, 0), (body, 0 if axis else shift, shift if axis else 0)])


def _press(s):
    """Compress a shape against a straight wall using a parallel pusher."""
    if len(s.colors) != 2:
        return None
    for key, wall in s.colors.items():
        a, b, y, z = _box(wall)
        if (a == y and len(wall) == s.w) or (b == z and len(wall) == s.h):
            axis = int(a != y)
            pos = b if axis else a
            part, = (p for x, p in s.colors.items() if x != key)
            lo, hi = min(p[axis] for p in part), max(p[axis] for p in part)
            if not (hi < pos or lo > pos):
                return None
            shift = pos-1-hi if hi < pos else pos+1-lo
            line = lo+shift-1 if hi < pos else hi+shift+1
            if not 0 <= line < (s.w if axis else s.h):
                return None
            out = _place(s, [(wall, 0, 0), (part, 0 if axis else shift, shift if axis else 0)])
            if not out:
                return None
            for r, c in wall:
                if axis:
                    out[r][line] = 10
                else:
                    out[line][c] = 10
            return out


def _diagonal_step(s):
    if len(s.colors) != 1:
        return None
    a, b, y, z = s.bounds
    if y-a+1 != len(s.ink) or z-b != y-a or any(r+c != y+b for r, c in s.ink):
        return None
    n = len(s.ink)
    if a-n-1 < 0 or z+n+1 >= s.w:
        return None
    out = s.canvas(blank=True)
    for i in range(n+1):
        out[a-1-i][z+1+i] = s.g[a][z]
    return out


def _diagonal_marks(s):
    """A point leaves one separately learned paint color in each diagonal direction."""
    if len(s.ink) != 1:
        return None
    (r, c), = s.ink
    out = s.canvas(blank=True)
    for i, (dr, dc) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
        if s.inside(r+dr, c+dc):
            out[r+dr][c+dc] = 10+i
    return out


def _striped_trail(s):
    if len(s.ink) != 1:
        return None
    (r, c), = s.ink
    out = s.canvas(blank=True)
    if r+1 < s.h:
        out[r+1][c] = s.g[r][c]
    for i in range(r+1):
        for j in range(c%2, s.w, 2):
            out[i][j] = 10
    return out


def _quarter_turn(s, key):
    """Sweep a bar clockwise about its end marker and repaint the old arm."""
    if len(s.colors) != 2 or len(s.colors.get(key, ())) != 1:
        return None
    (a, b), = s.colors[key]
    bar, = (part for color, part in s.colors.items() if color != key)
    dr, dc = bar[0][0]-a, bar[0][1]-b
    if dr and dc:
        return None
    dr, dc = (dr > 0)-(dr < 0), (dc > 0)-(dc < 0)
    if {(a+i*dr, b+i*dc) for i in range(1, len(bar)+1)} != set(bar):
        return None
    out = s.canvas()
    for r, c in bar:
        out[r][c] = 10
    return _draw(out, s, ((a+c-b, b-r+a, s.g[r][c]) for r, c in bar))


def _select_quadrant(s, key):
    if s.h%2 or s.w%2 or len(s.colors.get(key, ())) != 1:
        return None
    (r, c), = s.colors[key]
    h, w = s.h//2, s.w//2
    return [[key if i//h == r//h and j//w == c//w else s.bg
             for j in range(s.w)] for i in range(s.h)]


def _weave_columns(s):
    """Cycle through full-height strips at the run length shown on the left."""
    first = [row[0] for row in s.g]
    n = sum(x != s.bg for x in first)
    if not 0 < n < s.h or first != [first[0]]*n+[s.bg]*(s.h-n):
        return None
    palette = []
    for col in reversed(list(zip(*s.g))):
        if col[0] == s.bg or len(set(col)) != 1:
            break
        palette.append(col[0])
    left = s.w-len(palette)-1
    if len(palette) < 2 or left < 1 or any(x != s.bg for row in s.g for x in row[1:left+1]):
        return None
    palette.reverse()
    out = s.canvas(blank=True)
    for i, x in enumerate(first):
        out[i][0] = x
        out[i][left] = palette[(i//n)%len(palette)]
    return out


def _half_outline(s):
    """Fill the interior between an open left outline and its horizontal reflection."""
    if len(s.colors) != 1:
        return None
    a, b, y, z = s.bounds
    if y-a < 2 or z >= s.w//2:
        return None
    out = s.canvas(blank=True)
    for r in range(a+1, y):
        marks = [c for c, x in enumerate(s.g[r]) if x != s.bg]
        if len(marks) != 1:
            return None
        start = marks[0]+1
        out[r][start:s.w-start] = [s.g[r][start-1]]*(s.w-2*start)
    return out


def _marked_reflection(s, key, cross):
    """Reflect a body toward a touching line or perpendicular to a cross's long arm."""
    if len(s.colors) != 2 or key not in s.colors:
        return None
    marks = s.colors[key]
    body, = (p for color, p in s.colors.items() if color != key)
    a, b, y, z = _box(marks)
    u, v, i, j = _box(body)
    if cross:
        rows, cols = Counter(r for r, _ in marks), Counter(c for _, c in marks)
        r, c = max(rows, key=rows.get), max(cols, key=cols.get)
        if (len(marks) != y-a+z-b+1 or min(rows[r], cols[c]) < 3 or
                rows[r] != z-b+1 or cols[c] != y-a+1):
            return None
        arms = [(r-a, 1, -1), (y-r, 1, 1), (c-b, 0, 1), (z-c, 0, -1)]
        directions = [(axis, sign) for size, axis, sign in arms if size == max(k[0] for k in arms)]
    else:
        directions = []
        if a == y and len(marks) == z-b+1 and b <= j and z >= v:
            if a in (u-1, i+1):
                directions.append((0, -1 if a < u else 1))
        if b == z and len(marks) == y-a+1 and a <= i and y >= u:
            if b in (v-1, j+1):
                directions.append((1, -1 if b < v else 1))
    if len(directions) != 1:
        return None
    (axis, sign), = directions
    edge = (v if axis else u) if sign < 0 else (j if axis else i)
    pivot = 2*edge+sign
    out = [[s.bg if cross else 10]*s.w for _ in range(s.h)]
    for r, c in body:
        out[r][c] = s.g[r][c]
        p, q = (r, pivot-c) if axis else (pivot-r, c)
        if not s.inside(p, q):
            return None
        out[p][q] = s.g[r][c]
    return out


def _stretch_to_marks(s, solid):
    """Expand the outer frame toward side markers, preserving inner dividers."""
    frames = list(_frames(s))
    if len(frames) != 1:
        return None
    (part, (a, b, y, z)), = frames
    rim = s.g[a][b]
    dots = [(r, c) for r, c in s.ink if not (a <= r <= y and b <= c <= z)]
    if not 1 <= len(dots) <= 4 or len({s.g[r][c] for r, c in dots}) != 1:
        return None
    if solid:
        core = s.g[a+1][b+1]
        if (len(dots) != 1 or core in (s.bg, rim) or
                any(s.g[r][c] != core for r in range(a+1, y) for c in range(b+1, z))):
            return None
        bars_y, bars_x = set(), set()
    else:
        core = s.bg
        bars_y = {r for r in range(a+1, y) if all(s.g[r][c] == rim for c in range(b, z+1))}
        bars_x = {c for c in range(b+1, z) if all(s.g[r][c] == rim for r in range(a, y+1))}
        if any(s.g[r][c] != (rim if r in bars_y or c in bars_x else s.bg)
               for r in range(a+1, y) for c in range(b+1, z)):
            return None
    out = s.canvas(blank=True)
    bounds = [a, b, y, z]
    sides = set()
    for r, c in dots:
        if b <= c <= z:
            side, delta = (0, 1) if r < a else (2, -1)
        elif a <= r <= y:
            side, delta = (1, 1) if c < b else (3, -1)
        else:
            return None
        if side in sides:
            return None
        sides.add(side)
        bounds[side] = (c if side%2 else r)+(0 if solid else delta)
        if not solid:
            out[r][c] = s.g[r][c]
    a, b, y, z = bounds
    bars_y.update((a, y))
    bars_x.update((b, z))
    for r in range(a, y+1):
        for c in range(b, z+1):
            out[r][c] = rim if r in bars_y or c in bars_x else core
    return out


def _spread_frame(s):
    """Invert two nested filled rectangles and extend the frame on all four sides."""
    parts = s.objects(4, False)
    if not 1 <= len(parts) <= 24:
        return None
    out = s.canvas(blank=True)
    for part in parts:
        a, b, y, z = _box(part)
        if min(y-a, z-b) < 2 or len(part) != (y-a+1)*(z-b+1):
            return None
        rim, core = s.g[a][b], s.g[a+1][b+1]
        if rim == core:
            return None
        for r, c in part:
            edge = r in (a, y) or c in (b, z)
            if s.g[r][c] != (rim if edge else core) or out[r][c] != s.bg:
                return None
            out[r][c] = core if edge else rim
        for r in range(max(0, 2*a-y+1), min(s.h, 2*y-a)):
            for c in range(max(0, 2*b-z+1), min(s.w, 2*z-b)):
                if (a <= r <= y) != (b <= c <= z):
                    if out[r][c] not in (s.bg, rim):
                        return None
                    out[r][c] = rim
    return out


def _falling_marks(s, wall):
    """A drop moving one step above a floor splashes along both upward diagonals."""
    if len(s.colors) != 2 or len(s.colors.get(wall, ())) != s.w:
        return None
    y = s.colors[wall][0][0]
    if any(r != y for r, _ in s.colors[wall]):
        return None
    out = s.canvas(blank=True)
    out[y] = s.g[y][:]
    for r, c in s.ink:
        if r == y or r+1 == s.h:
            continue
        r = min(r+1, y-1) if r < y else r+1
        color, = s.colors.keys()-{wall}
        out[r][c] = color
        if r == y-1:
            for sign in (-1, 1):
                for i in range(1, r+1):
                    if not s.inside(r-i, c+i*sign):
                        break
                    out[r-i][c+i*sign] = color
    return out


def _diagonal_stamps(s, key):
    """A two by two seed travels outward along every marked corner."""
    if len(s.colors) != 2 or key not in s.colors or len(s.ink) != 4:
        return None
    a, b, y, z = s.bounds
    if y-a != 1 or z-b != 1:
        return None
    color, = s.colors.keys()-{key}
    out = s.canvas(blank=True)
    for r, c in s.colors[key]:
        dr, dc = 2*(r-a)-1, 2*(c-b)-1
        for n in range(max(s.h, s.w)):
            for u, v in s.ink:
                i, j = u+n*dr, v+n*dc
                if s.inside(i, j):
                    out[i][j] = color
    return out


def _drape_row(s):
    """Deposit a color strip on both sides of a central post at successively lower levels."""
    if s.w%2 == 0 or s.w < 3:
        return None
    center = s.w//2
    if s.g[0][center] != s.bg or any(x != s.bg for row in s.g[1:] for c, x in enumerate(row) if c != center):
        return None
    post = [row[center] for row in s.g[1:] if row[center] != s.bg]
    if not post or len(set(post)) != 1 or any(row[center] == s.bg for row in s.g[-len(post):]):
        return None
    out = s.canvas()
    out[0] = [s.bg]*s.w
    for c, color in enumerate(s.g[0]):
        if c != center:
            for r in range(s.h-len(post)+abs(c-center), s.h):
                out[r][c] = color
    return out


def _move_elbows(s):
    """Move right-angle objects by matching their inside markers to exterior dots."""
    parts = s.objects(4, False)
    dots = [p[0] for p in parts if len(p) == 1]
    if not 1 <= len(dots) < len(parts) <= 48:
        return None
    moves, remaining = [], set(dots)
    for part in parts:
        if len(part) == 1:
            continue
        freq = Counter(s.g[r][c] for r, c in part)
        if len(freq) != 2 or min(freq.values()) != 1 or len(part) < 4:
            return None
        marker = min(freq, key=freq.get)
        body = [(r, c) for r, c in part if s.g[r][c] != marker]
        a, b, y, z = _box(body)
        joints = [(i, j) for i in (a, y) for j in (b, z)
                  if all(r == i or c == j for r, c in body)]
        if len(joints) != 1 or len(body) != y-a+z-b+1:
            return None
        (r, c), = joints
        targets = [p for p in dots if s.g[p[0]][p[1]] == marker]
        if not targets:
            moves.append((part, 0, 0))
            continue
        if len(targets) != 1 or targets[0] not in remaining:
            return None
        (u, v), = targets
        remaining.remove((u, v))
        moves.append((part, u-r, v-c))
    if len(remaining) < len(dots):
        return _place(s, moves+[(remaining, 0, 0)])


def infer_transfers(engine, pairs):
    if not all(any(target[r][c] != s.g[r][c] for r, c in s.ink) for s, target in pairs):
        return
    if all(len(s.colors) == 1 for s, _ in pairs):
        engine.offer('extend the next diagonal dash by one cell', 5, _diagonal_step)
        engine.offer('fill inside the mirrored left outline', 5, _half_outline)
        if all(len(s.ink) == 1 for s, _ in pairs):
            engine.offer('mark diagonals by direction', 4, _diagonal_marks,
                         recolor='marks', mask='occupancy')
            engine.offer('draw striped trail above falling dot', 5, _striped_trail, recolor='marks')
    if all(any(_frames(s)) for s, _ in pairs):
        for solid in (True, False):
            engine.offer(f'extend frame to exterior side markers, solid={solid}', 6,
                         lambda s: _stretch_to_marks(s, solid))
        engine.offer('replace odd open frames with crosses', 5, _ring_to_cross, recolor='marks')
        engine.offer('isolate and recolor frame interiors', 4, _frame_interior, recolor='marks')
        engine.offer('stretch a detached sample to fill the frame', 6, _fill_from_sample)
    if not all(len(s.colors) >= 2 for s, _ in pairs):
        return
    singles = set.intersection(*({x for x, p in s.colors.items() if len(p) == 1}
                                 for s, _ in pairs))
    for key in sorted(singles):
        engine.offer(f'fill the quadrant marked by {key}', 4,
                     lambda s: _select_quadrant(s, key))
    if all(len(s.colors) == 2 for s, _ in pairs):
        for key in sorted(singles):
            engine.offer(f'rotate a bar about {key} and recolor its trail', 5,
                         lambda s: _quarter_turn(s, key), recolor='marks')
        for key in sorted(set.intersection(*(set(s.colors) for s, _ in pairs))):
            engine.offer(f'fall one row and splash above {key}', 6, lambda s: _falling_marks(s, key))
            engine.offer(f'extend square along corners marked {key}', 5, lambda s: _diagonal_stamps(s, key))
            engine.offer(f'reflect shape into adjacent bar of {key}', 5,
                         lambda s: _marked_reflection(s, key, False), recolor='marks')
            engine.offer(f'reflect shape perpendicular to long arm of {key}', 6,
                         lambda s: _marked_reflection(s, key, True))
        engine.offer('shorten connecting tether until blocks touch', 6, _retract)
        engine.offer('press a body against a wall with a second bar', 5, _press, recolor='marks')
        engine.offer('exchange the two repeated motifs in place', 6, _swap_glyphs)
    engine.offer('overlap the corners of rectangles from left to right', 6, _staircase)
    engine.offer('invert frame colors and extend each side', 6, _spread_frame)
    engine.offer('drape first row over central post', 6, _drape_row)
    engine.offer('align elbow joints to matching exterior dots', 6, _move_elbows)
    engine.offer('weave columns using the left run length', 6, _weave_columns)
    engine.offer('fill quadrants with the outside corner colors', 5, _corner_quadrants)
    if all(any(len(p) == 1 for p in s.objects(8, False)) for s, _ in pairs):
        for how in ('center', 'hollow', 'move'):
            engine.offer(f'transfer motifs to isolated markers, {how}', 6, lambda s: _copy_marked(s, how))
        for axis in (0, 1):
            engine.offer(f'stamp a template across a divider, axis={axis}', 6,
                         lambda s: _stamp_across_wall(s, axis))
    if all(len(s.colors) >= 3 for s, _ in pairs):
        engine.offer('orient shapes to match colored landmarks', 7,
                     lambda s: _rigid_markers(s, engine.tick))


def infer_assembly(engine, pairs, exact):
    if exact and all((any(all(x == s.bg for x in line) for line in s.g) or
                      any(all(x == s.bg for x in line) for line in zip(*s.g))) for s, _ in pairs):
        engine.offer('arrange panels by the direction of their mark', 6,
                     lambda s: _order_panels(s, 'direction'))
        keys = ['area']
        if all(len(s.colors) >= 2 for s, _ in pairs):
            keys.extend(sorted(set.intersection(*(set(s.colors) for s, _ in pairs))))
        for key in keys:
            for desc in (False, True):
                engine.offer(f'sort panels by {key}, descending={desc}', 5,
                             lambda s: _order_panels(s, key, desc))
    if not all(len(s.colors) >= 2 for s, _ in pairs):
        return
    if not exact:
        engine.offer('push a cross away from a corner marker by its area', 5, _marked_cross)
    engine.offer('move to the rail of the same color, omit unmatched dots', 5, lambda s: _tracks(s, False))
    if exact:
        engine.offer('stack pieces by color in horizontal scan order', 6, _stack_by_color)
        engine.offer('inch toward the rail of the same color', 5, lambda s: _tracks(s, True))
        if not engine.extra:
            palette = set(x for row in pairs[0][0].g for x in row)
            if len(palette) == 3 and all({x for row in s.g for x in row} == palette for s, _ in pairs):
                for ink in sorted(palette):
                    a, b = sorted(palette-{ink})
                    for left, right in ((a, b), (b, a)):
                        engine.offer(f'pack {ink} left on {left} and right on {right}', 5,
                                     lambda s: _band_pack(s, ink, left, right))
        anchors = set.intersection(*({x for x, part in s.colors.items() if len(part) >= 4 and
                                      all(target[r][c] == x for r, c in part)} for s, target in pairs))
        for key in sorted(anchors):
            engine.offer(f'center pieces in the lattice marked by {key}', 5,
                         lambda s: _center_cells(s, key))
    if not all(any(_frames(s)) for s, _ in pairs):
        return
    if exact:
        engine.offer('send inner corner marks to opposite outer corners', 5, _corners)
        engine.offer('assign colors to checkerboards by capacity', 6, _checker)
        # Odd interiors can conceal which corner anchors a checkerboard.
        for bottom, right in ((False, True), (True, False), (True, True)):
            engine.offer(f'checkerboards by capacity, bottom={bottom}, right={right}', 7,
                         partial(_checker, bottom=bottom, right=right))
    drop = set.intersection(*(set(s.colors)-{x for row in out for x in row} for s, out in pairs))
    engine.offer(f'fill matching cavities with detached pieces, omit {sorted(drop)}', 7,
                 lambda s: _fill_pieces(s, drop, engine.tick))
