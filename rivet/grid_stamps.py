"""Repeat visible line fragments, regularly spaced panels, and shape templates."""
from collections import defaultdict
from functools import partial
from math import isqrt

from .grid_search import _box, _GEOMETRY, _Scene, _STEPS, _transpose


def _panel_steps(s):
    # Equal spacing between full dividers also allows a clipped last panel.
    strides = []
    for lines, length in ((s.g, s.h), (zip(*s.g), s.w)):
        bars = [i for i, row in enumerate(lines) if row[0] != s.bg and len(set(row)) == 1]
        step = bars[0]+1 if bars else length+1
        if step < 2 or bars != list(range(step-1, length, step)):
            return None
        strides.append(step)
    h, w = strides
    if h > s.h and w > s.w:
        return None
    return h, w


def _panels(s, connect=False, period=1):
    strides = _panel_steps(s)
    if not strides:
        return None
    h, w = strides
    out = s.canvas()
    marks = defaultdict(list)
    for r, c in s.ink:
        if r % h == h-1 or c % w == w-1:
            continue
        color = s.g[r][c]
        if connect:
            marks[0, r, c%w, color].append(c)
            marks[1, c, r%h, color].append(r)
        else:
            marks[0, r%(period*h), c%(period*w), color].append(c)
    for (axis, a, b, color), points in marks.items():
        if connect:
            cells = ((i, a) if axis else (a, i) for i in range(min(points), max(points)+1, strides[1-axis]))
        else:
            cells = ((r, c) for r in range(a, s.h, period*h) for c in range(b, s.w, period*w))
        for r, c in cells:
            if out[r][c] not in (s.bg, color):
                return None
            out[r][c] = color
    return out


def _panel_bridges(s):
    strides = _panel_steps(s)
    if not strides:
        return None
    h, w = strides
    lines = defaultdict(list)
    for r, c in s.ink:
        if r % h == h-1 or c % w == w-1:
            continue
        color = s.g[r][c]
        lines[0, r//h, color].append(c//w)
        lines[1, c//w, color].append(r//h)
    spans = defaultdict(set)
    for (axis, i, color), positions in lines.items():
        if min(positions) == max(positions):
            continue
        for j in range(min(positions), max(positions)+1):
            spans[(j, i) if axis else (i, j)].add(color)
    if not spans:
        return None
    out = s.canvas()
    for (i, j), colors in spans.items():
        paint = next(iter(colors)) if len(colors) == 1 else 10
        for r in range(i*h, min((i+1)*h-1, s.h)):
            for c in range(j*w, min((j+1)*w-1, s.w)):
                if s.g[r][c] == s.bg:
                    out[r][c] = paint
                elif s.g[r][c] != paint:
                    return None
    return out


def _panel_quartets(s):
    # Fold each 2x2 neighborhood onto its common corner. Three identical
    # folded patterns determine the missing panel, even at a clipped edge.
    strides = _panel_steps(s)
    if not strides:
        return None
    h, w = strides
    panels = defaultdict(dict)
    for r, c in s.ink:
        if r % h != h-1 and c % w != w-1:
            panels[r//h, c//w][r, c] = s.g[r][c]
    out = s.canvas()
    for a in range(h-1, s.h-1, h):
        for b in range(w-1, s.w-1, w):
            empty, templates = [], []
            for dy, dx in _STEPS[4:]:
                panel = panels[(a+dy)//h, (b+dx)//w]
                if not panel:
                    empty.append((dy, dx))
                else:
                    templates.append({(abs(r-a), abs(c-b)): color for (r, c), color in panel.items()})
            if len(empty) != 1 or not templates[0] == templates[1] == templates[2]:
                continue
            (dy, dx), = empty
            for (dr, dc), color in templates[0].items():
                r, c = a+dy*dr, b+dx*dc
                if s.inside(r, c):
                    if out[r][c] not in (s.bg, color):
                        return None
                    out[r][c] = color
    return out


def _embedded_tile(s):
    n = isqrt(s.h)
    if n*n != s.h or s.h != s.w or len(s.ink) < 2:
        return None
    blocks = {(r//n, c//n) for r, c in s.ink}
    if len(blocks) != 1:
        return None
    tile = {(r % n, c % n): s.g[r][c] for r, c in s.ink}
    if not blocks <= tile.keys():
        return None
    out = s.canvas()
    for a, b in tile:
        for (r, c), x in tile.items():
            out[a*n+r][b*n+c] = x
    return out


def _object_product(s, mark):
    parts = s.objects(4, False)
    if len(parts) < 3:
        return None
    rows, cols = set(), set()
    template = None
    for part in parts:
        y, x, _, _ = _box(part)
        pixels = {(r-y, c-x): s.g[r][c] for r, c in part}
        if template is not None and template != pixels:
            return None
        template = pixels
        rows.add(y)
        cols.add(x)
    if len(rows)*len(cols)*len(template) > s.h*s.w:
        return None
    out = s.canvas()
    for r in rows:
        for c in cols:
            for (dy, dx), color in template.items():
                y, x = r+dy, c+dx
                if out[y][x] == s.bg:
                    out[y][x] = 10 if mark else color
                elif out[y][x] != color:
                    return None
    return out


def _repeat_block(s, vertical, reverse):
    rows = _transpose(s.g) if vertical else s.g
    if reverse:
        rows = rows[::-1]
    n = 0
    while n < len(rows) and any(x != s.bg for x in rows[n]):
        n += 1
    if not 2 <= n < len(rows) or any(x != s.bg for row in rows[n:] for x in row):
        return None
    out = [rows[i % n] for i in range(len(rows))]
    if reverse:
        out.reverse()
    return _transpose(out) if vertical else out


def _extend_sequences(s):
    out = s.canvas()
    found = False
    for vertical, lines in ((False, s.g), (True, zip(*s.g))):
        for i, row in enumerate(lines):
            points = [j for j, x in enumerate(row) if x != s.bg]
            if len(points) < 2:
                continue
            a, b = points[0], points[-1]
            if b-a+1 != len(points):
                return None
            found = True
            for j in range(len(row)):
                r, c = (j, i) if vertical else (i, j)
                color = row[a+(j-a)%len(points)]
                if out[r][c] not in (s.bg, color):
                    return None
                out[r][c] = color
    return out if found else None


def _templates(s, parts, views):
    shapes = set()
    for part in parts:
        top, left, bottom, right = _box(part)
        grid = [[s.bg]*(right-left+1) for _ in range(bottom-top+1)]
        for r, c in part:
            grid[r-top][c-left] = s.g[r][c]
        for i in views:
            view = _GEOMETRY[i][1](grid)
            shapes.add(tuple((r, c, x) for r, row in enumerate(view) for c, x in enumerate(row) if x != s.bg))
    return sorted(shapes)


def _placement(s, shape, anchor, step, required, reserved):
    """Read exclusively from the original grid. A missing anchor is a contradiction."""
    top, left = anchor
    occupied, additions = set(), {}
    for r, c, color in shape:
        for y in range(top+r*step, top+(r+1)*step):
            for x in range(left+c*step, left+(c+1)*step):
                if not s.inside(y, x):
                    if color in required:
                        return None
                    continue
                if (y, x) in reserved:
                    return None
                if s.g[y][x] == color:
                    occupied.add((y, x))
                elif color in required or s.g[y][x] != s.bg:
                    return None
                else:
                    additions[y, x] = color
    return occupied, additions


def _anchored(s, views, tick):
    if not 3 <= len(s.ink) <= 128 or len(s.colors) < 2:
        return None
    parts = s.objects(8, False)
    if not 2 <= len(parts) <= 24:
        return None
    palettes = [{s.g[r][c] for r, c in part} for part in parts]
    # A partially drawn copy may itself contain multiple marker colors. A
    # proper subset of another object's palette is never a complete template.
    sources, targets = [], []
    for part, inks in zip(parts, palettes):
        if len(inks) > 1 and not any(inks < other for other in palettes):
            sources.append(part)
        else:
            targets.append((part, inks))
    if not 1 <= len(sources) <= 6 or not targets or any(len(part) > 64 for part in sources):
        return None
    reserved = {p for part in sources for p in part}
    shapes = _templates(s, sources, views)
    out = s.canvas()
    for part, required in targets:
        tick()
        a, b, y, x = _box(part)
        step = y-a+1 if len(required) == 1 and y-a == x-b and len(part) == (y-a+1)**2 else 1
        if step > 5:
            return None
        r, c = part[0]
        cells = set(part)
        best, chosen = 0, None
        for shape in shapes:
            tick()
            for dy, dx, color in shape:
                if s.g[r][c] != color:
                    continue
                anchor = r-dy*step, c-dx*step
                match = _placement(s, shape, anchor, step, required, reserved)
                if not match or not cells <= match[0] or not match[1]:
                    continue
                hits, paint = match
                if len(hits) > best:
                    best, chosen = len(hits), paint
                elif len(hits) == best and chosen != paint:
                    chosen = None
        if chosen is None:
            return None
        for (r, c), color in chosen.items():
            if out[r][c] not in (s.bg, color):
                return None
            out[r][c] = color
    return out


def _rare_patch(s):
    ink = s.color_roles.get('rare')
    if ink is None or len(s.colors[ink]) < 2:
        return None
    a, b, y, x = _box(s.colors[ink])
    h, w = y-a+1, x-b+1
    if h*w > 64:
        return None
    patch = [(r, c, s.g[a+r][b+c]) for r in range(h) for c in range(w) if s.g[a+r][b+c] != ink]
    if sum(color != s.bg for _, _, color in patch) < 2:
        return None
    out = s.canvas()
    for r in range(s.h-h+1):
        for c in range(s.w-w+1):
            if (all(s.g[r+i][c+j] == color for i, j, color in patch)
                    and all(s.g[r+i-a][c+j-b] == s.bg for i, j in s.colors[ink])):
                for i, j in s.colors[ink]:
                    out[r+i-a][c+j-b] = ink
    return out


def _dense_patch(s, tick):
    # A color confined to one dense rectangle is a potential filler. The
    # remaining cells inside it define a pattern of marks to find elsewhere.
    if not 2 <= len(s.colors) <= 6 or len(s.ink) > 160:
        return None
    candidates = []
    for ink, points in s.colors.items():
        a, b, y, x = _box(points)
        area = (y-a+1)*(x-b+1)
        if not 2 <= area-len(points) < len(points) or area > 64:
            continue
        part = [(r, c) for r in range(a, y+1) for c in range(b, x+1)]
        if all(s.g[r][c] != s.bg for r, c in part):
            candidates.append((ink, part))
    if len(candidates) != 1:
        return None
    ink, part = candidates[0]
    out = s.canvas()
    for shape in _templates(s, [part], range(8)):
        tick()
        marks = [(r, c, k) for r, c, k in shape if k != ink]
        u, v, key = min(marks, key=lambda point: len(s.colors[point[2]]))
        for i, j in s.colors[key]:
            a, b = i-u, j-v
            if not all(s.inside(a+r, b+c) and s.g[a+r][b+c] == k for r, c, k in marks):
                continue
            cells = [(a+r, b+c) for r, c, k in shape if k == ink and s.inside(a+r, b+c)]
            if all(s.g[r][c] == s.bg for r, c in cells):
                for r, c in cells:
                    out[r][c] = ink
    return out


def _marker_views(s):
    if not 3 <= len(s.ink) <= 96 or len(s.colors) < 2:
        return None
    parts = s.objects(8, False)
    sources = [p for p in parts if len(p) > 1]
    singles = [p[0] for p in parts if len(p) == 1]
    if not 1 <= len(sources) <= 6 or not 1 <= len(singles) <= 16:
        return None
    templates = {}
    for part in sources:
        for r, c in part:
            key = s.g[r][c]
            # A usable marker occurs exactly once among the source shapes.
            templates[key] = part if key not in templates else None
    options = []
    for r, c in singles:
        key = s.g[r][c]
        part = templates.get(key)
        if not part:
            return None
        views = {}
        for i in range(8):
            shape, = _templates(s, [part], (i,))
            dy, dx = next((a, b) for a, b, k in shape if k == key)
            cells = {(r+a-dy, c+b-dx): k for a, b, k in shape if k != key}
            if all(s.inside(y, x) and s.g[y][x] == s.bg for y, x in cells):
                views[i] = cells
        if not views:
            return None
        options.append((key, views))
    return options


def _learn_views(engine, pairs):
    cache = {}
    choices = {}
    for s, target in pairs:
        engine.tick()
        options = cache[s] = _marker_views(s)
        if not options:
            return
        for key, views in options:
            valid = {i for i, paint in views.items() if all(target[r][c] == k for (r, c), k in paint.items())}
            choices.setdefault(key, set(range(8))).intersection_update(valid)
            if not choices[key]:
                return
    # Resolve ties between equivalent views in favor of simpler isometries.
    selected = {key: min(views) for key, views in choices.items()}
    if len(set(selected.values())) < 2:
        return

    def stamp(s):
        options = cache[s] if s in cache else _marker_views(s)
        if not options:
            return None
        out = s.canvas()
        for key, views in options:
            paint = views.get(selected.get(key))
            if not paint:
                return None
            for (r, c), color in paint.items():
                if out[r][c] not in (s.bg, color):
                    return None
                out[r][c] = color
        return out

    engine.offer('orient source shapes by marker color', 6+len(selected), stamp)


def _trace(s, vertical):
    # One complete, connected path must specify one point per scanline.
    rows = _transpose(s.g) if vertical else s.g
    width = len(rows[0])
    shapes = []
    for part in s.objects(8, False):
        points = sorted((r, c) if vertical else (c, r) for r, c in part)
        if any(index != i for i, (index, _) in enumerate(points)):
            return None
        shapes.append([r for _, r in points])
    complete = [shape for shape in shapes if len(shape) == width]
    if len(complete) != 1 or len(shapes) < 2:
        return None
    template, = complete
    def first_turn(path):
        return next((i for i, r in enumerate(path) if r != path[0]), None)

    turn = first_turn(template)
    out = [row[:] for row in rows]
    for shape in shapes:
        if shape is template:
            continue
        offset = shape[0]-template[0]
        # Align the first turn if the partial trace has a longer initial
        # straight run. The rest must agree point for point with the template.
        bend = first_turn(shape)
        shift = turn-bend if turn is not None and bend is not None else 0
        path = [template[max(0, min(width-1, c+shift))]+offset for c in range(width)]
        if path[:len(shape)] != shape:
            return None
        for c in range(len(shape), width):
            r = path[c]
            if not 0 <= r < len(rows) or out[r][c] != s.bg:
                return None
            out[r][c] = 10
    return _transpose(out) if vertical else out


def _surround(s, width):
    out = s.canvas()
    for part in s.objects(4, False):
        if len(part) == 1 and width == 'unit':
            continue
        a, b, y, x = _box(part)
        if width == 'unit':
            if (any(s.g[i][c] == s.bg for i in (a, y) for c in range(b, x+1)) or
                    any(s.g[r][j] == s.bg for j in (b, x) for r in range(a+1, y))):
                return None
            thickness, ink = 1, 10
        else:
            if (y-a+1)*(x-b+1) != len(part):
                return None
            colors = defaultdict(list)
            for r, c in part:
                colors[s.g[r][c]].append((r, c))
            if len(colors) != 2:
                return None
            ink = min(colors, key=lambda k: len(colors[k]))
            thickness = len(colors[ink])
            if 2*thickness >= len(part):
                return None
            if width == 'span':
                i, j, p, q = _box(colors[ink])
                if (p-i+1)*(q-j+1) != thickness:
                    return None
                # Use the largest uniform band that fits on all four sides.
                thickness = min(p-i+1, q-j+1, a, b, s.h-1-y, s.w-1-x)
        for r in range(max(0, a-thickness), min(s.h, y+thickness+1)):
            for c in range(max(0, b-thickness), min(s.w, x+thickness+1)):
                if s.g[r][c] != s.bg:
                    continue
                color = 11 if a <= r <= y and b <= c <= x else ink
                if out[r][c] not in (s.bg, color):
                    return None
                out[r][c] = color
    return out


def _palette_bars(s):
    out = s.canvas()
    for part in s.objects(4, False):
        a, b, y, x = _box(part)
        if (y-a+1)*(x-b+1) != len(part):
            return None
        length = len({s.g[r][c] for r, c in part})
        for r in range(y+1, min(s.h, y+length+1)):
            for c in range(b, x+1):
                if out[r][c] != s.bg:
                    return None
                out[r][c] = 10
    return out


def _extend_pluses(s):
    out = s.canvas()
    for part in s.objects(4, False):
        if len(part) != 5:
            return None
        a, b, y, x = _box(part)
        r, c = a+1, b+1
        if y-a != 2 or x-b != 2 or (r, c) not in part:
            return None
        if not all((r+i, c+j) in part for i, j in _STEPS[:4]):
            return None
        for i, j in _STEPS:
            diagonal = i*j != 0
            color = s.g[r][c] if diagonal else s.g[r+i][c+j]
            for step in (1, 2):
                u, v = r+i*step, c+j*step
                if s.inside(u, v):
                    if out[u][v] not in (s.bg, color):
                        return None
                    out[u][v] = color
    return out


def _diamonds(s):
    out = s.canvas()
    for part in s.objects(4, False):
        a, b, y, x = _box(part)
        if a != y and b != x:
            return None
        for r, c in part:
            radius = min(c-b, x-c) if a == y else min(r-a, y-r)
            for k in range(-radius, radius+1):
                i, j = (r+k, c) if a == y else (r, c+k)
                if s.inside(i, j) and out[i][j] == s.bg:
                    out[i][j] = 10
    return out


def _diagonal_tiles(s):
    out = s.canvas()
    for part in s.objects(4, False):
        a, b, y, x = _box(part)
        h, w = y-a+1, x-b+1
        if h*w != len(part):
            return None
        for r, c in part:
            color = s.g[r][c]
            for dx in (-w, w):
                i, j = r+h, c+dx
                while s.inside(i, j):
                    if out[i][j] not in (s.bg, color):
                        return None
                    out[i][j] = color
                    i, j = i+h, j+dx
    return out


def _frames(s):
    for part in s.objects(4, True):
        if len(part) < 8:
            continue
        a, b, y, x = _box(part)
        if min(y-a, x-b) < 2 or len(part) < 2*(y-a+x-b):
            continue
        ink = s.g[part[0][0]][part[0][1]]
        # Symmetric tabs can protrude from an otherwise rectangular frame.
        if not (all(s.g[i][c] == ink for i in (a, y) for c in range(b, x+1)) and
                all(s.g[r][j] == ink for j in (b, x) for r in range(a+1, y))):
            if not all(s.g[a+y-r][c] == ink == s.g[r][b+x-c] for r, c in part):
                continue
        yield a, b, y, x, ink


def _frame_contents(s, mode):
    out = s.canvas()
    shared = defaultdict(dict)
    frames = list(_frames(s))
    if not frames:
        return None
    for a, b, y, x, ink in frames:
        inside = [(r, c) for r in range(a+1, y) for c in range(b+1, x) if s.g[r][c] != s.bg]
        if mode == 'merge':
            tile = shared[y-a, x-b, ink]
            for r, c in inside:
                color = s.g[r][c]
                if tile.setdefault((r-a, c-b), color) != color:
                    return None
        elif mode == 'mirror':
            for r, c in inside:
                for i, j in ((r, b+x-c), (a+y-r, c), (a+y-r, b+x-c)):
                    if out[i][j] not in (s.bg, s.g[r][c]):
                        return None
                    out[i][j] = s.g[r][c]
        else:
            box = _box([(r, c) for r, c in inside if s.g[r][c] != ink])
            if not box:
                continue
            u, v, p, q = box
            for r in range(a+1, y):
                for c in range(b+1, x):
                    if not (u <= r <= p and v <= c <= q) and out[r][c] == s.bg:
                        out[r][c] = ink
    if mode == 'merge':
        for a, b, y, x, ink in frames:
            for (r, c), color in shared[y-a, x-b, ink].items():
                out[a+r][b+c] = color
    return out


def _inset_frame(s):
    if len(s.colors) != 2:
        return None
    a, b, y, x = s.bounds
    if min(y-a, x-b) < 4:
        return None
    inner = [k for k, points in s.colors.items() if all(a < r < y and b < c < x for r, c in points)]
    if len(inner) != 1:
        return None
    ink, = inner
    out = s.canvas()
    for r in range(a+1, y):
        for c in range(b+1, x):
            if r in (a+1, y-1) or c in (b+1, x-1):
                if out[r][c] not in (s.bg, ink):
                    return None
                out[r][c] = ink
    return out


def _square_buffer(s, source):
    if len(s.colors) != 2 or source not in s.colors or len(s.ink) > 64:
        return None
    out = s.canvas()
    obstacles = next(points for key, points in s.colors.items() if key != source)
    for r, c in s.colors[source]:
        radius = min(max(abs(i-r), abs(j-c)) for i, j in obstacles)-1
        for i in range(max(0, r-radius), min(s.h, r+radius+1)):
            for j in range(max(0, c-radius), min(s.w, c+radius+1)):
                if out[i][j] == s.bg:
                    out[i][j] = 10
    return out


def _open_frames(s, seed):
    out = s.canvas()
    for part in s.objects(4, True):
        if len(part) < 7:
            continue
        a, b, y, x = _box(part)
        if min(y-a, x-b) < 2 or len(part) != 2*(y-a+x-b)-1:
            continue
        edges = {(i, c) for i in (a, y) for c in range(b, x+1)}
        edges.update((r, j) for j in (b, x) for r in range(a+1, y))
        gap = edges.difference(part)
        if len(gap) != 1:
            continue
        (u, v), = gap
        dy, dx = (u == y)-(u == a), (v == x)-(v == b)
        if dy and dx or s.g[u][v] != s.bg:
            return None
        inner = [(r, c) for r in range(a+1, y) for c in range(b+1, x)]
        if seed:
            palette = {s.g[r][c] for r, c in inner} - {s.bg}
            if len(palette) != 1:
                return None
            color, = palette
            beyond = [(u+dy, c) for c in range(b, x+1)] if dy else [(r, v+dx) for r in range(a, y+1)]
            inner.extend((r, c) for r, c in beyond if s.inside(r, c))
            inner.append((u, v))
        else:
            color = 10
            while s.inside(u, v) and s.g[u][v] == s.bg:
                inner.append((u, v))
                u, v = u+dy, v+dx
        for r, c in inner:
            if out[r][c] not in (color, s.bg):
                return None
            out[r][c] = color
    return out


def _corner_rays(s):
    if len(s.colors) != 2:
        return None
    out = s.canvas()
    for ink, pixels in s.colors.items():
        other = next(k for k in s.colors if k != ink)
        shape = set(pixels)
        for r, c in pixels:
            steps = [(i, j) for i, j in _STEPS[:4] if (r+i, c+j) in shape]
            if len(steps) != 2:
                continue
            dy, dx = steps[0][0]+steps[1][0], steps[0][1]+steps[1][1]
            if not dy or not dx or (r+dy, c+dx) in shape:
                continue
            i, j = r-dy, c-dx
            while s.inside(i, j) and s.g[i][j] == s.bg:
                if out[i][j] not in (s.bg, other):
                    return None
                out[i][j] = other
                i, j = i-dy, j-dx
    return out


def _opposite_corners(s):
    if len(s.ink) != 4:
        return None
    a, b, y, x = s.bounds
    if y-a != 1 or x-b != 1:
        return None
    out = s.canvas()
    for r, c in s.ink:
        dy, dx = (2 if r == a else -2), (2 if c == b else -2)
        for i in (r+dy, r+dy+dy//2):
            for j in (c+dx, c+dx+dx//2):
                if s.inside(i, j):
                    out[i][j] = s.g[r][c]
    return out


def _flank_diagonals(s):
    out = s.canvas()
    blocks = {}
    for part in s.objects(4, True):
        a, b, y, x = _box(part)
        size = y-a+1
        if size != x-b+1 or size*size != len(part):
            return None
        blocks[a, b, size] = s.g[a][b]
    for (r, c, size), color in blocks.items():
        for sign in (-1, 1):
            if blocks.get((r+size, c+sign*size, size)) != color:
                continue
            # The new pair lies on the perpendicular diagonal of a four-
            # block-wide square, with the original pair in its middle.
            for a, b in ((r-size, c+2*sign*size), (r+2*size, c-sign*size)):
                for i in range(max(a, 0), min(a+size, s.h)):
                    for j in range(max(b, 0), min(b+size, s.w)):
                        if out[i][j] == s.bg:
                            out[i][j] = 10
    return out


def _rings_by_palette(s):
    frames = list(_frames(s))
    if len(frames) != 1:
        return None
    a, b, y, x, _ = frames[0]
    palette = []
    for i in range(1, min(a, b)+1):
        color = s.g[a-i][b-i]
        if color == s.bg:
            break
        palette.append(color)
    if not palette:
        return None
    palette.reverse()
    out = s.canvas()
    for r in range(a+1, y):
        for c in range(b+1, x):
            if out[r][c] != s.bg:
                return None
            depth = min(r-a, c-b, y-r, x-c)
            out[r][c] = palette[min(depth, len(palette))-1]
    return out


def _parity_stamp(s):
    ink = s.color_roles.get('rare')
    if len(s.colors) != 2 or ink is None or len(s.colors[ink]) != 1:
        return None
    (a, b), = s.colors[ink]
    out = s.canvas()
    for r in range(a % 2, s.h, 2):
        for c in range(b % 2, s.w, 2):
            if s.g[r][c] == s.bg:
                out[r][c] = ink
    return out


def _broadcast(s):
    if len(s.ink) != 9:
        return None
    a, b, y, x = s.bounds
    if y-a != 2 or x-b != 2:
        return None
    out = s.canvas()
    for dy, dx in _STEPS:
        color = s.g[a+1+dy][b+1+dx]
        r, c = a+1+2*dy, b+1+2*dx
        while s.inside(r, c):
            out[r][c] = color
            r, c = r+dy, c+dx
    return out


def _doubling(s):
    if not s.bounds:
        return None
    a, b, y, x = s.bounds
    h, w = y-a+1, x-b+1
    if h*w != len(s.ink) or h % 2 or b != 0:
        return None
    out = s.canvas()
    scale, start = 2, x+1
    while start < s.w:
        top = a+h//2-h*scale//2
        for r in range(max(0, top), min(s.h, top+h*scale)):
            for c in range(start, min(s.w, start+w*scale)):
                out[r][c] = s.g[a+(r-top)//scale][(c-start)//scale]
        start += w*scale
        scale *= 2
    return out


def _connect_shapes(s):
    # Connect corresponding centers, stopping at each visible outline.
    parts = s.objects(8, False)
    if not 2 <= len(parts) <= 48:
        return None
    out = s.canvas()
    boxes = [_box(p) for p in parts]
    for vertical in (False, True):
        groups = defaultdict(list)
        for a, b, y, x in boxes:
            if vertical:
                a, b, y, x = b, a, x, y
            if (a+y) % 2 == 0:
                groups[(a+y)//2].append((b, x))
        for center, spans in groups.items():
            spans.sort()
            for (_, end), (start, _) in zip(spans, spans[1:]):
                for pos in range(end+1, start):
                    r, c = (pos, center) if vertical else (center, pos)
                    if out[r][c] == s.bg:
                        out[r][c] = 10
    return out


def _diagonal_bridges(s):
    boxes = defaultdict(list)
    for part in s.objects(4, True):
        a, b, y, x = _box(part)
        if y-a != x-b or (x-b+1)**2 != len(part):
            return None
        boxes[s.g[a][b]].append((a, b, y, x))
    out = s.canvas()
    for color, pair in boxes.items():
        if len(pair) != 2:
            return None
        (a, b, y, x), (u, v, p, q) = sorted(pair)
        if y-a != p-u or abs(b-v) != u-a:
            return None
        step, start = (1, x) if v > b else (-1, b)
        for i in range(1, u-y):
            r, c = y+i, start+i*step
            if out[r][c] != s.bg:
                return None
            out[r][c] = color
    return out


def _block_shadows(s):
    if len(s.colors) != 1:
        return None
    out = s.canvas()
    for part in s.objects(4, False):
        a, b, y, x = _box(part)
        span = max(y-a, x-b)+1
        if span % 2 or (y-a+1)*(x-b+1) != len(part):
            return None
        pad = span//2
        for r in range(max(0, a-pad), min(s.h, y+pad+1)):
            for c in range(max(0, b-pad), min(s.w, x+pad+1)):
                if s.g[r][c] == s.bg:
                    out[r][c] = 10
        for r in range(y+pad+1, s.h):
            for c in range(b, x+1):
                if out[r][c] == s.bg:
                    out[r][c] = 11
    return out


def _stretch_frame(s):
    # Normalize the filled section onto the left before testing margins.
    for transform in (_GEOMETRY[0][1], _GEOMETRY[1][1], _transpose, _GEOMETRY[7][1]):
        view = _Scene(transform(s.g), s.bg)
        result = _stretch_right(view)
        if result:
            return transform(result)


def _stretch_right(s):
    # A filled panel at the left describes horizontal strokes by their
    # distances to the nearest edge. Full strokes retain both margins.
    if min(s.h, s.w) < 5 or len(set(s.g[0] + s.g[-1])) != 1:
        return None
    frame = s.g[0][0]
    if frame == s.bg or any(row[0] != frame or row[-1] != frame for row in s.g):
        return None
    bars = [i for i in range(2, s.w-2) if all(row[i] == frame for row in s.g)]
    if len(bars) != 1:
        return None
    split, = bars
    field = s.g[1][1]
    if field in (frame, s.bg) or split*2 >= s.w:
        return None
    out = s.canvas()
    for r, row in enumerate(s.g[1:-1], 1):
        if s.bg in row[1:split] or any(x != s.bg for x in row[split+1:-1]):
            return None
        points = [c for c in range(1, split) if row[c] != field]
        if not points:
            continue
        a, b = points[0], points[-1]
        if len(set(row[a:b+1])) != 1:
            return None
        left, right = split+a, s.w-1-(split-b)
        if a < split-b:
            right = left+b-a
        elif a > split-b:
            left = right-(b-a)
        out[r][left:right+1] = [row[a]]*(right-left+1)
    return out


def _closest_chain(s):
    if len(s.colors) != 2 or 'rare' not in s.color_roles:
        return None
    parts = s.objects(4, True)
    if not 3 <= len(parts) <= 64:
        return None
    blocks = set()
    size = len(parts[0])
    span = isqrt(size)
    for part in parts:
        a, b, y, x = _box(part)
        if len(part) != size or span**2 != size or x-b+1 != span or y-a+1 != span:
            return None
        blocks.add((a, b))
    seed = s.colors[s.color_roles['rare']]
    if len(seed) != size:
        return None
    r, c = min(seed)
    out = s.canvas()
    previous = None
    while blocks:
        blocks.remove((r, c))
        # A path may continue straight or turn, never reverse through an
        # already visited square to reach a more distant one.
        choices = sorted((abs(r-y)+abs(c-x), y, x) for y, x in blocks if (r == y or c == x)
                         and (previous is None or (r-previous[0])*(y-r)+(c-previous[1])*(x-c) >= 0))
        if not choices:
            break
        if len(choices) > 1 and choices[0][0] == choices[1][0]:
            return None
        _, y, x = choices[0]
        for i in range(min(r, y), max(r, y)+span):
            for j in range(min(c, x), max(c, x)+span):
                if out[i][j] == s.bg:
                    out[i][j] = 10
        previous, (r, c) = (r, c), (y, x)
    return out


def infer_stamps(engine, pairs, copy, constant):
    if not constant:
        engine.offer('border blocks at half scale and shade below', 6, _block_shadows,
                     recolor='marks', mask='occupancy')
    engine.offer('fill panels between like marks and highlight crossings', 6, _panel_bridges, recolor='marks')
    engine.offer('outline nonsingleton boxes and fill their interiors', 6,
                 partial(_surround, width='unit'), recolor='marks', mask='occupancy')
    if copy:
        engine.offer('join diagonally aligned square pairs by color', 6, _diagonal_bridges)
        engine.offer('transfer strokes to a wider frame at equal margins', 6, _stretch_frame)
        engine.offer('reflect three matching panels into the fourth', 6, _panel_quartets)
        engine.offer('grow successive centered copies at double scale', 6, _doubling)
        engine.offer('repeat a singleton at the same row and column parity', 6, _parity_stamp)
        engine.offer('broadcast tile perimeter along eight rays', 5, _broadcast)
        engine.offer('color inner rings from a diagonal palette', 6, _rings_by_palette)
        engine.offer('fill open frames and spread inner ink at the gap', 6, partial(_open_frames, seed=True))
        engine.offer('extend diagonal rays from open right angles', 6, _corner_rays)
        engine.offer('expand opposite corners into blocks', 6, _opposite_corners)
        engine.offer('extend pluses along axes and diagonals', 6, _extend_pluses)
        for width in ('count', 'span'):
            engine.offer('expand block by inner color '+width, 6, partial(_surround, width=width))
        for mode in ('merge', 'mirror', 'fill'):
            engine.offer(mode+' contents of individual frames', 6, partial(_frame_contents, mode=mode))
        engine.offer('draw an inset frame with inner color', 6, _inset_frame)
        engine.offer('tile blocks diagonally downwards', 6, _diagonal_tiles)
        engine.offer('repeat a patch identified by its rare color', 6, _rare_patch)
        engine.offer('repeat dense patch by transformed internal marks', 7,
                     partial(_dense_patch, tick=engine.tick))
        _learn_views(engine, pairs)
        for label, views in (('translation', (0,)), ('rotation and reflection', range(8))):
            engine.offer('match scaled color anchors by '+label, 6 + (len(views) > 1),
                         partial(_anchored, views=views, tick=engine.tick))
        engine.offer('merge panels at corresponding positions', 5, _panels)
        engine.offer('merge every second panel', 6, partial(_panels, period=2))
        engine.offer('connect same-color marks across panels', 5, partial(_panels, connect=True))
        engine.offer('expand embedded tile at its own ink coordinates', 5, _embedded_tile)
        engine.offer('repeat contiguous runs along both axes', 5, _extend_sequences)
        for vertical, axis in ((False, 'rows'), (True, 'columns')):
            for reverse in (False, True):
                engine.offer(f'repeat occupied block of {axis}, reverse={reverse}', 6,
                             partial(_repeat_block, vertical=vertical, reverse=reverse))
        engine.offer('repeat identical objects at row-column combinations', 5, partial(_object_product, mark=False))
    if constant:
        engine.offer('follow nearest unvisited aligned squares', 6, _closest_chain, recolor='marks')
        engine.offer('connect aligned shape centers up to their outlines', 6, _connect_shapes, recolor='marks')
        if all(len(s.colors) == 2 for s, _ in pairs):
            for source in sorted(set.intersection(*(set(s.colors) for s, _ in pairs))):
                engine.offer(f'expand squares from {source} until blocked', 6,
                             partial(_square_buffer, source=source), recolor='marks')
        engine.offer('fill open frames and trace a ray through the gap', 6,
                     partial(_open_frames, seed=False), recolor='marks')
        engine.offer('flank diagonally touching blocks', 6, _flank_diagonals, recolor='marks')
        engine.offer('draw bars by each block palette size', 5, _palette_bars, recolor='marks')
        engine.offer('complete a diamond around each line', 5, _diamonds, recolor='marks')
        for vertical, axis in ((False, 'rows'), (True, 'columns')):
            engine.offer(f'complete parallel traces from a full path along {axis}', 6,
                         partial(_trace, vertical=vertical), recolor='marks')
        engine.offer('mark missing objects at row-column combinations', 5,
                     partial(_object_product, mark=True), recolor='marks')
