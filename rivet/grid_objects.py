"""Infer object attributes, local masks and transfers from labeled examples."""
from collections import Counter, defaultdict
from functools import partial

from .grid_search import _box, _groups, _shape, _STEPS
from .grid_relations import _expression, _paint
from .grid_ranking import simple_fit


def _holes(s, points, box):
    """Number of enclosed four-connected regions in the object's silhouette."""
    top, left, bottom, right = box
    if bottom-top < 2 or right-left < 2:
        return 0
    empty = [(r, c) for r in range(top, bottom+1) for c in range(left, right+1)
             if (r, c) not in points]
    return sum(all(top < r < bottom and left < c < right for r, c in part)
               for part in _groups(s.g, empty, 4, False))


def _orientation(obj):
    """Return the axis of a straight stroke, regardless of its length."""
    if len(obj) > 1:
        r, c = obj[0]
        for dy, dx in _STEPS[:2] + _STEPS[4:6]:
            if all((y-r)*dx == (x-c)*dy for y, x in obj):
                return dy, dx


def _traits(s, degree):
    objects = s.objects(degree, True)
    if not objects:
        return
    sizes = list(map(len, objects))
    small, large = min(sizes), max(sizes)
    top, left, bottom, right = s.bounds
    boxes = [_box(obj) for obj in objects]
    outer = [box for box in boxes if box[2]-box[0] >= 2 and box[3]-box[1] >= 2]
    frequencies = Counter(x for row in s.g for x in row)
    axes = [_orientation(obj) for obj in objects]
    support = Counter()
    for obj, axis in zip(objects, axes):
        if axis is not None:
            support[axis] += len(obj)
    dominant = max(support.values(), default=0)
    # Read down rows, or across columns when these alone separate the objects.
    order = {obj[0]: i for i, obj in enumerate(objects)}
    if len({c for r, c in order}) == len(order) > len({r for r, c in order}):
        order = {p: i for i, p in enumerate(sorted(order, key=lambda p: p[1]))}
    for obj, axis, box in zip(objects, axes, boxes):
        points = set(obj)
        row, col = obj[0]
        color = s.g[row][col]
        a, b, d, e = box
        nested = any(y <= a and x <= b and h >= d and w >= e and (y, x, h, w) != box
                     for y, x, h, w in outer)
        diagonal = any((r+1, c+i) in points and (r+2, c+2*i) in points for r, c in obj for i in (-1, 1))
        common = sum(n > frequencies[color] for n in frequencies.values()) < 2
        index = order[obj[0]]
        holes = _holes(s, points, box)
        ends = bends = 0
        touching = set()
        for r, c in obj:
            near = []
            for dr, dc in _STEPS[:degree]:
                i, j = r+dr, c+dc
                if (i, j) in points:
                    near.append((dr, dc))
                elif s.inside(i, j) and s.g[i][j] != s.bg:
                    touching.add(s.g[i][j])
            ends += len(near) == 1
            if len(near) == 2:
                (dy1, dx1), (dy2, dx2) = near
                bends += bool(dy1+dy2 or dx1+dx2)
        yield obj, (len(obj), (len(obj) == large)-(len(obj) == small), holes,
                    bool(holes), (ends, bends), ends, bends, bool(touching),
                    (color, tuple(sorted(touching))) if touching else None,
                    a == top or b == left or d == bottom or e == right,
                    index % 2, index % 3, index % 4, nested, diagonal,
                    axis is not None and support[axis] == dominant, common)


_CYCLES = {f'reading order mod {k}': k for k in (2, 3, 4)}
_TRAITS = ('area', 'area extremes', 'hole count', 'has holes', 'endpoints and bends',
           'endpoints', 'bends', 'touches another color', 'contact colors',
           'touches foreground bounds', *_CYCLES, 'inside another object box', 'contains diagonal run',
           'dominant stroke orientation', 'two most frequent colors')


def _square(points, r, c):
    return any((r+i, c) in points and (r, c+j) in points and (r+i, c+j) in points
               for i in (-1, 1) for j in (-1, 1))


def _cells(s, degree):
    if not s.ink:
        return
    top, left, bottom, right = s.bounds
    objects = s.objects(degree, True)
    small, large = min(map(len, objects)), max(map(len, objects))
    for obj in objects:
        points = set(obj)
        a, b, d, e = _box(obj)
        size = (len(obj) == large)-(len(obj) == small)
        for r, c in obj:
            y, x = r-a, c-b
            inner = a < r < d and b < c < e
            solid = _square(points, r, c)
            yield ((r, c),), (2*r > a+d, 2*c > b+e, 2*r < a+d, 2*c < b+e,
                              y % 2, x % 2, (y % 2, x % 2), solid,
                              size if inner else None, 2*r == s.h-1, 2*c == s.w-1,
                              top < r < bottom and left < c < right,
                              (s.h-1-r) % 2, (s.w-1-c) % 2)


_MASKS = ('lower half', 'right half', 'upper half', 'left half', 'local row parity',
          'local column parity', 'local parity pair', 'in solid 2x2', 'interior by area extremes',
          'grid center row', 'grid center column', 'interior of foreground bounds',
          'parity from bottom edge', 'parity from right edge')


def _learn(engine, pairs, degree, features, names):
    # Each sample is a whole object or one of its pixels. A class can preserve
    # its own color, follow a palette role, or receive a shared output color.
    rows, unchanged = [], []
    for s, answer in pairs:
        engine.tick()
        if features is _traits:
            # Labeling a whole object can never split it. Avoid computing
            # holes, contact graphs and ordering for a rejected silhouette.
            for obj in s.objects(degree, True):
                r, c = obj[0]
                if len(obj) > 1 and any(answer[i][j] != answer[r][c] for i, j in obj):
                    return
        for obj, values in features(s, degree):
            r, c = obj[0]
            target = answer[r][c]
            # Examine edited sites first to discard impossible rules early.
            own = s.g[r][c]
            (unchanged if own == target else rows).append((values, s, own, target))
    if not rows:
        return
    rows.extend(unchanged)

    def learn(name, key, cost):
        engine.tick()
        groups, support = defaultdict(dict), defaultdict(int)
        for props, scene, own, target in rows:
            k = key(props)
            if groups[k].setdefault((scene, own), target) != target or len(groups) > 7:
                return
            support[k] += 1
        # Tiny grids can make a mask look like a literal position. Likewise
        # a cycle is only observable when one example includes a repetition.
        if len(groups) < 2 or (features is _cells and len(rows) < 3 * len(groups)):
            return
        if name in _CYCLES:
            if all(len(s.objects(degree, True)) < 2*_CYCLES[name] for s, _ in pairs):
                return
        table = {}
        for k, group in groups.items():
            label = _expression([(s, own, target) for (s, own), target in group.items()])
            if label is None or (support[k] < 2 and not (name == 'contact colors' and label == 'self')):
                return
            table[k] = label
        if len(set(table.values())) < 2:
            return

        def apply(scene):
            default = 'self' if name == 'contact colors' else None
            out = scene.canvas()
            for obj, properties in features(scene, degree):
                r, c = obj[0]
                value = _paint(scene, scene.g[r][c], table.get(key(properties), default))
                if value is None:
                    return None
                for r, c in obj:
                    out[r][c] = value
            return out

        engine.offer(f'paint by {degree}-connected {name} ({len(table)} classes)',
                     cost + len(table), apply)

    for index, name in enumerate(names):
        if name != 'area':  # The existing area table handles seen sizes.
            learn(name, lambda props: props[index], 5 + (name == 'contact colors'))
    if features is _traits:
        sizes = sorted({props[0] for props, *_ in rows})
        for threshold in sizes[:16]:
            if threshold != sizes[0]:
                learn(f'area >= {threshold}', lambda props: props[0] >= threshold, 5)
            if threshold not in (sizes[0], sizes[-1]):
                learn(f'area = {threshold}', lambda props: props[0] == threshold, 5)


def _templates(s, color, degree, erase):
    """Transfer the colors of a uniquely matching translated silhouette."""
    targets, donors = [], defaultdict(list)
    for obj in s.objects(degree, False):
        if all(s.g[r][c] == color for r, c in obj):
            targets.append(obj)
        else:
            donors[_shape(obj)].append(obj)
    if not targets:
        return None
    out = s.canvas()
    for obj in targets:
        matches = donors.get(_shape(obj), ())
        if len(matches) != 1:
            return None
        for (r, c), (y, x) in zip(sorted(obj), sorted(matches[0])):
            out[r][c] = s.g[y][x]
            if erase:
                out[y][x] = s.bg
    return out


def _frames(s, mode):
    frames = []
    for obj in s.objects(4, True):
        a, b, d, e = _box(obj)
        if (d-a >= 2 and e-b >= 2 and len(obj) == 2*(d-a+e-b)
                and all(r in (a, d) or c in (b, e) for r, c in obj)):
            frames.append((len(obj), a, b, d, e))
    if not frames:
        return None
    out = s.canvas()
    # Outer frames overwrite the results from deeper levels.
    for _, a, b, d, e in sorted(frames):
        cells = [(r, c) for r in range(a+1, d) for c in range(b+1, e) if s.g[r][c] != s.bg]
        if not cells:
            continue
        colors = {s.g[r][c] for r, c in cells}
        if mode == 'swap':
            if len(colors) != 2:
                return None
            x, y = sorted(colors)
            palette = {x: y, y: x}
        else:
            palette = dict.fromkeys(colors, s.g[a][b])
        for r, c in cells:
            out[r][c] = palette[s.g[r][c]]
    return out


def _crossing(s):
    if len(s.colors) < 2:
        return None
    out = s.canvas()
    for obj in s.objects(4, False):
        layers = defaultdict(list)
        for r, c in obj:
            layers[s.g[r][c]].append((r, c))
        if len(layers) < 2:
            continue
        for color, points in layers.items():
            a, b, d, e = _box(points)
            for r in range(a, d+1):
                for c in range(b, e+1):
                    if s.g[r][c] == color:
                        continue
                    # A gap is not a hidden rectangle. At triple overlaps the
                    # visible color alone cannot determine the rear layer.
                    if s.g[r][c] == s.bg or out[r][c] != s.g[r][c]:
                        return None
                    out[r][c] = color
    return out


def _project(s, color, axes, mode, erase):
    """Project a marker onto occupied cells, optionally stopping at an end."""
    if color not in s.colors:
        return None
    out = s.canvas(blank=erase)
    for r, c in s.colors[color]:
        out[r][c] = color
    for axis in axes:
        bands = defaultdict(list)
        for p in s.ink:
            bands[p[axis]].append(p)
        for band in bands.values():
            cells = [p for p in band if s.g[p[0]][p[1]] == color]
            if not cells or len(cells) == len(band):
                continue
            if mode in ('first', 'last'):
                hits = []
                if band[0] < cells[0]:
                    r, c = band[0]
                    hits.append((cells[0 if mode == 'first' else -1], s.g[r][c]))
                if band[-1] > cells[-1]:
                    r, c = band[-1]
                    hits.append((cells[-1 if mode == 'first' else 0], s.g[r][c]))
            else:
                palette = {s.g[r][c] for r, c in band} - {color}
                if len(palette) != 1:
                    continue
                paint, = palette
                hits = [(p, paint) for p in cells]
            for (r, c), paint in hits:
                if out[r][c] not in (color, paint):
                    return None
                out[r][c] = paint
    if mode == 'object':
        for part in _groups(s.g, s.colors[color], 4, False):
            palette = {out[r][c] for r, c in part} - {color}
            if len(palette) > 1:
                return None
            if palette:
                paint, = palette
                for r, c in part:
                    out[r][c] = paint
    return out


def _quadrants(s, color, erase):
    if color not in s.colors:
        return None
    parts = sorted(_groups(s.g, s.colors[color], 4, False), key=len, reverse=True)
    if len(parts) > 1 and len(parts[0]) == len(parts[1]):
        return None
    main = set(parts[0])
    a, b, d, e = _box(main)
    if (d-a) % 2 == 0 or (e-b) % 2 == 0:
        return None
    def quadrant(r, c):
        return 2*r > a+d, 2*c > b+e
    markers = {}
    for r, c in s.ink:
        x = s.g[r][c]
        if (r, c) not in main and markers.setdefault(quadrant(r, c), x) != x:
            return None
    if len(markers) != 4:
        return None
    out = s.canvas(blank=erase)
    for r, c in main:
        out[r][c] = markers[quadrant(r, c)]
    return out


def _bands(s, color):
    """A uniquely colored marker in a panel labels the rest of its strip."""
    if color not in s.colors:
        return None
    bars = {row[0] for row in [*s.g, *zip(*s.g)] if len(set(row)) == 1} - {color, s.bg}
    if len(bars) != 1:
        return None
    out = s.canvas()
    for axis, lines in enumerate((s.g, list(zip(*s.g)))):
        items = defaultdict(list)
        number = 0
        for i, line in enumerate(lines):
            if len(set(line)) == 1 and line[0] in bars:
                number += 1
            else:
                items[number].extend((j, i) if axis else (i, j) for j, x in enumerate(line)
                                     if x != s.bg and x not in bars)
        for band in items.values():
            palette = {s.g[r][c] for r, c in band} - {color}
            if len(palette) == 1:
                marker, = palette
                for r, c in band:
                    if s.g[r][c] == color:
                        if out[r][c] not in (marker, color):
                            return None
                        out[r][c] = marker
    return out


def _join(s, color):
    """Join consecutive identical marks across a third color, skipping dividers."""
    if color not in s.colors:
        return None
    out = s.canvas()
    for axis in (0, 1):
        bands = defaultdict(list)
        for p in s.ink:
            bands[p[axis]].append(p)
        for band in bands.values():
            last, pending = None, []
            for r, c in band:
                x = s.g[r][c]
                if x == color:
                    pending.append((r, c))
                    continue
                if x == last:
                    for y, z in pending:
                        if out[y][z] not in (color, x):
                            return None
                        out[y][z] = x
                last, pending = x, []
    return out


def _contact(s, color, erase):
    if color not in s.colors:
        return None
    out = s.canvas(blank=erase)
    for obj in _groups(s.g, s.colors[color], 4, False):
        palette = {s.g[r+i][c+j] for r, c in obj for i, j in _STEPS[:4] if s.inside(r+i, c+j)}
        palette -= {color, s.bg}
        if len(palette) > 1:
            return None
        paint = next(iter(palette), color)
        for r, c in obj:
            out[r][c] = paint
    return out


def _repair(s, color):
    """Treat a second color as deletable noise obscuring solid blocks."""
    if color not in s.colors or len(s.colors) != 2:
        return None
    paint, = set(s.colors) - {color}
    solid = set(s.colors[paint])
    out = s.canvas()
    for r, c in s.colors[color]:
        out[r][c] = paint if _square(solid, r, c) else s.bg
    return out


def _mark_bends(s):
    """Distinguish outside and inside turns of a contour."""
    empty = [(r, c) for r, row in enumerate(s.g) for c, x in enumerate(row) if x == s.bg]
    outside = set()
    for part in _groups(s.g, empty, 4, False):
        if any(r in (0, s.h-1) or c in (0, s.w-1) for r, c in part):
            outside.update(part)
    out = s.canvas()
    ink = set(s.ink)
    for r, c in s.ink:
        exposed = [(r+i, c+j) for i, j in _STEPS[:4] if (r+i, c+j) not in ink]
        if len(exposed) == 2 and exposed[0][0] != exposed[1][0] and exposed[0][1] != exposed[1][1]:
            out[r][c] = 10 + any(p in outside or not s.inside(*p) for p in exposed)
    return out


def _pair_legend(s, swap):
    """Read an isolated two-column palette and apply its pairs in order."""
    keys = []
    for obj in s.objects(4, False):
        if not 4 <= len(obj) <= 20:
            continue
        a, b, d, e = _box(obj)
        if e == b+1 and len(obj) == 2*(d-a+1) and len({s.g[r][c] for r, c in obj}) > 1:
            keys.append((a, b, d))
    if len(keys) != 1:
        return None
    a, b, d = keys[0]
    pairs = [row[b:b+2] for row in s.g[a:d+1]]
    table = {}
    for color in s.colors:
        value = color
        for x, y in pairs:
            if value == x:
                value = y
            elif swap and value == y:
                value = x
        table[color] = value
    out = s.canvas()
    for r, c in s.ink:
        if not (a <= r <= d and b <= c <= b+1):
            out[r][c] = table[s.g[r][c]]
    return out


def _boxed_key(s, mode):
    """A framed example labels other shapes. Borders may lie along grid edges."""
    keys = []
    for obj in s.objects(4, True):
        a, b, d, e = _box(obj)
        if min(d-a, e-b) < 2:
            continue
        frame = set(obj)
        if any(a < r < d and b < c < e for r, c in obj):
            continue
        if any((r, c) not in frame and r not in (0, s.h-1) and c not in (0, s.w-1)
               for r in range(a, d+1) for c in range(b, e+1) if r in (a, d) or c in (b, e)):
            continue
        content = [(r, c) for r in range(a, d+1) for c in range(b, e+1)
                   if (r, c) not in frame and s.g[r][c] != s.bg]
        if content and len({s.g[r][c] for r, c in content}) == 1:
            keys.append((len(obj) == 2*(d-a+e-b), obj, content))
    if not keys:
        return None
    closed = [k for k in keys if k[0]]
    if len(closed or keys) != 1:
        return None
    _, obj, content = (closed or keys)[0]
    r, c = obj[0] if mode == 'frame' else content[0]
    paint = s.g[r][c]
    out = s.canvas()
    if mode == 'erase color':
        inside = set(content)
        for r, c in s.colors[paint]:
            if (r, c) not in inside:
                out[r][c] = s.bg
    else:
        shape = _shape(content)
        for part in s.objects(4, True):
            if len(part) == len(content) and part[0] not in content and _shape(part) == shape:
                for r, c in part:
                    out[r][c] = paint
    return out


def _route(s, color, marker, avoid):
    """Mark the union of the shortest paths through the supplied road color."""
    if len(s.colors.get(marker, ())) != 2 or color not in s.colors:
        return None
    start, end = s.colors[marker]
    allowed = set(s.colors[color]) | {start, end}
    if avoid:
        allowed -= {(r+i, c+j) for r, c in s.ink if (r, c) not in allowed for i, j in _STEPS[:avoid]}
        if start not in allowed or end not in allowed:
            return None
    def distances(origin):
        dist, queue = {origin: 0}, [origin]
        for r, c in queue:
            for i, j in _STEPS[:4]:
                p = r+i, c+j
                if p in allowed and p not in dist:
                    dist[p] = dist[r, c]+1
                    queue.append(p)
        return dist
    left = distances(start)
    if end not in left:
        return None
    right = distances(end)
    out = s.canvas()
    for r, c in left.keys() & right.keys():
        if left[r, c] + right[r, c] == left[end]:
            out[r][c] = marker
    return out


def _transfers(engine, pairs):
    if all(len(s.colors) == 1 for s, _ in pairs):
        engine.offer('paint outside and inside bends', 5, _mark_bends, recolor='marks', mask='binary')
    if not all(len(s.colors) >= 2 for s, _ in pairs):
        return
    for mode, label in [('frame', 'paint matching silhouettes in frame color'),
                        ('content', 'copy color of framed silhouette to matching shapes'),
                        ('erase color', 'erase other occurrences of the framed color')]:
        engine.offer(label, 6, partial(_boxed_key, mode=mode))
    for swap in (False, True):
        engine.offer(f'apply palette pairs in order, swap={swap}', 6, lambda s: _pair_legend(s, swap))
    engine.offer('reverse overlapping rectangle layers', 5, _crossing)
    engine.offer('repaint contents in outer frame color', 5, partial(_frames, mode='color'))
    engine.offer('swap two colors inside frames', 5, partial(_frames, mode='swap'))
    edits = [{s.g[r][c] for r, c in s.ink if out[r][c] not in (s.bg, s.g[r][c])}
             for s, out in pairs]
    if not all(len(row) == 1 for row in edits):
        return
    colors = [next(iter(row)) for row in edits]
    keys = [role for role in ('common', 'rare')
            if all(s.color_roles.get(role) == color for (s, _), color in zip(pairs, colors))]
    if len(set(colors)) == 1:
        keys.append(colors[0])
    erased = any(out[r][c] == s.bg for s, out in pairs for r, c in s.ink)
    paint = {out[r][c] for s, out in pairs for r, c in s.ink if out[r][c] != s.g[r][c]}
    for key in keys:
        def source(s):
            return key if isinstance(key, int) else s.color_roles.get(key)
        for degree in (4, 8):
            engine.offer(f'copy {degree}-connected matching templates to {key}, erase={erased}',
                         5 + erased, lambda s: _templates(s, source(s), degree, erased))
        engine.offer(f'color {key} by quadrant markers, erase={erased}', 6,
                     lambda s: _quadrants(s, source(s), erased))
        engine.offer(f'color {key} by touching markers, erase={erased}', 5,
                     lambda s: _contact(s, source(s), erased))
        if erased:
            engine.offer(f'remove {key} and restore obscured squares', 5,
                         lambda s: _repair(s, source(s)))
        else:
            if len(paint) == 1:
                marker, = paint
                for avoid in (0, 4, 8):
                    # Prefer no implicit obstacle buffer. If one is needed, leave
                    # a full cell of clearance unless the pairs require a corner cut.
                    engine.offer(f'join {marker} through {key} by shortest paths, avoid={avoid}',
                                 6 + bool(avoid) + (avoid == 4), lambda s: _route(s, source(s), marker, avoid))
            engine.offer(f'color {key} by row or column of panels', 6, lambda s: _bands(s, source(s)))
            engine.offer(f'join identical marks on {key}', 6, lambda s: _join(s, source(s)))
        for axes, direction in [((0,), 'rows'), ((1,), 'columns'), ((0, 1), 'rows and columns')]:
            for mode in ('all', 'first', 'last', 'object'):
                engine.offer(f'project onto {key} along {direction}, {mode}, erase={erased}',
                             5 + (mode != 'all') + erased,
                             lambda s: _project(s, source(s), axes, mode, erased))


def infer_objects(engine):
    """Check object relations as alternatives to complex early fits."""
    if simple_fit(engine.groups):
        return
    pairs = list(zip(engine.scenes, engine.answers))
    _transfers(engine, pairs)
    for degree in (4, 8):
        _learn(engine, pairs, degree, _traits, _TRAITS)
        _learn(engine, pairs, degree, _cells, _MASKS)
