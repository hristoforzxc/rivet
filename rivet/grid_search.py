"""Bounded, offline induction over small integer grids, using only supplied examples.

A rule is a deterministic transform, optionally followed by a single palette
substitution learned jointly from all example cells. Unseen ordinary colors
are preserved. Unseen mask classes invalidate the rule. No task lookup or
external data. 'unique' describes this grammar, not ground truth.
"""
from collections import Counter
from functools import cached_property, partial
from time import perf_counter_ns

from .grids import _pair, _valid
from .grid_ranking import alternating, crop_axes, ordered, paired_colors


class _Limit(Exception):
    """The search was cut short, so a single forecast is not a consensus."""


class _Search:
    def __init__(self, data, max_rules, deadline):
        # Identical training pairs add no constraints. Keep contradictory
        # labels, and preserve the full query sequence even when it repeats.
        def frozen(g):
            return tuple(map(bytes, g))
        pairs = {(frozen(p['input']), frozen(p['output'])): p for p in data['train']}
        self.inputs = [p['input'] for p in pairs.values()]
        self.answers = [p['output'] for p in pairs.values()]
        test_ids = {}
        self.test_order = []
        for p in data['test']:
            i = test_ids.setdefault(frozen(p['input']), len(test_ids))
            if i + len(self.answers) == len(self.inputs):
                self.inputs.append(p['input'])
            self.test_order.append(i)
        self.limit, self.deadline = max_rules, deadline
        # Inverse-transformed predictions are ranked against the original
        # examples, even if an alternative frame supplied the first fit.
        self.original = self.inputs, self.answers
        self.checked = self.matches = 0
        self.groups = {}
        self.scenes = []
        self.context = ''
        self.extra = 0
        self.restore = None

    def tick(self):
        if perf_counter_ns() >= self.deadline:
            raise _Limit

    def offer(self, name, cost, transform, *, recolor=False, mask='paint'):
        """Reject at the first contradiction. Never learn from a query grid."""
        if self.checked >= self.limit:
            raise _Limit
        self.checked += 1
        palette = {}
        witnesses = {}
        for scene, target in zip(self.scenes, self.answers):
            self.tick()
            trial = transform(scene)
            if not trial or len(trial) != len(target) or len(trial[0]) != len(target[0]):
                return
            if not recolor:
                if trial != target:
                    return
                continue
            for row, wanted in zip(trial, target):
                if len(row) != len(wanted):
                    return
                for a, b in zip(row, wanted):
                    if recolor == 'marks' and a < 10:
                        if a != b:
                            return
                        continue
                    if palette.setdefault(a, b) != b:
                        return
                    if a < 10 and a != b and witnesses.setdefault(a, scene) is not scene:
                        witnesses[a] = None

        # Freeze a copy of every query prediction, preserving shapes and order.
        # Symbols >=10 denote masks, for which no unseen class can be guessed.
        predictions = []
        for scene in self.scenes[len(self.answers):]:
            self.tick()
            trial = transform(scene)
            if not trial or not 1 <= len(trial) <= 30 or not 1 <= len(trial[0]) <= 30:
                return
            rows = []
            for row in trial:
                if len(row) != len(trial[0]):
                    return
                values = bytes(palette.get(x, x) for x in row) if palette else bytes(row)
                if max(values) > 9:
                    return
                rows.append(values)
            if self.restore is not None:
                rows = map(bytes, self.restore(rows))
            predictions.append(tuple(rows))
        def symbol(a):
            if a < 10:
                return str(a)
            if mask == 'occupancy':
                return 'mask' + str(a-10)
            if mask == 'binary':
                return 'yes' if a == 11 else 'no'
            return 'paint'
        changes = [f'{symbol(a)}->{b}' for a, b in sorted(palette.items()) if a != b]
        if changes:
            name += ', map ' + ' '.join(changes)
        key = tuple(predictions)
        if len(self.groups) >= 64 and key not in self.groups:
            raise _Limit
        self.matches += 1
        rule = name + self.context
        score = cost + self.extra + (1 + len(changes) if changes else 0)
        if recolor is True and len(self.answers) > 1:
            # Occurrences in the same image cannot corroborate an arbitrary
            # literal substitution. Named masks express roles, not colors.
            score += 2*sum(scene is not None for scene in witnesses.values())
        choice = score, len(rule), rule
        old, votes = self.groups.get(key, (choice, 0))
        self.groups[key] = min(old, choice), votes + 1

    def result(self, limit, truncated):
        status = 'none' if not self.groups else 'unique' if len(self.groups) == 1 else 'ambiguous'
        ranked = None
        if len(self.groups) > 1 and len(self.answers) > 1 and not truncated:
            try:
                ranked = ordered(*self.original, self.groups, self.tick)
                self.tick()
            except _Limit:
                truncated = True
                ranked = None
        if ranked is None:
            ranked = sorted(self.groups.items(), key=lambda item: (item[1][0][0], -item[1][1], item[1][0]))
        candidates = [dict(rule=rule, complexity=cost, support=support,
                           predictions=[[list(row) for row in grids[i]] for i in self.test_order])
                      for grids, ((cost, _, rule), support) in ranked[:limit]]
        return dict(status='truncated' if truncated else status, checked=self.checked,
                    matches=self.matches, candidates=candidates)


def _transpose(g):
    return [list(row) for row in zip(*g)]


def _mirror(g):
    return [row[::-1] for row in g]


_GEOMETRY = (
    ('identity', lambda g: g), ('mirror left-right', _mirror), ('mirror top-bottom', lambda g: g[::-1]),
    ('rotate 180', lambda g: _mirror(g[::-1])), ('transpose', _transpose),
    ('rotate clockwise', lambda g: _transpose(g[::-1])), ('rotate counterclockwise', lambda g: _transpose(g)[::-1]),
    ('reflect anti-diagonal', lambda g: _transpose(_mirror(g[::-1]))),
)
_STEPS = ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))


def _box(points):
    if not points:
        return None
    rows, cols = zip(*points)
    return min(rows), min(cols), max(rows), max(cols)


def _crop(g, box, inset=0):
    if box:
        top, left, bottom, right = box
        if bottom-top >= 2*inset and right-left >= 2*inset:
            return [row[left+inset:right+1-inset] for row in g[top+inset:bottom+1-inset]]


def _groups(g, points, degree, monochrome):
    remaining = set(points)
    steps = _STEPS[:degree]
    for start in points:
        if start not in remaining:
            continue
        remaining.remove(start)
        group = [start]
        for r, c in group:
            for dr, dc in steps:
                p = r+dr, c+dc
                if p in remaining and (not monochrome or g[p[0]][p[1]] == g[r][c]):
                    remaining.remove(p)
                    group.append(p)
        yield group


class _Scene:
    def __init__(self, grid, bg):
        self.g, self.bg = grid, bg
        self.h, self.w = len(grid), len(grid[0])
        self.parts, self.selected, self.strokes = {}, {}, {}

    @cached_property
    def ink(self):
        return [(r, c) for r, row in enumerate(self.g) for c, x in enumerate(row) if x != self.bg]

    @cached_property
    def bounds(self):
        return _box(self.ink)

    @cached_property
    def colors(self):
        colors = {}
        for r, c in self.ink:
            colors.setdefault(self.g[r][c], []).append((r, c))
        return colors

    def objects(self, degree, mono):
        key = degree, mono
        if key not in self.parts:
            self.parts[key] = list(_groups(self.g, self.ink, degree, mono))
        return self.parts[key]

    def canvas(self, blank=False):
        return [[self.bg]*self.w for _ in self.g] if blank else [row[:] for row in self.g]

    def inside(self, r, c):
        return 0 <= r < self.h and 0 <= c < self.w

    @cached_property
    def color_roles(self):
        roles = {'background': self.bg}
        if self.colors:
            for key, choose in (('rare', min), ('common', max)):
                n = choose(map(len, self.colors.values()))
                winners = [x for x, cells in self.colors.items() if len(cells) == n]
                if len(winners) == 1:
                    roles[key] = winners[0]
        return roles


def _compress(rows):
    return [row for i, row in enumerate(rows) if i == 0 or row != rows[i-1]]


def _period(rows):
    for length in range(1, len(rows)+1):
        if len(rows) % length == 0 and rows[length:] == rows[:-length]:
            return rows[:length]


def _resize(scene, sy, sx, mode):
    h, w, g = scene.h, scene.w, scene.g
    if sy*h > 30 or sx*w > 30:
        return None
    if mode == 'stretch':
        return [[x for x in row for _ in range(sx)] for row in g for _ in range(sy)]
    if mode == 'tile':
        return [row*sx for row in g]*sy
    def idx(i, n):
        return i % n if (i//n) % 2 == 0 else n - 1 - i % n
    return [[g[idx(i, h)][idx(j, w)] for j in range(sx*w)] for i in range(sy*h)]


def _geometry(engine):
    for i, (name, func) in enumerate(_GEOMETRY):
        engine.offer(name, int(i != 0), lambda s: func(s.g), recolor=True)
    if len(engine.answers) > 1 and (exchange := paired_colors(engine.inputs, engine.answers)):
        swaps = [(a, b) for a, b in sorted(exchange.items()) if a < b]
        engine.offer(f'exchange paired colors {swaps}', 1 + len(swaps),
                     lambda s: [[exchange.get(x, x) for x in row] for row in s.g])
    for name, func in [('collapse repeated rows/cols', _compress), ('smallest repeating tile', _period)]:
        engine.offer(name, 2, lambda s: _transpose(func(_transpose(func(s.g)))), recolor=True)
    first, out = engine.scenes[0], engine.answers[0]
    h, w = len(out), len(out[0])
    if (h, w) != (first.h, first.w) and h % first.h == w % first.w == 0:
        sy, sx = h // first.h, w // first.w
        for mode in ('stretch', 'tile', 'mirror tile'):
            engine.offer(f'{mode} {sy}x{sx}', 2, lambda s: _resize(s, sy, sx, mode), recolor=True)
    if (h, w) != (first.h, first.w) and first.h % h == first.w % w == 0:
        sy, sx = first.h // h, first.w // w
        # A partial final stride could coincidentally have the target shape.
        # Require the integral sampling ratio in every labeled example.
        if any((s.h, s.w) != (sy*len(g), sx*len(g[0]))
               for s, g in zip(engine.scenes, engine.answers)):
            return
        for dy, dx in dict.fromkeys(((0, 0), (sy-1, sx-1), (sy//2, sx//2))):
            engine.offer(f'sample every {sy}x{sx} from {dy},{dx}', 3,
                         lambda s: [row[dx::sx] for row in s.g[dy::sy]], recolor=True)


def _panels(s, vertical, count):
    n = s.h if vertical else s.w
    length = n // count
    if not length or n % count not in (0, count-1):
        return None
    step = length + int(n % count != 0)
    if vertical:
        return [s.g[i:i+length] for i in range(0, n, step)]
    return [[row[i:i+length] for row in s.g] for i in range(0, n, step)]


def _combine(s, vertical, count, operation):
    panels = _panels(s, vertical, count)
    if not panels:
        return None
    if operation == 'last on top':
        panels.reverse()
    def pixel(colors):
        if operation in ('first on top', 'last on top'):
            return next((x for x in colors if x != s.bg), s.bg)
        mask = sum((x != s.bg) << i for i, x in enumerate(colors))
        # The two symbols for common binary operations also handle test cases
        # with a previously unseen combination of two foreground pixels.
        if operation == 'occupancy':
            return 10 + mask
        if operation == 'union':
            return 10 + bool(mask)
        if operation == 'intersection':
            return 10 + (mask == (1 << count)-1)
        return 10 + (mask.bit_count() % 2)
    return [[pixel(colors) for colors in zip(*rows)] for rows in zip(*panels)]


def _self_tile(s, mono):
    if s.h**2 > 30 or s.w**2 > 30:
        return None
    return [[(color if mono else x) if x != s.bg and color != s.bg else s.bg
             for color in band for x in row] for band in s.g for row in s.g]


def _summarize(s, separator):
    def bands(rows):
        groups = []
        last_divider = True
        for i, row in enumerate(rows):
            if all(x == separator for x in row):
                last_divider = True
            else:
                if last_divider:
                    groups.append([])
                groups[-1].append(i)
                last_divider = False
        return groups
    rows, cols = bands(s.g), bands(_transpose(s.g))
    if not rows or not cols or len(rows)*len(cols) < 2:
        return None
    def dominant(rr, cc):
        counts = Counter(s.g[r][c] for r in rr for c in cc if s.g[r][c] != s.bg)
        return counts.most_common(1)[0][0] if counts else s.bg
    return [[dominant(rr, cc) for cc in cols] for rr in rows]


def _partitions(engine):
    s, out = engine.scenes[0], engine.answers[0]
    h, w = len(out), len(out[0])
    if h == s.h**2 and w == s.w**2:
        for mono in (False, True):
            engine.offer(('monochrome ' if mono else '') + 'tile at each foreground pixel', 4,
                         lambda g: _self_tile(g, mono), recolor=True)
    for vertical, axis in ((False, 'column'), (True, 'row')):
        for count in (2, 3, 4):
            shape = (s.h//count, s.w) if vertical else (s.h, s.w//count)
            if (h, w) != shape:
                continue
            for op in ('first on top', 'last on top', 'union', 'intersection', 'xor', 'occupancy'):
                engine.offer(f'{count} {axis} panels, {op}', 3 + (op == 'occupancy'),
                             lambda g: _combine(g, vertical, count, op), recolor=True,
                             mask='occupancy' if op == 'occupancy' else 'binary')
    dividers = {row[0] for row in s.g + _transpose(s.g) if len(set(row)) == 1}
    for separator in sorted(dividers):
        engine.offer(f'divide at {separator} lines, take each panel foreground mode', 4,
                     lambda g: _summarize(g, separator), recolor=True)


def _shape(points):
    top, left, _, _ = _box(points)
    return tuple(sorted((r-top, c-left) for r, c in points))


def _select(objects, kind):
    if not objects:
        return None
    if kind == 'unique shape':
        shapes = [_shape(obj) for obj in objects]
        counts = Counter(shapes)
        selected = [obj for obj, shape in zip(objects, shapes) if counts[shape] == 1]
        return selected[0] if len(selected) == 1 else None
    if kind == 'unique size':
        counts = Counter(map(len, objects))
        selected = [obj for obj in objects if counts[len(obj)] == 1]
        return selected[0] if len(selected) == 1 else None
    keys = {'largest': len, 'smallest': lambda obj: -len(obj),
            'top': lambda obj: -min(r for r, c in obj), 'bottom': lambda obj: max(r for r, c in obj),
            'left': lambda obj: -min(c for r, c in obj), 'right': lambda obj: max(c for r, c in obj)}
    return max(objects, key=keys[kind])


def _object_view(s, selected, action):
    obj, box = selected
    if not obj:
        return None
    if action == 'crop':
        return _crop(s.g, box)
    if action == 'inside':
        return _crop(s.g, box, 1)
    if action == 'color':
        r, c = obj[0]
        return [[s.g[r][c]]]
    g = s.canvas(blank=action != 'erase')
    for r, c in obj:
        g[r][c] = s.bg if action == 'erase' else s.g[r][c]
    return _crop(g, box) if action == 'isolate' else g


def _regions(s, degree, exterior):
    g = s.canvas()
    empty = [(r, c) for r, row in enumerate(s.g) for c, x in enumerate(row) if x == s.bg]
    for region in _groups(s.g, empty, degree, False):
        touches = any(r in (0, s.h-1) or c in (0, s.w-1) for r, c in region)
        color = 10
        if exterior is None and not touches:
            border = {s.g[r+dr][c+dc] for r, c in region for dr, dc in _STEPS[:4]}
            border.discard(s.bg)
            if len(border) != 1:
                continue
            color, = border
        elif exterior != touches:
            continue
        for r, c in region:
            g[r][c] = color
    return g


def _grow(s, steps):
    g = s.canvas()
    for r, c in s.ink:
        for dr, dc in steps:
            y, x = r+dr, c+dc
            if s.inside(y, x) and s.g[y][x] == s.bg:
                g[y][x] = 10
    return g


def _classify(s, degree, mono, kind, *, keep=None):
    objects = s.objects(degree, mono)
    largest = max(map(len, objects), default=0)
    smallest = min(map(len, objects), default=0)
    g = s.canvas()
    for obj in objects:
        if kind == 'largest':
            select = len(obj) == largest
        elif kind == 'smallest':
            select = len(obj) == smallest
        elif kind == 'single pixel':
            select = len(obj) == 1
        elif kind == 'on border':
            select = any(r in (0, s.h-1) or c in (0, s.w-1) for r, c in obj)
        else:
            y, x, bottom, right = _box(obj)
            select = (bottom-y+1)*(right-x+1) == len(obj)
        if keep is not None and select == keep:
            continue
        for r, c in obj:
            g[r][c] = 10 + select
    return g


def _object_paint(s, degree, mono, style):
    mirror = style.startswith('mirror')
    g = s.canvas(blank=mirror)
    for obj in s.objects(degree, mono):
        top, left, bottom, right = _box(obj)
        if style == 'remove dots':
            if len(obj) == 1:
                g[top][left] = s.bg
        elif mirror:
            for r, c in obj:
                y, x = (r, left+right-c) if style == 'mirror x' else (top+bottom-r, c)
                if g[y][x] != s.bg:
                    return None  # Two reflected objects would overlap.
                g[y][x] = s.g[r][c]
        else:
            color = s.g[obj[0][0]][obj[0][1]]
            for r in range(top, bottom+1):
                for c in range(left, right+1):
                    if g[r][c] == s.bg and (style == 'fill box' or r in (top, bottom) or c in (left, right)):
                        g[r][c] = color
    return g


def _objects(engine, same, *, add=True, erase=True, conserved=True):
    first, out = engine.scenes[0], engine.answers[0]
    one = len(out) == len(out[0]) == 1
    height, width = len(out), len(out[0])
    if first.bounds:
        top, left, bottom, right = first.bounds
        shape = bottom-top+1, right-left+1
        for index, (name, func) in enumerate(_GEOMETRY):
            if (shape if index < 4 else shape[::-1]) != (height, width):
                continue
            def crop(s):
                return func(_crop(s.g, s.bounds)) if s.bounds else None
            engine.offer('crop foreground' + (', '+name if name != 'identity' else ''),
                         2 + (name != 'identity'), crop, recolor=True)
    if one:
        engine.offer('background color', 2, lambda s: [[s.bg]])
    for degree, mono in ((0, True), (4, False), (4, True), (8, False), (8, True)):
        label = 'color' if not degree else f'{degree}-connected ' + ('single-color ' if mono else '') + 'object'
        def objects(s):
            return list(s.colors.values()) if not degree else s.objects(degree, mono)
        kinds = ['largest', 'smallest', 'unique size', 'unique shape', 'top', 'bottom', 'left', 'right']
        # On a canvas of unchanged size, isolating, cropping or erasing an
        # object cannot change any cell to a different foreground color.
        for kind in kinds if (not same or erase) and objects(first) else ():
            # An outlier is defined by the collection itself. Selecting
            # an extremum also chooses a direction and, for location, an axis.
            cost = 2 if kind.startswith('unique') else 4 if kind in ('largest', 'smallest') else 5
            # A palette map cannot repair an impossible rectangle. Resolve
            # the first object once, before spending any template budget.
            key = degree, mono, kind
            obj = _select(objects(first), kind)
            if not obj:
                continue
            box = _box(obj)
            first.selected[key] = obj, box
            top, left, bottom, right = box
            shape = bottom-top+1, right-left+1
            actions = []
            if shape == (height, width):
                actions.extend(('crop', 'isolate'))
            elif shape == (height+2, width+2):
                actions.append('inside')
            if same:
                actions += ['keep', 'erase']
            if one and mono:
                actions += ['color']
            for action in actions:
                def view(s):
                    if key not in s.selected:
                        obj = _select(objects(s), kind)
                        s.selected[key] = obj, _box(obj)
                    return _object_view(s, s.selected[key], action)
                engine.offer(f'{action} {kind} {label}', cost + (action == 'inside'), view, recolor=not same)
        if same and degree:
            paint = []
            if add:
                paint.extend(('fill box', 'outline box'))
            if erase:
                paint.append('remove dots')
            if conserved:
                paint.extend(('mirror x', 'mirror y'))
            for action in paint:
                engine.offer(f'{action} per {label}', 4, lambda s: _object_paint(s, degree, mono, action))
            if all(x != first.bg or y == x for row, target in zip(first.g, out) for x, y in zip(row, target)):
                # A one-sided repaint need not memorize the colors of the objects it keeps.
                for keep in (True, False):
                    which = 'non-isolated' if keep else 'isolated'
                    engine.offer(f'paint {which} pixels per {label}', 2,
                                 lambda s: _classify(s, degree, mono, 'single pixel', keep=keep),
                                 recolor='marks')
                for kind in ('largest', 'smallest', 'single pixel', 'on border', 'solid rectangle'):
                    engine.offer(f'classify {label} as {kind}', 4,
                                 lambda s: _classify(s, degree, mono, kind), recolor='marks', mask='binary')


def _strokes(s, dr, dc):
    # All points on one line have the same determinant. In row-major order,
    # either row or column is a monotonic coordinate along that line.
    spans = {}
    for r, c in s.ink:
        line = spans.setdefault(r*dc-c*dr, {})
        pos = r if dr else c
        line.setdefault(s.g[r][c], [pos, pos])[1] = pos
    joins, rays = [], []
    for r, row in enumerate(s.g):
        for c, x in enumerate(row):
            if x != s.bg or not (line := spans.get(r*dc-c*dr)):
                continue
            rays.append((r, c, next(reversed(line))))
            pos = r if dr else c
            for color, (start, stop) in reversed(line.items()):
                if start < pos < stop:
                    joins.append((r, c, color))
                    break
    return joins, rays


def _lines(s, directions, extend, marked):
    g = s.canvas()
    for step in directions:
        if step not in s.strokes:
            s.strokes[step] = _strokes(s, *step)
        for r, c, color in s.strokes[step][extend]:
            g[r][c] = 10 if marked else color
    return g


def _bar(s, vertical):
    lines = _transpose(s.g) if vertical else s.g
    bars = [i for i, line in enumerate(lines) if line[0] != s.bg and len(set(line)) == 1]
    return bars[0] if len(bars) == 1 else None


def _symmetry(s, vertical, marker, keep):
    axis = (s.w if vertical else s.h)-1
    if marker:
        bar = _bar(s, vertical)
        if bar is None:
            return None
        axis = 2*bar
    g = s.canvas(blank=not keep)
    for r, c in s.ink:
        y, x = (r, axis-c) if vertical else (axis-r, c)
        if s.inside(y, x) and g[y][x] == s.bg:
            g[y][x] = s.g[r][c]
    return g


def _pack(s, dr, dc):
    lines = _transpose(s.g) if dr else s.g
    moved = []
    for line in lines:
        ink = [x for x in line if x != s.bg]
        gap = [s.bg]*(len(line)-len(ink))
        moved.append(ink+gap if dr+dc < 0 else gap+ink)
    return _transpose(moved) if dr else moved


def _move_objects(s, dr, dc, degree, toward_bar=False):
    # Pack rigid components nearest the destination edge first. Pixels retain
    # their offsets; an occupied cell halts the whole shape.
    g = s.canvas()
    if toward_bar:
        axis = int(bool(dc))
        bar = _bar(s, axis)
        if bar is None:
            return None
        moving = [p for p in s.ink if p[axis] != bar]
        objects = _groups(s.g, moving, degree, False)
        order = lambda obj: -min(abs(p[axis]-bar) for p in obj)
    else:
        objects = s.objects(degree, False) if degree else [s.ink]
        order = lambda obj: max((r*dr+c*dc for r, c in obj), default=0)
    for obj in sorted(objects, key=order, reverse=True):
        if not obj:
            continue
        if toward_bar:
            sign = 1 if obj[0][axis] < bar else -1
            dr, dc = (0, sign) if axis else (sign, 0)
        for r, c in obj:
            g[r][c] = s.bg
        n = 0
        while all(s.inside(r+(n+1)*dr, c+(n+1)*dc) and g[r+(n+1)*dr][c+(n+1)*dc] == s.bg
                  for r, c in obj):
            n += 1
        for r, c in obj:
            g[r+n*dr][c+n*dc] = s.g[r][c]
    return g


def _shift(s, dr, dc):
    g = s.canvas(blank=True)
    for r, c in s.ink:
        if s.inside(r+dr, c+dc):
            g[r+dr][c+dc] = s.g[r][c]
    return g


def _in_place(engine, *, add=True, conserved=True):
    first = engine.scenes[0]
    out = _Scene(engine.answers[0], first.bg)
    if first.bounds and out.bounds:
        dr, dc = out.bounds[0]-first.bounds[0], out.bounds[1]-first.bounds[1]
        if dr or dc:
            engine.offer(f'translate by row {dr}, col {dc}', 3, lambda s: _shift(s, dr, dc))
    for dr, dc in _STEPS[:4] if conserved else ():
        name = {(0, 1): 'right', (1, 0): 'down', (-1, 0): 'up', (0, -1): 'left'}[dr, dc]
        engine.offer('pack pixels '+name, 2, lambda s: _pack(s, dr, dc))
        for degree in (0, 4, 8):
            label = f'{degree}-connected objects' if degree else 'all foreground'
            engine.offer(f'slide {label} {name}', 3 + bool(degree), lambda s: _move_objects(s, dr, dc, degree))
    for vertical, axis in ((True, 'vertical'), (False, 'horizontal')):
        for degree in (4, 8) if conserved else ():
            engine.offer(f'slide {degree}-connected objects to {axis} bar', 4,
                         lambda s: _move_objects(s, int(not vertical), int(vertical), degree, True))
        for marker, keep in ((False, True), (True, True), (True, False)):
            if keep and not add:
                continue
            name = ('complete' if keep else 'reflect') + ' across ' + axis + (' bar' if marker else ' center')
            engine.offer(name, 3, lambda s: _symmetry(s, vertical, marker, keep))
    if not add:
        return
    for label, steps in [('orthogonal', _STEPS[:4]), ('diagonal', _STEPS[4:]), ('all', _STEPS)]:
        engine.offer('paint '+label+' adjacent background', 3, lambda s: _grow(s, steps), recolor='marks')
    for degree in (4, 8):
        engine.offer(f'fill {degree}-connected holes in enclosing color', 3,
                     lambda s: _regions(s, degree, None))
        for outside in (False, True):
            name = 'edge background' if outside else 'holes'
            engine.offer(f'fill {degree}-connected {name}', 3, lambda s: _regions(s, degree, outside), recolor='marks')
    for label, directions in (('rows', _STEPS[:1]), ('columns', _STEPS[1:2]), ('rows+cols', _STEPS[:2]),
                              ('diagonals', _STEPS[4:6]), ('all axes', _STEPS[:2]+_STEPS[4:6])):
        for extend in (False, True):
            for marked in (False, True):
                name = ('extend' if extend else 'join') + ' same colors on ' + label
                engine.offer(name, 3 + marked + extend, lambda s: _lines(s, directions, extend, marked),
                             recolor='marks' if marked else False)


def _constant_ground(grids, answers):
    """Prefer a stable ground inferred exclusively from labeled examples."""
    if len(answers) < 2:
        return 0
    inputs = grids[:len(answers)]
    counts = [Counter(x for row in g for x in row) for g in inputs]
    common = set.intersection(*map(set, counts))
    outputs = Counter(x for g in answers for row in g for x in row)
    total = sum(counts, outputs)
    # A shared ground may be a minority in a dense example. Aggregate
    # both sides so a dominant object that is painted over loses its vote.
    majority, n = total.most_common(1)[0]
    if majority in common and 2*n > total.total():
        return majority
    # The only shared pigment can also be the canvas on which all edits
    # are made, even when much of that canvas is already covered.
    if (len(common) == 1 and common <= outputs.keys()
            and all(len(a) == len(b) and len(a[0]) == len(b[0]) for a, b in zip(inputs, answers))):
        edited = {x for a, b in zip(inputs, answers) for u, v in zip(a, b) for x, y in zip(u, v) if x != y}
        if common == edited:
            return next(iter(common))
    # An expanded drawing can omit the ground, including in a fully
    # occupied example. Require independent witnesses in at least two inputs.
    observed = Counter(x for count in counts for x in count)
    missing = {x for x, n in observed.items() if n >= 2} - outputs.keys()
    if len(missing) == 1 and all(len(dst) > len(src) and len(dst[0]) > len(src[0])
                                 for src, dst in zip(inputs, answers)):
        return next(iter(missing))
    return 0


def _backgrounds(grids, answers=()):
    def mode(values):
        return Counter(values).most_common(1)[0][0]
    def border(g):
        return mode(x for r, row in enumerate(g) for c, x in enumerate(row)
                    if r in (0, len(g)-1) or c in (0, len(row)-1))
    seen = set()
    ground = _constant_ground(grids, answers)
    for name, key in [(str(ground), lambda g: ground), ('0', lambda g: 0),
                      ('mode', lambda g: mode(x for row in g for x in row)),
                      ('border mode', border)]:
        colors = tuple(map(key, grids))
        if colors not in seen:
            yield name, colors
            seen.add(colors)


def _scene_rules(engine, same, *, reoriented=False):
    """Share the original counters, clock and complete-fit check across frames."""
    if not reoriented:
        _partitions(engine)
        if same:
            first, goal = engine.scenes[0], engine.answers[0]
            changes = {(x, y) for row, target in zip(first.g, goal)
                       for x, y in zip(row, target) if x != y}
            add = all(x == first.bg for x, _ in changes)
            erase = all(y == first.bg for _, y in changes)
            conserved = (not changes or (not add and not erase
                         and Counter(x for row in first.g for x in row) == Counter(x for row in goal for x in row)))
            _in_place(engine, add=add, conserved=conserved)
            _objects(engine, same, add=add, erase=erase, conserved=conserved)
        else:
            _objects(engine, same)
    if len(engine.answers) < 2:
        return
    from .grid_relations import induce
    induce(engine, same, reoriented=reoriented)
    if not same:
        from .grid_layouts import propose_layouts
        propose_layouts(engine)
    from .grid_panels import infer_panels
    infer_panels(engine, same)
    from .grid_counts import summarize
    summarize(engine)
    if not same:
        from .grid_extract import infer_extractions
        infer_extractions(engine)
        from .grid_composition import infer_compositions
        infer_compositions(engine)


def _shared_backgrounds(engine, defaults):
    """Rank constant pigments by evidence in labeled examples only.

    The background of an expanded drawing may be absent from its input. A
    common output color is therefore also eligible. Suppress duplicates of
    the ordinary background policies, including their query assignments.
    """
    src = [Counter(x for row in g for x in row) for g in engine.inputs[:len(engine.answers)]]
    dst = [Counter(x for row in g for x in row) for g in engine.answers]
    present = set.intersection(*map(set, src)) | set.intersection(*map(set, dst))
    total = sum(src + dst, Counter())
    known = {colors for _, colors in defaults}
    for color in sorted(present, key=lambda v: -total[v])[:3]:
        colors = (color,) * len(engine.inputs)
        if colors not in known:
            yield str(color), colors


def _recover_structure(engine, same, defaults):
    """Reopen just the skipped family when no fit preserves a witnessed relation."""
    if len(engine.answers) < 2:
        return
    inputs, answers = engine.original
    queries = inputs[len(answers):]
    engine.tick()
    if same:
        if not all(alternating(a, b) for a, b in zip(inputs, answers)):
            return
        if any(all(alternating(a, b) for a, b in zip(queries, group)) for group in engine.groups):
            return
        from .grid_extension_routes import _regions
    else:
        if not engine.groups:
            return
        axes = set.intersection(*(crop_axes(a, b) for a, b in zip(inputs, answers)))
        if not axes or any(all(axes <= crop_axes(a, b) for a, b in zip(queries, group))
                           for group in engine.groups):
            return
        from .grid_counts import _symmetric

    for index, (name, colors) in enumerate(defaults):
        engine.tick()
        engine.scenes = [_Scene(g, color) for g, color in zip(inputs, colors)]
        engine.context, engine.extra = ', bg=' + name, int(index != 0)
        if same:
            # The existing region rule roots its coloring in one corner.
            # These four self-inverse frames cover each possible anchor once.
            for label, frame in _GEOMETRY[:4]:
                def paint(s, frame=frame):
                    out = _regions(_Scene(frame(s.g), s.bg))
                    return frame(out) if out else None
                engine.offer('alternate region colors, frame=' + label, 8, paint, recolor='marks')
        else:
            for axis in sorted(axes):
                for degree in (4, 8):
                    engine.offer(f'crop only {degree}-connected object with {axis} symmetry', 4,
                                 partial(_symmetric, degree=degree, horizontal=axis == 'horizontal'))


def _fallback(engine, same, defaults):
    """Try a common ground and alternate reading directions after a miss."""
    if engine.groups or len(engine.answers) < 2:
        return
    for name, colors in _shared_backgrounds(engine, defaults):
        engine.tick()
        engine.scenes = [_Scene(g, color) for g, color in zip(engine.inputs, colors)]
        engine.context, engine.extra = ', bg=' + name, 1
        _scene_rules(engine, same)
        if engine.groups:
            return
    inputs, answers = engine.inputs, engine.answers
    # The two quarter turns undo each other. The remaining coordinate
    # changes are involutions. Always start from the original rectangular
    # grids and use the same inverse for every prediction in the group.
    for index, inverse in ((4, 4), (1, 1), (2, 2), (3, 3), (5, 6), (6, 5), (7, 7)):
        engine.tick()
        frame, transform = _GEOMETRY[index]
        engine.inputs = list(map(transform, inputs))
        engine.answers = list(map(transform, answers))
        engine.restore = _GEOMETRY[inverse][1]
        for index_bg, (name, colors) in enumerate(defaults):
            engine.tick()
            engine.scenes = [_Scene(g, color) for g, color in zip(engine.inputs, colors)]
            engine.context = ', bg=' + name + ', in frame: ' + frame
            engine.extra = int(index_bg != 0)
            _scene_rules(engine, same, reoriented=True)
            if engine.groups:
                return


def search(data, *, max_candidates=4, timeout_ms=600, max_rules=2500, extra_rules=()):
    """Return exact training fits grouped by their complete query predictions.

    'checked' counts attempted rule templates. 'matches' counts complete fits
    including equivalent rules. Each candidate's 'support' is the number of
    templates producing the same predictions, not a probability. For several
    fits, prefer shared geometric structure, then adjust complexity for stable
    size and palette relations before breaking ties with support. The display
    limit never changes the ambiguity decision. 'truncated' takes precedence if
    interrupted by wall time, the rule limit or 64 distinct prediction sets.
    extra_rules contains trusted, short, deterministic (name, function) pairs.
    Each function gets a private grid copy and returns a grid or None. Time is
    checked between function calls, not inside external code.
    """
    for n, lo, hi in ((max_candidates, 1, 16), (timeout_ms, 0, 5000), (max_rules, 0, 10000)):
        if type(n) is not int or not lo <= n <= hi:
            raise ValueError('Invalid grid search limit')
    deadline = perf_counter_ns() + timeout_ms*1_000_000
    if (type(data) is not dict or set(data) != {'train', 'test'} or any(
            type(items) is not list or not 1 <= len(items) <= 16 or not all(
                _pair(p, split == 'train') for p in items) for split, items in data.items()) or
            sum(len(g)*len(g[0]) for items in data.values() for p in items for g in p.values()) > 20000):
        raise ValueError('Expected labeled training grids and unlabeled query grids')
    engine = _Search(data, max_rules, deadline)
    same = all(len(a) == len(b) and len(a[0]) == len(b[0]) for a, b in zip(engine.inputs, engine.answers))
    try:
        defaults = list(_backgrounds(engine.inputs, engine.answers))
        for index_bg, (name, colors) in enumerate(defaults):
            engine.tick()
            engine.scenes = [_Scene(g, color) for g, color in zip(engine.inputs, colors)]
            if index_bg == 0:
                _geometry(engine)
                for label, func in extra_rules:
                    if type(label) is not str or not 1 <= len(label) <= 160 or not callable(func):
                        raise ValueError('Expected a short rule name and a callable')
                    def apply(s):
                        trial = func(s.canvas())
                        return trial if _valid(trial) else None
                    engine.offer(label, 4, apply)
            engine.context = ', bg=' + name
            engine.extra = int(index_bg != 0)
            _scene_rules(engine, same)
        _recover_structure(engine, same, defaults)
        _fallback(engine, same, defaults)
        engine.tick()
    except _Limit:
        return engine.result(max_candidates, True)
    return engine.result(max_candidates, False)
