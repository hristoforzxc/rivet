"""Transfer geometric information from tagged objects, dividers and noise."""

from collections import Counter
from functools import partial

from .grid_search import _GEOMETRY, _STEPS, _box, _groups, _transpose


def _corner_count(s):
    """A unique corner receives a triangle sized by the remaining loose dots."""
    free = [o for o in s.objects(8, True) if len(o) == 1]
    shapes = [o for o in s.objects(8, True) if len(o) > 1]
    side = len(free) - 1
    if len(shapes) != 1 or not 2 <= side <= min(s.h, s.w):
        return None
    spots = [p for (p,) in free if p[0] in (0, s.h - 1) and p[1] in (0, s.w - 1)]
    if len(spots) != 1:
        return None
    ((i, j),) = spots
    if any(abs(r - i) + abs(c - j) < side for r, c in s.ink if (r, c) != (i, j)):
        return None
    dots = Counter(s.g[r][c] for ((r, c),) in free if (r, c) != (i, j)).most_common()
    if len(dots) > 1 and dots[0][1] == dots[1][1]:
        return None
    out = s.canvas(blank=True)
    for r, c in shapes[0]:
        out[r][c] = s.g[r][c]
    for r in range(s.h):
        for c in range(s.w):
            if abs(r - i) + abs(c - j) < side:
                out[r][c] = dots[0][0]
    return out


def _axis_copy(s):
    """Reflect the half containing an extra marker in the long marked axis."""
    out = s.canvas(blank=True)
    for obj in s.objects(8, False):
        colors = Counter(s.g[r][c] for r, c in obj).most_common()
        if len(colors) != 2 or colors[0][1] == colors[1][1]:
            return None
        axis = colors[-1][0]
        marks = [p for p in obj if s.g[p[0]][p[1]] == axis]
        groups = list(_groups(s.g, marks, 4, False))
        if len(groups) != 2:
            return None
        dot, bar = sorted(groups, key=len)
        if len(dot) != 1 or len(bar) < 2:
            return None
        a, b, y, z = _box(bar)
        if a != y and b != z:
            return None
        dim = int(b == z)
        line = bar[0][dim]
        sign = dot[0][dim] - line
        if not sign:
            return None
        for r, c in obj:
            d = (r, c)[dim] - line
            if d * sign < 0:
                continue
            for i, j in ((r, c), (r - 2 * d * (1 - dim), c - 2 * d * dim)):
                if not s.inside(i, j) or out[i][j] not in (s.bg, s.g[r][c]):
                    return None
                out[i][j] = s.g[r][c]
    return out


def _swap_panels(s):
    """Swap silhouettes across paired panels. Use the source panel's ground as ink."""
    bands = []
    for lines in (s.g, _transpose(s.g)):
        runs = []
        for i, line in enumerate(lines):
            if any(x != s.bg for x in line):
                if not runs or runs[-1][-1] + 1 != i:
                    runs.append([])
                runs[-1].append(i)
        bands.append(runs)
    rows, cols = bands
    if len(cols) != 2 or len(rows) < 1 or len(cols[0]) != len(cols[1]):
        return None
    out = s.canvas(blank=True)
    for band in rows:
        for origin, target in (cols, cols[::-1]):
            ranks = Counter(s.g[r][c] for r in band for c in origin).most_common()
            if len(ranks) != 2 or ranks[0][1] == ranks[1][1] or s.bg in dict(ranks):
                return None
            source = ranks[0][0]
            ground = Counter(s.g[r][c] for r in band for c in target).most_common(1)[0][0]
            for r in band:
                for c, j in zip(origin, target):
                    out[r][j] = source if s.g[r][c] != source else ground
    return out


def _nested_markers(s):
    """Repeated cutout shapes are filled by the dot one step above their top left."""
    if 'common' not in s.color_roles:
        return None
    color = s.color_roles['common']
    objects = [o for o in _groups(s.g, s.colors[color], 4, False) if len(o) > 1]
    if len(objects) < 2:
        return None
    template = None
    out = s.canvas()
    for obj in objects:
        a, b, _y, _z = _box(obj)
        if not a or not b:
            return None
        shape = frozenset((r - a, c - b) for r, c in obj)
        if template is None:
            template = shape
        if template != shape:
            return None
        marker = s.g[a - 1][b - 1]
        out[a - 1][b - 1] = color
        if marker != color:
            for r, c in obj:
                out[r][c] = marker
    return out


def _highlight(s, ink, accent):
    """Find rotations of a two-color swatch amid noise. Outside is empty."""
    if ink not in s.colors or accent not in s.colors:
        return None
    a, b, y, z = _box(s.colors[accent])
    if (
        y == a
        or z == b
        or any(s.g[r][c] not in (ink, accent) for r in range(a, y + 1) for c in range(b, z + 1))
    ):
        return None
    ref = [[int(s.g[r][c] == ink) for c in range(b, z + 1)] for r in range(a, y + 1)]
    candidates = {tuple(map(bytes, fn(ref))) for _, fn in _GEOMETRY}
    out = s.canvas()
    for sample in candidates:
        pins = [(r, c) for r, line in enumerate(sample) for c, x in enumerate(line) if x]
        if not pins:
            return None
        p, q = pins[0]
        for r, c in s.colors[ink]:
            i, j = r - p, c - q
            if not all(s.inside(i + u, j + v) and s.g[i + u][j + v] == ink for u, v in pins):
                continue
            if any(
                bool(x) != (s.inside(i + u, j + v) and s.g[i + u][j + v] == ink)
                for u, row in enumerate(sample)
                for v, x in enumerate(row)
            ):
                continue
            for u, row in enumerate(sample):
                for v, x in enumerate(row):
                    if not x and s.inside(i + u, j + v):
                        out[i + u][j + v] = accent
    return out


def _protected_cross(s, ink, protected):
    """Expand a rectangular seed into full bands without overwriting protected dots."""
    if ink not in s.colors or protected not in s.colors:
        return None
    a, b, y, z = _box(s.colors[ink])
    if len(s.colors[ink]) != (y - a + 1) * (z - b + 1):
        return None
    return [
        [ink if (a <= r <= y or b <= c <= z) and x != protected else x for c, x in enumerate(row)]
        for r, row in enumerate(s.g)
    ]


def _rays(s, source, wall):
    """Extend a rectangle on all four sides as far as the first wall."""
    if source not in s.colors or wall not in s.colors:
        return None
    a, b, y, z = _box(s.colors[source])
    if len(s.colors[source]) != (y - a + 1) * (z - b + 1):
        return None
    out = s.canvas()
    for u, v in _STEPS[:4]:
        for r, c in s.colors[source]:
            i, j = r + u, c + v
            if s.inside(i, j) and s.g[i][j] != source:
                while s.inside(i, j) and s.g[i][j] != wall:
                    out[i][j] = 10
                    i, j = i + u, j + v
    return out


def _halo(s, marker):
    """Outline only the dots embedded in colored rectangular panels."""
    if len(s.colors) != 2 or marker not in s.colors:
        return None
    (field,) = s.colors.keys() - {marker}
    out = s.canvas()
    panels = list(_groups(s.g, s.colors[field], 4, False))
    for group in panels:
        a, b, y, z = _box(group)
        if any(s.g[r][c] == s.bg for r in range(a, y + 1) for c in range(b, z + 1)):
            return None
        for r, c in s.colors[marker]:
            if a <= r <= y and b <= c <= z:
                for u, v in _STEPS:
                    i, j = r + u, c + v
                    if s.inside(i, j) and (s.g[i][j] != marker or not (a <= i <= y and b <= j <= z)):
                        out[i][j] = 10
    return out


def infer_patterns(engine, pairs, changes, *, alternate=False):
    counts = {len(s.colors) for s, _ in pairs}
    if min(counts) >= 2:
        if not alternate:
            engine.offer('draw triangle sized by loose dots at the marked corner', 7, _corner_count)
            engine.offer('reflect the marked side of each bisected shape', 7, _axis_copy)
        engine.offer('fill cutouts according to their corner keys', 7, _nested_markers)
        engine.offer('exchange paired silhouettes in their original grounds', 7, _swap_panels)
    if alternate:
        return
    paints = {y for _, _, y in changes}
    if len(paints) != 1:
        return
    (ink,) = paints
    common = set.intersection(*(set(s.colors) for s, _ in pairs))
    untouched = common - {x for _, x, _ in changes} - {ink}
    if ink in common:
        for protected in sorted(untouched):
            engine.offer(
                f'expand {ink} across bands except {protected}',
                8,
                partial(_protected_cross, ink=ink, protected=protected),
            )
            engine.offer(
                f'highlight copies of {protected} with swatch {ink}',
                8,
                partial(_highlight, ink=protected, accent=ink),
            )
    elif counts == {3}:
        for source in sorted(untouched):
            for wall in sorted(untouched - {source}):
                engine.offer(
                    f'extend {source} to walls of {wall}',
                    8,
                    partial(_rays, source=source, wall=wall),
                    recolor='marks',
                )
    elif counts == {2}:
        for marker in sorted(common):
            engine.offer(
                f'outline only embedded dots of {marker}', 8, partial(_halo, marker=marker), recolor='marks'
            )
