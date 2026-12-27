"""Geometry that both erases and paints cells, validated by complete training fits."""

from collections import Counter

from .grid_mixed_dynamics import infer_dynamics
from .grid_mixed_frames import infer_frames
from .grid_mixed_motion import infer_motion
from .grid_mixed_patterns import infer_patterns
from .grid_rearrange import _mixed, _panels
from .grid_search import _STEPS, _box, _groups


def _rectangle(points):
    a, b, y, z = _box(points)
    return len(points) == (y - a + 1) * (z - b + 1)


def _opposed(s):
    """Retain only a pigment whose dots are paired across opposite edges."""
    if min(s.h, s.w) < 3 or len(s.colors) < 2:
        return None
    choices = []
    for color, points in s.colors.items():
        if len(points) < 2 or len(points) % 2:
            continue
        rows = {r for r, c in points if c == 0 and s.g[r][-1] == color}
        cols = {c for r, c in points if r == 0 and s.g[-1][c] == color}
        paired = {(r, c) for r in rows for c in (0, s.w - 1)} | {(r, c) for c in cols for r in (0, s.h - 1)}
        if set(points) == paired:
            choices.append((color, rows, cols))
    if len(choices) != 1:
        return None
    ((color, rows, cols),) = choices
    return [[color if r in rows or c in cols else s.bg for c in range(s.w)] for r in range(s.h)]


def _uncover(s):
    """An opaque rectangular patch hides one side of a bilaterally symmetric object."""
    if len(s.colors) != 2:
        return None
    choices = [x for x, points in s.colors.items() if len(points) > 1 and _rectangle(points)]
    if len(choices) != 1:
        return None
    (mask,) = choices
    (ink,) = s.colors.keys() - {mask}
    _, left, _, right = _box(s.colors[ink])
    axes = [
        axis for axis in range(right, left + s.w) if all(s.g[r][axis - c] != s.bg for r, c in s.colors[ink])
    ]
    if len(axes) != 1:
        return None
    (axis,) = axes
    out = s.canvas()
    for r, c in s.colors[mask]:
        j = axis - c
        if s.inside(r, j) and s.g[r][j] == mask:
            return None
        out[r][c] = ink if s.inside(r, j) and s.g[r][j] == ink else s.bg
    if any(out[r][axis - c] != ink for r, c in s.colors[ink]):
        return None
    return out


def _align(s):
    """Move objects enclosing a hole or solid rectangles left, open rims right."""
    if len(s.colors) != 1:
        return None
    out = s.canvas(blank=True)
    for obj in s.objects(4, False):
        a, b, y, z = _box(obj)
        if min(y - a, z - b) < 1:
            return None
        occupied = set(obj)
        holes = [(r, c) for r in range(a, y + 1) for c in range(b, z + 1) if (r, c) not in occupied]
        closed = not holes or any(
            all(r not in (a, y) and c not in (b, z) for r, c in region)
            for region in _groups(s.g, holes, 4, False)
        )
        shift = -b if closed else s.w - 1 - z
        for r, c in obj:
            if out[r][c + shift] != s.bg:
                return None
            out[r][c + shift] = 10 if closed else 11
    return out


def _symmetry(s):
    """Erase isolated specks, coloring shapes by their mirror axis."""
    if len(s.colors) != 1:
        return None
    out = s.canvas(blank=True)
    for obj in s.objects(8, False):
        if len(obj) == 1:
            continue
        a, b, y, z = _box(obj)
        cells = set(obj)
        vertical = all((r, b + z - c) in cells for r, c in obj)
        horizontal = all((a + y - r, c) in cells for r, c in obj)
        if vertical and horizontal:
            return None
        diagonal = y - a == z - b and (
            all((a + c - b, b + r - a) in cells for r, c in obj)
            or all((y - c + b, z - r + a) in cells for r, c in obj)
        )
        if not (vertical or horizontal or diagonal):
            return None
        symbol = 10 if vertical else 11 if horizontal else 12
        for r, c in obj:
            out[r][c] = symbol
    return out


def _enclosed_votes(s):
    """Discard stray dots and flood each enclosure with its unique leading color."""
    if len(s.colors) < 2:
        return None
    outlines = [group for group in s.objects(4, True) if len(group) > 1]
    if not outlines:
        return None
    out = s.canvas(blank=True)
    for obj in outlines:
        for r, c in obj:
            out[r][c] = s.g[r][c]
    empty = [(r, c) for r, row in enumerate(out) for c, x in enumerate(row) if x == s.bg]
    painted = False
    for region in _groups(out, empty, 4, False):
        if any(r in (0, s.h - 1) or c in (0, s.w - 1) for r, c in region):
            continue
        counts = Counter(s.g[r][c] for r, c in region if s.g[r][c] != s.bg).most_common()
        if not counts:
            continue
        if len(counts) > 1 and counts[0][1] == counts[1][1]:
            return None
        for r, c in region:
            out[r][c] = counts[0][0]
        painted = True
    return out if painted else None


def _matching_frames(s):
    """Duplicate one patterned frame into equal-sized empty frames, dropping other sizes."""
    if len(s.colors) < 2:
        return None
    template = None
    frames = []
    for color, points in s.colors.items():
        a, b, y, z = _box(points)
        h, w = y - a + 1, z - b + 1
        if min(h, w) < 3:
            return None
        if any(
            s.g[r][c] != color for r in range(a, y + 1) for c in range(b, z + 1) if r in (a, y) or c in (b, z)
        ):
            return None
        if len(points) > 2 * (h + w) - 4:
            if template is not None:
                return None
            template = (h, w, [(r - a, c - b) for r, c in points])
        frames.append((a, b, h, w, color))
    if not template:
        return None
    out = s.canvas(blank=True)
    for a, b, h, w, color in frames:
        if (h, w) == template[:2]:
            for i, j in template[2]:
                if out[a + i][b + j] != s.bg:
                    return None
                out[a + i][b + j] = color
    return out


def _panel_stamp(s, by_row):
    """Repeat the unique exemplar in marked cells or in a row-specific ink."""
    geometry = _panels(s)
    if not geometry:
        return None
    h, w, divider = geometry
    tiles = {}
    for r, c in s.ink:
        i, u = divmod(r, h + 1)
        j, v = divmod(c, w + 1)
        if u != h and v != w:
            tiles.setdefault((i, j), {})[u, v] = s.g[r][c]
    out = s.canvas()
    if by_row:
        samples = [tile for (_, j), tile in tiles.items() if j]
        if len(samples) != 1 or len(set(samples[0].values())) != 1:
            return None
        for i, a in enumerate(range(0, s.h, h + 1)):
            palette = set(tiles.get((i, 0), {}).values())
            if len(palette) != 1 or divider in palette:
                return None
            ink = palette.pop()
            for b in range(0, s.w, w + 1):
                for r in range(h):
                    for c in range(w):
                        out[a + r][b + c] = ink if (r, c) in samples[0] else s.bg
    else:
        samples = [tile for tile in tiles.values() if divider not in tile.values()]
        if len(samples) != 1 or len(tiles) < 2:
            return None
        for (i, j), tile in tiles.items():
            if tile is samples[0]:
                continue
            if len(tile) != 1 or set(tile.values()) != {divider}:
                return None
            for r in range(h):
                for c in range(w):
                    out[i * (h + 1) + r][j * (w + 1) + c] = samples[0].get((r, c), s.bg)
    return out


def _column_beams(s):
    """An edge marker names a full column. Erase traversed cells of the same color."""
    if s.h < 3 or not any(x != s.bg for x in s.g[0]):
        return None
    out = s.canvas()
    for c, color in enumerate(s.g[0]):
        if color != s.bg:
            for r in range(1, s.h):
                out[r][c] = s.bg if s.g[r][c] == color else color
    return out


def _offset_cross(s):
    """Translate a ring by a separate keyed vector and extend its corner rays."""
    if len(s.colors) != 3:
        return None
    objects = s.objects(4, False)
    if len(objects) != 2:
        return None
    rings = [obj for obj in objects if len(obj) == 9 for a, b, y, z in [_box(obj)] if y - a == z - b == 2]
    if len(rings) != 1:
        return None
    a, b, _, _ = _box(rings[0])
    field = s.g[a + 1][b + 1]
    ink = s.g[a][b]
    if field == ink or any(s.g[a + 1 + i][b + 1 + j] != ink for i, j in _STEPS):
        return None
    key = next(obj for obj in objects if obj is not rings[0])
    tips = [(r, c) for r, c in key if s.g[r][c] == field]
    heads = [(r, c) for r, c in key if s.g[r][c] == ink]
    if len(tips) != 1 or len(heads) != 1:
        return None
    i = a + 1 + heads[0][0] - tips[0][0]
    j = b + 1 + heads[0][1] - tips[0][1]
    if not s.inside(i, j):
        return None
    return [
        [
            ink if max(abs(r - i), abs(c - j)) == 1 or (r != i and abs(r - i) == abs(c - j)) else field
            for c in range(s.w)
        ]
        for r in range(s.h)
    ]


def infer_mixed(engine, pairs, changes):
    if not changes or not _mixed(pairs):
        return
    # Revisit only rules that name a side, an axis or a corner. The search
    # restores every prediction to the original frame and shares the budget.
    alternate = getattr(engine, 'restore', None) is not None
    infer_patterns(engine, pairs, changes, alternate=alternate)
    counts = {len(s.colors) for s, _ in pairs}
    if not alternate:
        infer_motion(engine, counts)
        infer_frames(engine, counts)
    infer_dynamics(engine, counts)
    if counts == {1}:
        engine.offer(
            'sort closed and open rims toward opposite edges', 7, _align, recolor='marks', mask='occupancy'
        )
        if not alternate:
            engine.offer(
                'remove specks and color by mirror axis', 7, _symmetry, recolor='marks', mask='occupancy'
            )
    if counts == {2}:
        engine.offer('recover bilateral symmetry behind a rectangular cover', 7, _uncover)
    if counts == {3} and not alternate:
        engine.offer('translate a keyed ring then extend diagonal rays', 8, _offset_cross)
    if min(counts) >= 2:
        if not alternate:
            engine.offer('join pairs of opposing edge marks and remove noise', 7, _opposed)
            engine.offer('fill enclosures by plurality of isolated seeds', 7, _enclosed_votes)
            engine.offer('copy an inset pattern into matching frames', 7, _matching_frames)
            engine.offer('stamp exemplar in each marked panel', 7, lambda s: _panel_stamp(s, False))
        engine.offer('stamp exemplar in each row palette', 7, lambda s: _panel_stamp(s, True))
        engine.offer('extend column markers and erase matching color', 7, _column_beams)
