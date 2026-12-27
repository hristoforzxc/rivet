"""Recover clipped, partially masked motifs and infer reusable relative stamps."""

import itertools

from .grid_search import _box, _Scene, _transpose


def _reflection_mask(s, axis):
    """Use separate paint symbols for a cell with and without a reflected mate."""
    if len(s.colors) != 1 or min(s.h, s.w) < 2:
        return None
    out = s.canvas()
    for i, row in enumerate(s.g):
        for j, x in enumerate(row):
            if x == s.bg:
                r, c = (s.h - 1 - i, j) if axis == 0 else (i, s.w - 1 - j)
                out[i][j] = 10 + (s.g[r][c] == s.bg)
    return out


def _cyclic_bands(s):
    """Separated vertical bands take their background from the next band."""
    if len(s.colors) < 2:
        return None
    spans = sorted((_box(pts)[1], _box(pts)[3], x) for x, pts in s.colors.items())
    if any(end >= start for (_, end, _), (start, _, _) in itertools.pairwise(spans)):
        return None
    out = s.canvas()
    for (b, z, x), (_, _, next_color) in zip(spans, spans[1:] + spans[:1]):
        for row in out:
            for c in range(b, z + 1):
                if row[c] == s.bg:
                    row[c] = next_color
    return out


def _chevrons(s):
    """Split a multicolor edge stroke diagonally. Side swatches fill the gaps."""
    if len(s.colors) < 2 or min(s.h, s.w) < 3:
        return None
    for vertical in (False, True):
        grid = _transpose(s.g) if vertical else s.g
        for reverse in (False, True):
            g = [row[::-1] for row in grid] if reverse else grid
            candidates = [i for i, row in enumerate(g) if len(set(row) - {s.bg}) >= 2 and row[-1] != s.bg]
            if len(candidates) != 1:
                continue
            i = candidates[0]
            b = 1 + max((c for c, x in enumerate(g[i]) if x == s.bg), default=-1)
            stroke = g[i][b:]
            if not (0 < i < len(g) - 1 and b > 0 and len(set(stroke)) >= 2):
                continue
            if any(
                x != s.bg for r, row in enumerate(g) if r != i and r not in (0, len(g) - 1) for x in row[1:]
            ):
                continue
            swatches = [set(row) - {s.bg} for row in (g[0], g[-1], [row[0] for row in g])]
            if any(len(palette) > 1 for palette in swatches):
                continue
            top, bottom, back = [next(iter(palette), s.bg) for palette in swatches]
            out = []
            for r, row in enumerate(g):
                k = abs(r - i)
                line = []
                for c in range(len(row)):
                    if c >= b + k:
                        x = stroke[c - b - k]
                    elif c < b - k:
                        x = back
                    elif c < b - k + 2:
                        x = stroke[c - b + k]
                    else:
                        x = top if r < i else bottom
                    if row[c] not in (s.bg, x):
                        break
                    line.append(x)
                if len(line) != len(row):
                    break
                out.append(line[::-1] if reverse else line)
            if len(out) == len(g):
                return _transpose(out) if vertical else out
    return None


def _prefix_count(g, color):
    sums = [[0] * (len(g[0]) + 1)]
    for row in g:
        line, total = [0], 0
        for j, x in enumerate(row, 1):
            total += x == color
            line.append(sums[-1][j] + total)
        sums.append(line)

    def count(a, b, y, z):
        return sums[y + 1][z + 1] - sums[a][z + 1] - sums[y + 1][b] + sums[a][b]

    return count


def _forced_cover(scene, square, radius, obstacles, markers):
    """Pick a placement only when an uncovered marker has one possible owner."""
    h, w = scene.h, scene.w
    points = set(scene.colors[scene.color_roles['rare']])
    d = radius
    if square:

        def valid(i, j):
            return (
                d <= i < h - d
                and d <= j < w - d
                and not obstacles(i - d, j - d, i + d, j + d)
                and not markers(i - d + 1, j - d + 1, i + d - 1, j + d - 1)
            )

        def offsets():
            for t in range(-d, d + 1):
                yield t, d
                yield t, -d
                if abs(t) < d:
                    yield d, t
                    yield -d, t

        def overlap(i, j):
            return max(i, j) <= 2 * d
    else:

        def valid(i, j):
            return (
                0 <= i < h
                and 0 <= j < w
                and not obstacles(i, max(0, j - d), i, min(w - 1, j + d))
                and not obstacles(max(0, i - d), j, min(h - 1, i + d), j)
            )

        def offsets():
            for t in range(-d, d + 1):
                yield t, 0
                if t:
                    yield 0, t

        def overlap(i, j):
            return max(i, j) <= d or min(i, j) == 0 and max(i, j) <= 2 * d

    shifts = list(offsets())
    viable, queue = {}, []
    for r, c in points:
        choices = [(r + i, c + j) for i, j in shifts if valid(r + i, c + j)]
        if not choices:
            return None
        viable[r, c] = choices
        if len(choices) == 1:
            queue.append((r, c))
    out = scene.canvas()
    for p in queue:
        if p not in points:
            continue
        ((r, c),) = viable[p]
        cells = (
            [(i, j) for i in range(r - d, r + d + 1) for j in range(c - d, c + d + 1)]
            if square
            else [(r + i, c + j) for i, j in shifts if scene.inside(r + i, c + j)]
        )
        for i, j in cells:
            points.discard((i, j))
            if out[i][j] == scene.bg:
                out[i][j] = 10 + (square and (i, j) == (r, c))
        for q in points:
            old = viable[q]
            choices = [(i, j) for i, j in old if not overlap(abs(i - r), abs(j - c))]
            if not choices:
                return None
            viable[q] = choices
            if len(old) > 1 and len(choices) == 1:
                queue.append(q)
    return None if points else out


def _hidden_motifs(s, square):
    """Infer a common scale from the input without requiring a specific color order."""
    if len(s.colors) != 2 or 'rare' not in s.color_roles:
        return None
    marker = s.color_roles['rare']
    if not 2 <= len(s.colors[marker]) <= min(s.h * s.w // 3, s.h + s.w):
        return None
    obstacles = _prefix_count(s.g, s.color_roles['common'])
    markers = _prefix_count(s.g, marker) if square else None
    result = None
    for radius in range(1, (min(s.h, s.w) + 1) // 2):
        trial = _forced_cover(s, square, radius, obstacles, markers)
        if trial is not None:
            if result is not None:
                return None
            result = trial
    return result


def _stamp(s, lines, pixels):
    if not s.ink or len(s.colors) != 1:
        return None
    out = s.canvas()
    for a, b in s.ink:
        for dr, x in lines.items():
            if 0 <= a + dr < s.h:
                for c in range(s.w):
                    if out[a + dr][c] not in (s.bg, x):
                        return None
                    out[a + dr][c] = x
    protected = set(s.ink)
    for a, b in s.ink:
        for (dr, dc), x in pixels.items():
            r, c = a + dr, b + dc
            if s.inside(r, c):
                if (r, c) in protected and out[r][c] != x:
                    return None
                out[r][c] = x
                protected.add((r, c))
    return out


def _learn_stamp(engine, pairs):
    if not all(len(s.colors) == 1 for s, _ in pairs) or len(pairs) < 2:
        return
    for s, target in pairs:
        if len(s.ink) != 1:
            continue
        ((a, b),) = s.ink
        lines, pixels = {}, {}
        for r, row in enumerate(target):
            if row[0] != row[-1]:
                return
            if row[0] != s.bg:
                lines[r - a] = row[0]
            for c, x in enumerate(row):
                if x != row[0] and (r, c) != (a, b):
                    pixels[r - a, c - b] = x
        if not pixels or not lines:
            return
        engine.offer(
            'repeat learned stamp with full-width bands',
            8 + len(lines) + len(pixels),
            lambda scene, lines=lines, pixels=pixels: _stamp(scene, lines, pixels),
        )
        return


def infer_masks(engine, pairs, changes):
    backgrounds = {x for s, x, _ in changes}
    paints = {y for s, x, y in changes}
    if len(backgrounds) == 1 and len(paints) in (1, 2):
        bg = backgrounds.pop()
        if all(len(set(s.colors) | {s.bg, bg}) == 3 and any(bg in row for row in s.g) for s, _ in pairs):
            square = len(paints) == 2
            label = 'square' if square else 'cross'
            engine.offer(
                f'restore forced {label} placements in field {bg}',
                9,
                lambda s: _hidden_motifs(s if s.bg == bg else _Scene(s.g, bg), square),
                recolor='marks',
            )
    if all(x == s.bg for s, x, y in changes):
        if len(paints) == 2 and all(len(s.colors) == 1 for s, _ in pairs):
            for axis, name in enumerate(('horizontal', 'vertical')):
                engine.offer(
                    f'color mask by overlap across {name} mirror',
                    7,
                    lambda s, axis=axis: _reflection_mask(s, axis),
                    recolor='marks',
                )
        _learn_stamp(engine, pairs)
        engine.offer('fill separated stripes in cyclic color order', 8, _cyclic_bands)
        engine.offer('project edge palette diagonally and fill wedges', 8, _chevrons)
