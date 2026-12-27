"""Movement specified by contact, shape symmetry or a palette strip."""

from itertools import permutations

from .grid_search import _STEPS, _box


def _passage(s):
    """A bottom marker moves upward, skirting horizontal ledges on their right."""
    if len(s.colors) != 2:
        return None
    sources = [color for color, points in s.colors.items() if all(r == s.h - 1 for r, c in points)]
    if len(sources) != 1:
        return None
    source = sources[0]
    out = s.canvas()
    for r, c in s.colors[source]:
        while r > 0:
            if s.g[r - 1][c] == s.bg:
                r -= 1
                if out[r][c] != s.bg:
                    return None
                out[r][c] = 10
                continue
            j = c
            while j < s.w and s.g[r - 1][j] != s.bg and s.g[r][j] == s.bg:
                j += 1
            if j == s.w or s.g[r][j] != s.bg:
                break
            if any(out[r][k] != s.bg for k in range(c + 1, j + 1)):
                return None
            out[r - 1][c] = 11
            out[r][c] = 12
            for k in range(c + 1, j):
                out[r][k] = 10
            out[r][j] = 13
            c = j
        out[r][c] = source
    return out


def _split(s):
    """Separate mirrored halves diagonally at their seam, exchanging the two pigments."""
    if len(s.colors) != 2:
        return None
    a, _, y, z = _box(s.ink)
    if (y - a) % 2 == 0 or any(s.g[r][c] != s.g[a + y - r][c] for r, c in s.ink):
        return None
    mid = (a + y) // 2
    seam = [c for r, c in s.ink if r == mid]
    if not seam:
        return None
    gap = max(seam) - min(seam) + 1
    if z + gap >= s.w:
        return None
    x1, x2 = s.colors
    out = s.canvas(blank=True)
    for r, c in s.ink:
        out[r][c + gap if r <= mid else c] = x1 if s.g[r][c] == x2 else x2
    return out


def _legs(s):
    """Move an edge-aligned comb to the opposite side, slanting its teeth toward home."""
    if len(s.colors) != 2:
        return None
    ground = s.g[-1][0]
    if ground == s.bg or len(set(s.g[-1])) != 1:
        return None
    level = min(r for r, c in s.colors[ground])
    if len(s.colors[ground]) != (s.h - level) * s.w:
        return None
    (ink,) = s.colors.keys() - {ground}
    a, b, y, z = _box(s.colors[ink])
    if y != level - 1 or (b == 0) == (z == s.w - 1):
        return None
    teeth = [c for c in range(b, z + 1) if s.g[y][c] == ink]
    if len(teeth) < 2 or len(teeth) == z - b + 1 or teeth[0] != b or teeth[-1] != z:
        return None
    start = next((r for r in range(a, y + 1) if s.bg in s.g[r][b : z + 1]), None)
    if (
        start is None
        or start == a
        or any([c for c in range(b, z + 1) if s.g[r][c] == ink] != teeth for r in range(start, y + 1))
    ):
        return None
    out = s.canvas()
    for r, c in s.colors[ink]:
        out[r][c] = s.bg
    direction = 1 if b else -1
    for r, c in s.colors[ink]:
        j = c - b if b else c + s.w - 1 - z
        j += direction * max(0, r - start)
        if not s.inside(r, j):
            return None
        out[r][j] = ink
    for c in range(level - start, s.w):
        out[level][c if b else s.w - 1 - c] = 10
    return out


def _transfer(s):
    """Three smaller figures donate their inward tips to the largest figure's outside."""
    if len(s.colors) != 4:
        return None
    rank = sorted(s.colors, key=lambda c: len(s.colors[c]))
    if len(s.colors[rank[-1]]) == len(s.colors[rank[-2]]):
        return None
    tips = {}
    for x, points in s.colors.items():
        for u, v in _STEPS[:4]:
            edge = min(u * r + v * c for r, c in points)
            front = [(r, c) for r, c in points if u * r + v * c == edge]
            if len(front) == 1:
                tips[x, (u, v)] = front[0]
    order = _STEPS[:4]
    matches = []
    for arrangement in permutations(s.colors):
        if any((x, d) not in tips for x, d in zip(arrangement, order)):
            continue
        right, below, left, above = [tips[x, d] for x, d in zip(arrangement, order)]
        if not (
            left[0] == right[0]
            and above[1] == below[1]
            and left[1] < above[1] < right[1]
            and above[0] < left[0] < below[0]
        ):
            continue
        matches.append(arrangement)
    if len(matches) != 1:
        return None
    out = s.canvas()
    for x, (u, v) in zip(matches[0], order):
        r, c = tips[x, (u, v)]
        if x != rank[-1]:
            out[r][c] = s.bg
            continue
        depth = max((i - r) * u + (j - c) * v for i, j in s.colors[x]) + 1
        for k in (-1, 0, 1):
            i, j = r + depth * u + k * v, c + depth * v + k * u
            if not s.inside(i, j) or s.g[i][j] != s.bg:
                return None
            out[i][j] = x
    return out


def _legend_rings(s):
    """Use a strip as concentric square radii, marking any clipped ring on the strip."""
    if s.h < 4 or s.g[1][0] == s.bg or len(set(s.g[1])) != 1:
        return None
    seeds = [(r, c) for r, c in s.ink if r > 1]
    if len(seeds) != 1:
        return None
    ((r, c),) = seeds
    if s.g[0][0] != s.g[r][c]:
        return None
    out = s.canvas()
    for radius, x in enumerate(s.g[0]):
        if x != s.bg and (r - radius < 2 or r + radius >= s.h or c - radius < 0 or c + radius >= s.w):
            out[0][radius] = s.g[1][0]
    for i in range(2, s.h):
        for j in range(s.w):
            distance = max(abs(i - r), abs(j - c))
            if distance < s.w:
                out[i][j] = s.g[0][distance]
    return out


def _falling_fill(s):
    """A drop spreads between walls. A hole drains the span into lower rows."""
    if len(s.colors) != 2 or min(s.h, s.w) < 3:
        return None
    marks = [(c, x) for c, x in enumerate(s.g[0]) if x != s.bg]
    if len(marks) != 1:
        return None
    ((col, ink),) = marks
    if len(s.colors[ink]) != 1:
        return None
    out = s.canvas()
    out[0][col] = s.bg
    incoming = [col]
    basin = []
    for r in range(1, s.h):
        row = s.g[r]
        gaps = [c for c in incoming if row[c] == s.bg]
        if not gaps:
            if not basin:
                return None
            for i, start, stop in basin:
                out[i][start:stop] = [ink] * (stop - start)
            return out
        left = right = gaps[0]
        while left and row[left - 1] == s.bg:
            left -= 1
        while right + 1 < s.w and row[right + 1] == s.bg:
            right += 1
        if gaps[-1] > right:  # Multiple independent channels need a split-flow rule.
            return None
        if left and right + 1 < s.w:
            basin.append((r, left, right + 1))
            incoming = range(left, right + 1)
        else:
            basin.clear()
            incoming = gaps
    if any(x != s.bg for x in s.g[-1]):
        return None
    out[-1] = [ink] * s.w
    return out


def infer_dynamics(engine, counts):
    if counts == {2}:
        engine.offer('fill the first watertight basin below a falling drop', 7, _falling_fill)
        engine.offer('separate the upper half by the common seam and swap inks', 8, _split)
        engine.offer('slant a comb toward its old side and mark the floor', 8, _legs, recolor='marks')
        engine.offer(
            'route bottom markers up and right around ledges', 8, _passage, recolor='marks', mask='occupancy'
        )
    if counts == {4}:
        engine.offer('donate three inward tips to the largest outward edge', 8, _transfer)
    if min(counts) >= 2:
        engine.offer('draw square rings from a legend and indicate clipping', 8, _legend_rings)
