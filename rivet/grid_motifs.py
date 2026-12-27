"""Identify motifs by their markers, reflection symmetry or scaled copies."""
from collections import Counter

from .grid_panels import _pieces
from .grid_search import _Scene, _box, _crop


def _board(g):
    """Require a strict majority for the local background of a board."""
    counts = Counter(x for row in g for x in row)
    base, n = counts.most_common(1)[0]
    if len(counts) > 1 and 2*n > len(g)*len(g[0]):
        return _Scene(g, base)


def _separated(s):
    parts = sorted(s.objects(8, False), key=len, reverse=True)
    if not 2 <= len(parts) <= 17 or len(parts[0]) == len(parts[1]):
        return None
    t, l, b, r = _box(parts[0])
    if len(parts[0]) != (b-t+1)*(r-l+1):
        return None
    board = _board(_crop(s.g, (t, l, b, r)))
    if board and 1 <= len(board.ink) <= 32:
        return board, parts[1:]


def _align(board, source, parts):
    """Find a unique translation for each matching motif, allowing distractors.

    Use the original board for every match. A nested motif may refine a
    larger one, but two intersecting motifs must agree on their shared ink.
    Every marker on the board needs an explanation.
    """
    if not 1 <= len(parts) <= 16 or not 1 <= len(board.ink) <= 32:
        return None
    layers = []
    for part in parts:
        ink = [(i, j, source.g[i][j]) for i, j in part if source.g[i][j] != board.bg]
        marks = [(i, j, x) for i, j, x in ink if x in board.colors]
        if not marks or len(marks) == len(ink):
            continue
        i, j, x = min(marks, key=lambda p: len(board.colors[p[2]]))
        candidate = None
        for a, b in board.colors[x]:
            dy, dx = a-i, b-j
            moved = {}
            for r, c, v in ink:
                y, z = r+dy, c+dx
                if not board.inside(y, z):
                    break
                expected = v if v in board.colors else board.bg
                if board.g[y][z] != expected:
                    break
                moved[y, z] = v
            else:
                if candidate is not None:
                    return None
                candidate = moved
        if candidate:
            layers.append(candidate)
    if not layers:
        return None
    layers.sort(key=len, reverse=True)
    out = board.canvas()
    covered = set()
    for i, layer in enumerate(layers):
        for prior in layers[:i]:
            if layer.keys() < prior.keys():
                continue
            if any(prior[p] != layer[p] for p in prior.keys() & layer.keys()):
                return None
        for (r, c), v in layer.items():
            out[r][c] = v
            covered.add((r, c))
    if covered.issuperset(board.ink):
        return out


def _centered(board, source, parts):
    """A monochrome sprite is centered at each marker of its own color."""
    sprites = {}
    for part in parts:
        colors = {source.g[r][c] for r, c in part}
        if len(colors) != 1:
            return None
        x, = colors
        if x not in board.colors:
            continue
        t, l, b, r = _box(part)
        if (b-t) % 2 or (r-l) % 2:
            return None
        sprite = {(i-(t+b)//2, j-(l+r)//2) for i, j in part}
        if sprites.setdefault(x, sprite) != sprite:
            return None
    if sprites.keys() != board.colors.keys():
        return None
    out = [[source.bg]*board.w for _ in range(board.h)]
    for x, anchors in board.colors.items():
        for y, z in anchors:
            for dy, dx in sprites[x]:
                i, j = y+dy, z+dx
                if not board.inside(i, j) or out[i][j] not in (x, source.bg):
                    return None
                out[i][j] = x
    return out


def _detached(s, place):
    found = _separated(s)
    if found:
        board, parts = found
        return place(board, s, parts)


def _two_boards(s):
    """Infer the split and direction from distinct board colors and matched ink."""
    solution = None
    for ny, nx in ((1, 2), (2, 1)):
        if s.h % ny or s.w % nx:
            continue
        a, b = map(_board, _pieces(s, ny, nx))
        if not a or not b or a.bg == b.bg:
            continue
        board, source = sorted((a, b), key=lambda g: len(g.ink))
        if len(board.ink) >= len(source.ink) or not board.colors.keys() <= source.colors.keys():
            continue
        out = _align(board, source, source.objects(8, False))
        if out is not None:
            if solution is not None and out != solution:
                return None
            solution = out
    return solution


def _marked_shape(s):
    """Remove a lone accent from the only marked object."""
    parts = s.objects(8, False)
    if not 2 <= len(parts) <= 32:
        return None
    result = None
    for part in parts:
        counts = Counter(s.g[r][c] for r, c in part)
        if len(counts) == 1:
            continue
        if result is not None or len(counts) != 2 or min(counts.values()) != 1 or len(part) < 3:
            return None
        x = max(counts, key=counts.get)
        t, l, b, r = _box(part)
        result = [[s.bg]*(r-l+1) for _ in range(b-t+1)]
        for i, j in part:
            result[i-t][j-l] = x
    return result


def _complete_square(points, bounds):
    """Restore a cropped layer only if its visible cells determine one completion."""
    t, l, b, r = bounds
    h, w = b-t+1, r-l+1
    n = max(h, w)
    result = None
    for dy, dx in {(0, 0), (n-h, n-w)}:
        part = {(i-t+dy, j-l+dx) for i, j in points}
        full = set()
        for i, j in part:
            for y in (i, n-1-i):
                for z in (j, n-1-j):
                    full.update(((y, z), (z, y)))
        if any(p not in part for p in full if dy <= p[0] < dy+h and dx <= p[1] < dx+w):
            continue
        if result is not None and result != full:
            return None
        result = full
    return result


def _symmetric_layers(s):
    if len(s.colors) < 2:
        return None
    boxes = {x: _box(points) for x, points in s.colors.items()}
    sizes = {x: max(b-t, r-l)+1 for x, (t, l, b, r) in boxes.items()}
    n = max(sizes.values())
    if len(set(sizes.values())) != len(sizes) or any((n-k) % 2 for k in sizes.values()):
        return None
    out = [[s.bg]*n for _ in range(n)]
    for x, box in boxes.items():
        full = _complete_square(s.colors[x], box)
        if not full:
            return None
        d = (n-sizes[x])//2
        for i, j in full:
            if out[d+i][d+j] != s.bg:
                return None
            out[d+i][d+j] = x
    return out


def _reduced_shape(s):
    """Undo exact square-pixel magnification and paint in the other ink."""
    if len(s.colors) != 2:
        return None
    result = None
    for x, part in s.colors.items():
        t, l, b, r = _box(part)
        h, w = b-t+1, r-l+1
        y, = s.colors.keys()-{x}
        for side in range(min(h, w), 1, -1):
            if h % side or w % side or len(part) % (side*side):
                continue
            blocks = {((i-t)//side, (j-l)//side) for i, j in part}
            if len(blocks)*side*side != len(part) or min(h, w) == side:
                continue
            if result is not None:
                return None
            result = [[y if (i, j) in blocks else s.bg for j in range(w//side)]
                      for i in range(h//side)]
            break
    return result


def _origin(start, end, limit, extent):
    visible = end-start+1
    if extent == visible:
        return start
    if extent > visible:
        if start > 0 and end == limit-1:
            return start
        if start == 0 and end < limit-1:
            return end+1-extent


def _has_scaled_copy(s, small, large):
    """A larger copy may be clipped against one edge on either axis."""
    h, w = len(small), len(small[0])
    t, l, b, r = _box(s.colors[large])
    for scale in range(2, 30//max(h, w)+1):
        y = _origin(t, b, s.h, h*scale)
        x = _origin(l, r, s.w, w*scale)
        if y is None or x is None or (b-t+1)*(r-l+1)*3 < h*w*scale*scale:
            continue
        if all((s.g[i][j] == large) == (small[(i-y)//scale][(j-x)//scale] != s.bg)
               for i in range(t, b+1) for j in range(l, r+1)):
            return True
    return False


def _small_copy(s):
    if not 2 <= len(s.colors) <= 8:
        return None
    result = None
    for x, pts in s.colors.items():
        t, l, b, r = _box(pts)
        if min(b-t, r-l) < 1 or max(b-t, r-l) >= 15 or len(pts) == (b-t+1)*(r-l+1):
            continue
        shape = [[v if v == x else s.bg for v in row] for row in _crop(s.g, (t, l, b, r))]
        if any(_has_scaled_copy(s, shape, y) for y, q in s.colors.items() if len(q) > len(pts)):
            if result is not None:
                return None
            result = shape
    return result


def infer_motifs(engine, pairs, dims):
    if not engine.extra and all((h*2, w) == (s.h, s.w) or (h, w*2) == (s.h, s.w)
                                for (s, _), (h, w) in zip(pairs, dims)):
        engine.offer('align motifs across two boards using shared markers', 6, _two_boards)
    if all(h*w > 1 and s.h >= h and s.w >= w for (s, _), (h, w) in zip(pairs, dims)):
        engine.offer('restore the color of a singly marked shape', 5, _marked_shape)
        if all(len(s.colors) == 2 for s, _ in pairs):
            engine.offer('reduce a magnified shape and use the second ink', 5, _reduced_shape)
        if all(min(h, w) > 1 and max(h, w) <= 15 for h, w in dims):
            engine.offer('select the small shape with a magnified copy', 6, _small_copy)
        if all(h == w for h, w in dims):
            engine.offer('complete square layers by symmetry and align centers', 6, _symmetric_layers)
        found = _separated(pairs[0][0])
        if found and (found[0].h, found[0].w) == dims[0]:
            engine.offer('align detached motifs to matching marks', 6, lambda s: _detached(s, _align))
            engine.offer('replace markers by matching centered shapes', 6, lambda s: _detached(s, _centered))
