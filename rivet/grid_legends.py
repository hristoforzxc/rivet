"""Read shape and color keys from the current grid, independent of its palette."""
from collections import defaultdict
from functools import partial

from .grid_search import _box, _crop, _GEOMETRY, _Scene, _shape, _transpose


def _marked_components(s, degree):
    """Highlight translated copies of whole marked objects, never their subparts."""
    marker = s.color_roles.get('rare')
    if marker is None or len(s.colors) < 2:
        return None
    parts = s.objects(degree, True)
    if not 2 <= len(parts) <= 200:
        return None
    keys = {_shape(p) for p in parts if s.g[p[0][0]][p[0][1]] == marker}
    if not keys or any(len(shape) < 2 for shape in keys):
        return None
    sizes = {len(shape) for shape in keys}
    out = s.canvas()
    for part in parts:
        if len(part) in sizes and _shape(part) in keys:
            for r, c in part:
                out[r][c] = marker
    return out


def _large_key(s):
    """An enlarged panel supplies a stencil for the smaller tiles in a lattice."""
    walls = {row[0] for row in s.g if len(set(row)) == 1}
    walls &= {col[0] for col in zip(*s.g) if len(set(col)) == 1}
    if len(walls) != 1 or s.bg in walls:
        return None
    wall = walls.pop()
    regions = _Scene(s.g, wall).objects(4, False)
    if not 3 <= len(regions) <= 128:
        return None
    regions.sort(key=len)
    if len(regions[0]) != len(regions[-2]) or len(regions[-1]) <= len(regions[0]):
        return None
    boxes = [_box(part) for part in regions]
    shapes = [(y-a+1, z-b+1) for a,b,y,z in boxes]
    if len(set(shapes[:-1])) != 1 or any(len(p) != h*w for p, (h,w) in zip(regions, shapes)):
        return None
    h, w = shapes[0]
    kh, kw = shapes[-1]
    if min(h,w) < 2 or kh % h or kw % w or kh//h != kw//w:
        return None
    scale = kh // h
    key = _crop(s.g, boxes[-1])
    colors = {v for row in key for v in row} - {s.bg}
    if len(colors) != 1:
        return None
    marker = colors.pop()
    if any(x != key[i//scale*scale][j//scale*scale] for i,row in enumerate(key) for j,x in enumerate(row)):
        return None
    stencil = [(r,c) for r in range(h) for c in range(w) if key[r*scale][c*scale] == marker]
    if not 1 < len(stencil) < h*w:
        return None
    regular = {s.g[r][c] for region in regions[:-1] for r,c in region} - {s.bg}
    if len(regular) != 1 or marker in regular:
        return None
    ink = regular.pop()
    out = s.canvas()
    for a,b,_,_ in boxes[:-1]:
        if all(s.g[a+r][b+c] == ink for r,c in stencil):
            for r,c in stencil:
                out[a+r][b+c] = marker
    return out


def _stripe_fans(s, transpose=None):
    """On either side of a marked band, widen the central gap one tile per step."""
    if len(s.colors) != 2 or (marker := s.color_roles.get('rare')) is None:
        return None
    if transpose is None:
        # A maker can turn the striped paper between examples. Require a
        # unique axis or equivalent predictions in the two possible frames.
        rows, columns = _stripe_fans(s, False), _stripe_fans(s, True)
        if rows and columns and rows != columns:
            return None
        return rows or columns
    from .grid_assembly import _bands
    grid = _transpose(s.g) if transpose else s.g
    strips = _bands(grid, s.bg)
    if not strips or len(strips) < 3:
        return None
    marks = [(c,r) if transpose else (r,c) for r,c in s.colors[marker]]
    top, left, bottom, right = _box(marks)
    width = right-left+1
    if len(marks) != (bottom-top+1)*width:
        return None
    center = next((i for i,strip in enumerate(strips) if (strip[0],strip[-1]) == (top,bottom)), None)
    if center is None:
        return None
    out = [row[:] for row in grid]
    for i, strip in enumerate(strips):
        if i == center:
            continue
        margin = (abs(i-center)-1)*width
        for r in strip:
            for c, x in enumerate(grid[r]):
                if x != s.bg and not left-margin <= c <= right+margin:
                    out[r][c] = 10
    return _transpose(out) if transpose else out


def _panel_exchange(s):
    """Exchange a framed icon and its solid code tile using a separate color key."""
    parts = s.objects(4, False)
    if not 3 <= len(parts) <= 10:
        return None
    codebook = max(parts, key=len)
    panels = [p for p in parts if p is not codebook]
    if len(codebook) <= len(panels[0]) or len(set(map(len,panels))) != 1:
        return None
    for part in parts:
        a,b,y,z = _box(part)
        if len(part) != (y-a+1)*(z-b+1):
            return None
    by_color = defaultdict(list)
    for r,c in codebook:
        by_color[s.g[r][c]].append((r,c))
    if len(by_color) != len(panels)+1:
        return None
    field = max(by_color, key=lambda k: len(by_color[k]))
    field_size = len(by_color.pop(field))
    if field_size <= max(map(len, by_color.values())):
        return None
    frames, accents, names = set(), set(), {}
    for part in panels:
        a,b,y,z = _box(part)
        if y-a != z-b or y-a < 3:
            return None
        frame = s.g[a][b]
        colors = {s.g[r][c] for r,c in part} - {frame}
        if colors:
            if len(colors) != 1 or any(s.g[r][c] != frame for r,c in part if r in (a,y) or c in (b,z)):
                return None
            frames.add(frame)
            accents.update(colors)
    if len(frames) != 1 or len(accents) != 1:
        return None
    frame, accent = frames.pop(), accents.pop()
    side = y-a-1
    icons = {}
    for name, cells in by_color.items():
        a,b,y,z = _box(cells)
        if (y-a+1,z-b+1) != (side,side):
            return None
        icon = [[int(v == name) for v in row] for row in _crop(s.g, (a,b,y,z))]
        icons[name] = icon
        for _, trans in _GEOMETRY:
            mask = tuple(map(bytes, trans(icon)))
            if names.setdefault(mask,name) != name:
                return None
    out = s.canvas()
    seen = set()
    for part in panels:
        a,b,y,z = _box(part)
        if all(s.g[r][c] == s.g[a][b] for r,c in part):
            name = s.g[a][b]
            if name not in icons:
                return None
            for r,c in part:
                border = r in (a,y) or c in (b,z)
                out[r][c] = frame if border or not icons[name][r-a-1][c-b-1] else accent
        else:
            interior = _crop(s.g,(a,b,y,z),1)
            name = names.get(tuple(bytes(v == accent for v in row) for row in interior))
            if name is None:
                return None
            for r,c in part:
                out[r][c] = name
        if name in seen:
            return None
        seen.add(name)
    return out


def infer_legends(engine, pairs, changes):
    if not all(len(s.colors) >= 2 for s, _ in pairs):
        return
    if all(x != s.bg and y != s.bg for s,x,y in changes):
        if all(y == s.color_roles.get('rare') for s,_,y in changes):
            for degree in (4,8):
                engine.offer(f'color translated copies of marked {degree}-connected components', 6,
                             partial(_marked_components, degree=degree))
        if all(len(s.colors) == 2 for s, _ in pairs):
            engine.offer('expand gap along the marked band axis', 7, _stripe_fans, recolor='marks')
            for transpose, axis in ((False, 'rows'), (True, 'columns')):
                engine.offer(f'expand gap by marker width on each band of {axis}', 7,
                             partial(_stripe_fans, transpose=transpose), recolor='marks')
        if all(len(s.colors) == 3 for s, _ in pairs):
            engine.offer('highlight matches of a scaled stencil in divided panels', 7, _large_key)
        if all(len(s.colors) >= 4 for s, _ in pairs):
            engine.offer('exchange icons and color tiles using a separate shape legend', 8, _panel_exchange)
