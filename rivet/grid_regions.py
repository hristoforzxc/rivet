"""Region masks, learned coverings and spatial color keys for equal-size grids."""
from collections import Counter, defaultdict
from functools import partial

from .grid_search import _GEOMETRY, _Scene, _box, _crop, _shape
from .grid_rules import _stamp


def _tile_cover(s, pieces, budget=4096):
    """Tile one silhouette by translation. Accept only a unique final coloring.

    Different partitions with identical colors are equivalent. An exhaustive
    check that runs out of work units is inconclusive, even after a first fit.
    """
    if not 2 <= len(s.ink) <= 80 or len(s.colors) != 1:
        return None
    bits = {p: 1 << i for i, p in enumerate(s.ink)}
    choices = [[] for _ in s.ink]
    for shape, color in pieces.items():
        y, x = shape[0]
        for r, c in s.ink:
            mask = 0
            for i, j in shape:
                bit = bits.get((r+i-y, c+j-x))
                if not bit:
                    break
                mask |= bit
            else:
                cells = mask
                while cells:
                    bit = cells & -cells
                    choices[bit.bit_length()-1].append((mask, color))
                    cells ^= bit
    if not all(choices):
        return None
    order = sorted(range(len(choices)), key=lambda i: len(choices[i]))
    solution = None
    layers = [0]*10

    def visit(left):
        nonlocal budget, solution
        if not left:
            if solution is None:
                solution = tuple(layers)
            return solution == tuple(layers)
        index = next(i for i in order if (1 << i) & left)
        for mask, color in choices[index]:
            budget -= 1
            if budget < 0:
                return False
            if left & mask == mask:
                layers[color] |= mask
                if not visit(left ^ mask):
                    return False
                layers[color] ^= mask
        return True

    if not visit((1 << len(s.ink))-1) or not solution:
        return None
    out = s.canvas()
    for (r, c), bit in bits.items():
        out[r][c] = next(x for x, layer in enumerate(solution) if bit & layer)
    return out


def _tiles(engine, pairs):
    shapes = defaultdict(list)
    for s, out in pairs:
        if len(s.colors) != 1 or not 4 <= len(s.ink) <= 80:
            return
        if any(out[r][c] == s.bg for r, c in s.ink):
            return
        for obj in _Scene(out, s.bg).objects(4, True):
            r, c = obj[0]
            shapes[out[r][c]].append(_shape(obj))
    if not 2 <= len(shapes) <= 6:
        return
    table = {}
    for color, blocks in shapes.items():
        # Two touching copies can appear as one monochrome block. Try the
        # smallest visible pieces only, and re-cover every training mask.
        size = min(map(len, blocks))
        if not 2 <= size <= 12 or len(blocks) < 2:
            return
        for block in blocks:
            if len(block) % size or (len(block) == size and table.setdefault(block, color) != color):
                return
    if len(table) <= 10:
        engine.offer(f'tile silhouette with {len(table)} learned colored shapes', 6 + len(table),
                     partial(_tile_cover, pieces=table))


def _distances(obj):
    a, b, d, e = _box(obj)
    for r, c in obj:
        yield r, c, (r-a, c-b, d-r, e-c, min(r-a, c-b, d-r, e-c))


def _strip(s, degree, side, depth):
    out = s.canvas()
    for obj in s.objects(degree, True):
        for r, c, ds in _distances(obj):
            if ds[side] < depth:
                out[r][c] = s.bg
    return out


def _remove_marked(s, degree, select, keep):
    marker = s.color_roles.get('rare')
    groups = s.objects(degree, False)
    if marker is None or len(s.colors) < 2 or len(groups) < 2:
        return None
    scores = [sum(s.g[r][c] == marker for r, c in obj) for obj in groups]
    chosen = select(scores)
    if scores.count(chosen) != 1:
        return None
    out = s.canvas()
    for obj, score in zip(groups, scores):
        if (score == chosen) != keep:
            for r, c in obj:
                out[r][c] = s.bg
    return out


def _erasures(engine, pairs):
    for degree in (4, 8):
        for fn in (min, max):
            for keep in (True, False):
                label = 'keep' if keep else 'remove'
                engine.offer(f'{label} {degree}-connected object with {fn.__name__} rare marks', 5,
                             partial(_remove_marked, degree=degree, select=fn, keep=keep))
        removed = [0]*5
        kept = [31]*5
        for s, out in pairs:
            engine.tick()
            for obj in s.objects(degree, True):
                for r, c, ds in _distances(obj):
                    for i, d in enumerate(ds):
                        if out[r][c] == s.bg:
                            removed[i] = max(removed[i], d+1)
                        else:
                            kept[i] = min(kept[i], d)
        for side, label in enumerate(('top', 'left', 'bottom', 'right', 'all sides')):
            depth = removed[side]
            if 0 < depth <= kept[side] < 31:
                engine.offer(f'trim {depth} from {label} of each {degree}-connected shape', 4 + depth,
                             partial(_strip, degree=degree, side=side, depth=depth))


def _step_squares(s, largest, step):
    out = s.canvas(blank=True)
    for obj in s.objects(4, True):
        a, b, d, e = _box(obj)
        size = d-a+1
        if size != e-b+1 or size % 2 != 1 or size > largest or len(obj) != size**2:
            return None
        radius = (size//2 + step) % (largest//2 + 1)
        y, x = a+size//2, b+size//2
        if not s.inside(y-radius, x-radius) or not s.inside(y+radius, x+radius):
            return None
        for r in range(y-radius, y+radius+1):
            for c in range(x-radius, x+radius+1):
                if out[r][c] != s.bg:
                    return None
                out[r][c] = s.g[a][b]
    return out


def _cycle_corners(s, step, exclude=None):
    corners = [s.g[0][0], s.g[0][-1], s.g[-1][-1], s.g[-1][0]]
    colors = list(dict.fromkeys(x for x in corners if x != exclude))
    if len(colors) < 2:
        return None
    table = {x: colors[(i+step) % len(colors)] for i, x in enumerate(colors)}
    return [[table.get(x, x) for x in row] for row in s.g]


def _blocks(s):
    """Yield rectangular fields cut out of a uniform surround, or fail closed."""
    fields = []
    for group in s.objects(4, False):
        a, b, y, x = _box(group)
        if len(group) != (y-a+1)*(x-b+1) or a == y or b == x:
            return []
        field = _crop(s.g, (a,b,y,x))
        fields.append((a, b, field, Counter(v for row in field for v in row)))
    return fields


def _copy_blocks(s, transform):
    donors, targets = [], []
    for a,b,field,counts in _blocks(s):
        if len(counts) == 1:
            targets.append((a,b,len(field),len(field[0])))
        else:
            donors.append(transform(field))
    if not targets or not donors:
        return None
    out = s.canvas()
    for a,b,h,w in targets:
        matches = [g for g in donors if len(g) == h and len(g[0]) == w]
        if not matches or any(g != matches[0] for g in matches[1:]):
            return None
        for i,row in enumerate(matches[0]):
            out[a+i][b:b+w] = row
    return out


def _repeat_fields(s):
    fields = _blocks(s)
    if not fields:
        return None
    out = s.canvas()
    for a,b,field,counts in fields:
        if len(counts) < 2:
            continue
        (base,n), (_,m) = counts.most_common(2)
        if n == m:
            return None
        t,l,y,x = _box([(i,j) for i,row in enumerate(field) for j,v in enumerate(row) if v != base])
        h,w = y-t+1,x-l+1
        for i,row in enumerate(field):
            for j in range(len(row)):
                out[a+i][b+j] = field[t+(i-t)%h][l+(j-l)%w]
    return out


def _marker_boxes(s, color, radius):
    points = s.colors.get(color, ())
    if not 2 <= len(points) <= 200:
        return None
    out = s.canvas()
    remaining = set(points)
    for p in points:
        if p not in remaining:
            continue
        remaining.remove(p)
        group = [p]
        for r,c in group:
            for i in range(r-radius,r+radius+1):
                for j in range(c-radius,c+radius+1):
                    if (i,j) in remaining:
                        remaining.remove((i,j))
                        group.append((i,j))
        t,l,y,x = _box(group)
        for i in range(t,y+1):
            for j in range(l,x+1):
                if s.g[i][j] != color:
                    out[i][j] = 10
    return out


def _center_cells(s):
    # A disconnected island within the outline uses the outline's center.
    # Overlapping outlines with no containment leave the reference ambiguous.
    cells = []
    boxes = [_box(obj) for obj in s.objects(4, True)]
    occupied = set()
    for a,b,y,x in sorted(boxes, key=lambda b: (b[2]-b[0]+1)*(b[3]-b[1]+1), reverse=True):
        field = {(r,c) for r in range(a,y+1) for c in range(b,x+1)}
        if field <= occupied:
            continue
        if not occupied.isdisjoint(field):
            return None
        if (y-a)%2 or (x-b)%2 or y-a < 2 or x-b < 2:
            return None
        occupied.update(field)
        for r,c in field:
            if s.g[r][c] != s.bg:
                cells.append((r,c,(r-(y+a)//2,c-(x+b)//2)))
    return cells


def _color_centers(s, table):
    cells = _center_cells(s)
    if not cells:
        return None
    out = s.canvas()
    for r,c,key in cells:
        if key in table:
            out[r][c] = table[key]
    return out


def _center_stencil(engine, pairs):
    table = {}
    seen = set()
    for s, answer in pairs:
        cells = _center_cells(s)
        if not cells:
            return
        for r,c,key in cells:
            value = answer[r][c]
            if value != s.g[r][c]:
                if max(map(abs,key)) > 3 or table.setdefault(key,value) != value:
                    return
                seen.add(s)
    if 2 <= len(table) <= 25 and len(seen) >= 2:
        engine.offer(f'color occupied cells by {len(table)} offsets from object center', 6+len(table),
                     partial(_color_centers, table=table))


def _mark_tiles(s):
    """Use the sole contrasting tile as a pattern, then join aligned matches."""
    from .grid_assembly import _bands
    if len(s.colors) != 2 or (key := s.color_roles.get('rare')) is None:
        return None
    rows, cols = _bands(s.g, s.bg), _bands(zip(*s.g), s.bg)
    if not rows or not cols or not 3 <= len(rows)*len(cols) <= 100:
        return None
    tiles, keys = {}, []
    for i, ys in enumerate(rows):
        for j, xs in enumerate(cols):
            points = [(r,c) for r in ys for c in xs if s.g[r][c] != s.bg]
            colors = {s.g[r][c] for r,c in points}
            if len(colors) != 1:
                return None
            if key in colors:
                keys.append((i,j))
            tiles[i,j] = tuple((r-ys[0],c-xs[0]) for r,c in points)
    if len(keys) != 1:
        return None
    matches = {p for p,shape in tiles.items() if shape == tiles[keys[0]]}
    if len(matches) < 2:
        return None
    between = set()
    for axis in (0,1):
        lines = defaultdict(list)
        for p in matches:
            lines[p[axis]].append(p[1-axis])
        for k, ends in lines.items():
            between.update((k,n) if not axis else (n,k) for n in range(min(ends)+1,max(ends)))
    out = s.canvas()
    for i,j in matches | between:
        for y,x in tiles[i,j]:
            out[rows[i][y]][cols[j][x]] = key if (i,j) in matches else 10
    return out


def _legend_shapes(s):
    """An isolated miniature is a spatial color legend for repeated objects."""
    parts = s.objects(8, False)
    if not 3 <= len(parts) <= 65:
        return None
    keys = [p for p in parts if len({s.g[r][c] for r, c in p}) > 1]
    if len(keys) != 1 or len(keys[0]) != len(parts)-1:
        return None
    key = keys[0]
    others = [p for p in parts if p is not key]
    boxes = [_box(obj) for obj in others]
    ys = {n: i for i, n in enumerate(sorted({a for a, _, _, _ in boxes}))}
    xs = {n: i for i, n in enumerate(sorted({b for _, b, _, _ in boxes}))}
    locations = [(ys[a], xs[b]) for a, b, _, _ in boxes]
    if tuple(sorted(locations)) != _shape(key):
        return None
    t, l, _, _ = _box(key)
    out = s.canvas()
    for obj, (i, j) in zip(others, locations):
        for r, c in obj:
            out[r][c] = s.g[t+i][l+j]
    return out


def _corner_key(s):
    """A solid L-shaped gutter separates a corner palette from a larger field."""
    found = []
    for bottom in (False, True):
        for right in (False, True):
            y = s.h-1 if bottom else 0
            x = s.w-1 if right else 0
            wall = s.g[y][s.w-1-x]
            if s.g[s.h-1-y][x] != wall or wall == s.bg:
                continue
            height = sum(all(v == wall for v in row) for row in s.g)
            width = sum(all(v == wall for v in col) for col in zip(*s.g))
            # Measure the two arms from their ends. Validate every cell of
            # both gutters below, including the edge next to the field.
            if height or width:
                continue
            h = next((k for k in range(s.h) if s.g[abs(y-k)][s.w-1-x] != wall), s.h)
            w = next((k for k in range(s.w) if s.g[s.h-1-y][abs(x-k)] != wall), s.w)
            if not (1 < h <= 6 and 1 < w <= 6 and (s.h-h) % h == (s.w-w) % w == 0):
                continue
            by, bx = (s.h-h if bottom else 0), (s.w-w if right else 0)
            fy, fx = (0 if bottom else h), (0 if right else w)
            if any(s.g[r][c] != wall for r in range(s.h) for c in range(s.w)
                   if (by <= r < by+h) != (bx <= c < bx+w)):
                continue
            palette = _crop(s.g, (by, bx, by+h-1, bx+w-1))
            if len({v for row in palette for v in row}) < 2:
                continue
            out = s.canvas()
            sy, sx = (s.h-h)//h, (s.w-w)//w
            for i in range(s.h-h):
                for j in range(s.w-w):
                    if s.g[fy+i][fx+j] != s.bg:
                        out[fy+i][fx+j] = palette[i//sy][j//sx]
            found.append(out)
    if found and all(g == found[0] for g in found):
        return found[0]


def _regions(s):
    """Find all open row/column bands between full lines of the same color."""
    rows = {i: row[0] for i, row in enumerate(s.g) if len(set(row)) == 1}
    cols = {i: col[0] for i, col in enumerate(zip(*s.g)) if len(set(col)) == 1}
    if not rows or not cols:
        return None
    def bands(n, bars):
        parts = []
        for i in range(n):
            if i in bars:
                continue
            if i == 0 or i-1 in bars:
                parts.append([])
            parts[-1].append(i)
        return parts
    ys, xs = bands(s.h, rows), bands(s.w, cols)
    if len(ys) >= 2 and len(xs) >= 2:
        return ys, xs


def _section_marks(s, reverse):
    bands = _regions(s)
    if not bands or any(len(axis) % 2 == 0 for axis in bands):
        return None
    ys, xs = bands
    if reverse:
        xs.reverse()
    out = s.canvas()
    for i, index in enumerate((0, len(ys)//2, -1)):
        for r in ys[index]:
            for c in xs[(0, len(xs)//2, -1)[i]]:
                out[r][c] = 10+i
    return out


def _expand_panel(s, metric, choose):
    bands = _regions(s)
    if not bands:
        return None
    ys, xs = bands
    if not all(len(part) == len(axis) for axis in bands for part in axis):
        return None
    panels = [[[s.g[r][c] for c in cols] for r in rows] for rows in ys for cols in xs]
    if metric == 'palette':
        scores = [len({v for row in p for v in row}) for p in panels]
    else:
        scores = [sum(v != s.bg for row in p for v in row) for p in panels]
    target = choose(scores)
    if scores.count(target) != 1:
        return None
    key = panels[scores.index(target)]
    out = s.canvas()
    for i, rows in enumerate(ys):
        for j, cols in enumerate(xs):
            for r in rows:
                for c in cols:
                    out[r][c] = key[i][j]
    return out


def _replicas(s, source, marker):
    if marker == 'rare':
        marker = s.color_roles.get('rare')
    points = [(r, c) for r, row in enumerate(s.g) for c, value in enumerate(row) if value == marker]
    if 2 <= len(points) <= 40:
        return _stamp(s.g, offsets=_shape(points), old=source, new=marker, policy='all')


def infer_regions(engine, pairs, changes):
    """Consider local rules only after simpler transforms have failed."""
    if engine.groups:
        return
    ink = all(x != s.bg for s, x, _ in changes)
    if ink:
        if all(y == s.bg for s, _, y in changes):
            _erasures(engine, pairs)
        else:
            _tiles(engine, pairs)
            if all(len(s.colors) == 1 for s, _ in pairs):
                _center_stencil(engine, pairs)
            if all(len(s.colors) >= 2 for s, _ in pairs):
                engine.offer('color objects by isolated spatial key', 6, _legend_shapes)
                engine.offer('project a corner palette across the field', 6, _corner_key)
                engine.offer('repeat each field motif from its own origin', 6, _repeat_fields)
                engine.offer('highlight matching tiles and join them on rows or columns', 7,
                             _mark_tiles, recolor='marks')
                if all(2 <= len(s.objects(4, False)) <= 12 for s, _ in pairs):
                    for name, transform in _GEOMETRY:
                        engine.offer('copy colored rectangles into solid targets, '+name, 6,
                                     partial(_copy_blocks, transform=transform))
    if any(x == s.bg for s, x, _ in changes) and any(y == s.bg for s, _, y in changes):
        if all(set(s.colors) == {x for row in out for x in row if x != s.bg} for s, out in pairs):
            largest = max((len(obj) for s, _ in pairs for obj in s.objects(4, True)), default=0)
            side = int(largest**0.5)
            if side >= 3 and side**2 == largest and side % 2:
                for step in (-1, 1):
                    engine.offer(f'cycle centered squares, step={step}, maximum={side}', 6,
                                 partial(_step_squares, largest=side, step=step))
    if engine.extra:
        return
    stable = set.intersection(*[{x for row in s.g for x in row} for s, _ in pairs])
    stable.difference_update(x for _,x,_ in changes)
    if len({y for _,_,y in changes}) == 1:
        if len({x for _,x,_ in changes}) > 1:
            from .grid_patterns import _squares
            for size in range(2, min(7,1+min(min(s.h,s.w) for s,_ in pairs))):
                engine.offer(f'fill all solid {size}x{size} windows', 5,
                             partial(_squares, size=size, any_color=True), recolor='marks')
        for color in sorted(stable - {0}):
            for radius in (1, 2):
                engine.offer(f'fill boxes around clusters of {color} within radius {radius}', 5+radius,
                             partial(_marker_boxes, color=color, radius=radius), recolor='marks')
    if all(len(s.colors) >= 2 for s, _ in pairs):
        for step in (-1, 1):
            engine.offer(f'cycle distinct corner colors, step={step}', 4, partial(_cycle_corners, step=step))
            for color in sorted(stable):
                if any(color in (s.g[0][0],s.g[0][-1],s.g[-1][0],s.g[-1][-1]) for s,_ in pairs):
                    engine.offer(f'cycle distinct corner colors except {color}, step={step}', 5,
                                 partial(_cycle_corners, step=step, exclude=color))
    if all(_regions(s) for s, _ in pairs):
        for reverse in (False, True):
            engine.offer(f'color diagonal corner and center sections, reverse={reverse}', 5,
                         partial(_section_marks, reverse=reverse), recolor='marks', mask='occupancy')
        for metric in ('palette', 'ink'):
            for choose in (min, max):
                engine.offer(f'expand panel with {choose.__name__} {metric} over all sections', 5,
                             partial(_expand_panel, metric=metric, choose=choose))
    edits = {(x, y) for _, x, y in changes}
    if len(edits) == 1:
        (source, marker), = edits
        engine.offer(f'recolor all copies of shape {marker} in {source}', 5,
                     partial(_replicas, source=source, marker=marker))
    elif len({x for x, _ in edits}) == 1 and all(y == s.color_roles.get('rare') for s, x, y in changes):
        source = changes[0][1]
        engine.offer(f'recolor all copies of rare shape in {source}', 5,
                     partial(_replicas, source=source, marker='rare'))
