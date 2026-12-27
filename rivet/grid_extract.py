"""Compose small grids from subimages, keyed shapes and ordered components."""
from collections import Counter
from functools import partial

from .grid_counts import _frame, _outlines
from .grid_layouts import _dims
from .grid_motifs import infer_motifs
from .grid_panels import _pieces
from .grid_search import _Scene, _box, _compress, _crop, _resize, _summarize, _transpose
from .grid_tallies import infer_tallies
from .grid_ranking import simple_fit


def _trim(s):
    return _crop(s.g, s.bounds)


def _compact(s):
    image = _trim(s)
    if image:
        return _transpose(_compress(_transpose(_compress(image))))


def _quarter(s):
    image = _trim(s)
    if not image or image != image[::-1] or any(row != row[::-1] for row in image):
        return None
    h, w = _dims(image)
    return [row[:(w+1)//2] for row in image[:(h+1)//2]]


def _swap(s):
    if len(s.colors) == 2:
        x, y = s.colors
        return [[x if v == y else y if v == x else v for v in row] for row in _trim(s)]


def _enlarge(s, sy, sx, mode):
    if s.bounds:
        return _resize(_Scene(_trim(s), s.bg), sy, sx, mode)


def _framed(s):
    """Scale a detached or inset motif until it fills the interior of its frame."""
    frame = _frame(s)
    if not frame:
        return None
    t, l, b, r = frame
    color = s.g[t][l]
    box = _box([(i, j) for i, j in s.ink if s.g[i][j] != color])
    if not box:
        return None
    tile = _Scene(_crop(s.g, box), s.bg)
    h, w = b-t-1, r-l-1
    if color in tile.colors or h % tile.h or w % tile.w:
        return None
    center = _resize(tile, h//tile.h, w//tile.w, 'stretch')
    return [[color]*(w+2)] + [[color]+row+[color] for row in center] + [[color]*(w+2)]


def _fullest_frame(s):
    frames = []
    for box in _outlines(s):
        inner = _crop(s.g, box, 1)
        count = Counter(v for row in inner for v in row if v != s.bg)
        if len(count) == 1:
            x, = count
            frames.append((count[x], box, x))
    if frames:
        n, box, x = max(frames)
        if sum(k == n for k, _, _ in frames) == 1:
            return [[v if v == s.bg else x for v in row] for row in _crop(s.g, box)]


def _broken_frame(s):
    """Extract an object indicated by a gapped or edge-clipped outline.

    Require evidence for both axes. An unobserved side may lie beyond the
    canvas. Group the contents by connectivity, as their color may repeat
    outside the frame.
    """
    result = None
    for x, points in s.colors.items():
        if len(points) < 4:
            continue
        t, l, b, r = _box(points)
        if min(b-t, r-l) < 2 or len(points) >= 2*(b-t+r-l):
            continue
        rows = {i for i, j in points if l < j < r}
        cols = {j for i, j in points if t < i < b}
        if not rows or not cols or not rows <= {t, b} or not cols <= {l, r}:
            continue
        t, b = t if t in rows else -1, b if b in rows else s.h
        l, r = l if l in cols else -1, r if r in cols else s.w
        if any(i not in (t, b) and j not in (l, r) for i, j in points):
            continue
        selected = []
        for part in s.objects(8, True):
            i, j = part[0]
            if s.g[i][j] == x:
                continue
            if any(t < i < b and l < j < r for i, j in part):
                selected.append(part)
        if len(selected) != 1:
            continue
        obj, = selected
        if not all(t < i < b and l < j < r for i, j in obj):
            continue
        crop = _crop(s.g, _box(obj))
        if result is not None and result != crop:
            return None
        result = crop
    return result


def _legend(s):
    """Detached two-color dominoes specify substitutions on the main object."""
    patches = sorted(s.objects(4, False), key=len, reverse=True)
    if len(patches) < 2 or len(patches[0]) <= 2 or any(len(p) != 2 for p in patches[1:]):
        return None
    image = _crop(s.g, _box(patches[0]))
    palette = {v for row in image for v in row}
    table = {}
    for pair in patches[1:]:
        a, b = (s.g[r][c] for r, c in pair)
        if b not in palette:
            a, b = b, a
        if b not in palette or a in palette or table.setdefault(b, a) != a:
            return None
    return [[table.get(v, v) for v in row] for row in image]


def _combine_patches(s):
    """Aligned rectangular patches on a common backing, with no conflicting ink."""
    pieces = s.objects(4, False)
    if not 2 <= len(pieces) <= 30:
        return None
    tiles = [_crop(s.g, _box(p)) for p in pieces]
    h, w = _dims(tiles[0])
    if any(_dims(tile) != (h, w) for tile in tiles):
        return None
    counts = Counter(v for tile in tiles for row in tile for v in row)
    best = counts.most_common(2)
    if len(best) < 2 or best[0][1] == best[1][1]:
        return None
    base = best[0][0]
    out = [[base]*w for _ in range(h)]
    for tile in tiles:
        for r, row in enumerate(tile):
            for c, v in enumerate(row):
                if v != base:
                    if out[r][c] not in (v, base):
                        return None
                    out[r][c] = v
    return out


def _center_colors(s):
    """Center each independent color layer at the common midpoint."""
    if len(s.colors) < 2:
        return None
    boxes = {x: _box(points) for x, points in s.colors.items()}
    h = max(b-t+1 for t, l, b, r in boxes.values())
    w = max(r-l+1 for t, l, b, r in boxes.values())
    out = [[s.bg]*w for _ in range(h)]
    for x, (t, l, b, r) in boxes.items():
        if (h-1-b+t) % 2 or (w-1-r+l) % 2:
            return None
        dy, dx = (h-1-b-t)//2, (w-1-r-l)//2
        for i, j in s.colors[x]:
            if out[i+dy][j+dx] != s.bg:
                return None
            out[i+dy][j+dx] = x
    return out


def _rings(s):
    """An outline or line specifies the side length of each concentric square."""
    layers = {}
    for x, pts in s.colors.items():
        t, l, b, r = _box(pts)
        size = max(b-t, r-l)+1
        if size in layers or any(i not in (t,b) and j not in (l,r) for i,j in pts):
            return None
        layers[size] = x
    n = max(layers, default=0)
    if len(layers) < 2 or len(layers) != (n+1)//2:
        return None
    colors = [layers[k] for k in sorted(layers,reverse=True)]
    return [[colors[min(i,j,n-1-i,n-1-j)] for j in range(n)] for i in range(n)]


def _frame_order(s, concentric):
    """Recover the drawing order from colors occluding a rectangular perimeter."""
    if len(s.colors) < 2:
        return None
    above = {}
    for x, pts in s.colors.items():
        t, l, b, r = _box(pts)
        if t == b or l == r or any(i not in (t,b) and j not in (l,r) for i,j in pts):
            return None
        seen = {s.g[i][j] for i in (t,b) for j in range(l,r+1)}
        seen.update(s.g[i][j] for j in (l,r) for i in range(t,b+1))
        if s.bg in seen:
            return None
        above[x] = seen - {x}
    # An inconsistent crossing cannot establish either order. Other
    # intersections may still imply a unique ordering by transitivity.
    above = {x:{y for y in blockers if x not in above[y]} for x, blockers in above.items()}
    order = []
    while above:
        visible = [x for x, blockers in above.items() if not blockers]
        if len(visible) != 1:
            return None
        x, = visible
        order.insert(0, x)
        del above[x]
        for blockers in above.values():
            blockers.discard(x)
    if not concentric:
        return [[x] for x in order]
    n = 2*len(order)-1
    return [[order[min(i,j,n-1-i,n-1-j)] for j in range(n)] for i in range(n)]


def _join(s, mode):
    """Lay equal-size tiles along the axis of greatest separation."""
    parts = s.objects(8, False)
    if mode == 'outlines':
        boxes = list(_outlines(s))
    else:
        boxes = [_box(p) for p in parts if mode != 'keys' or len(p) > 1]
    if not 2 <= len(boxes) <= 30:
        return None
    sizes = {(b-t+1, r-l+1) for t, l, b, r in boxes}
    if len(sizes) != 1:
        return None
    h, w = sizes.pop()
    dy, dx = (max(xs)-min(xs) for xs in list(zip(*boxes))[:2])
    if dy == dx:
        return None
    axis = int(dx > dy)
    if len(boxes)*(h,w)[axis] > 30 or len({box[axis] for box in boxes}) != len(boxes):
        return None
    boxes.sort(key=lambda box: box[axis])
    tiles = [_crop(s.g, box) for box in boxes]
    if mode == 'keys':
        keys = [p[0] for p in parts if len(p) == 1]
        if len(keys) != len(tiles) or len({p[axis] for p in keys}) != len(keys):
            return None
        keys.sort(key=lambda p: p[axis])
        tiles = [[[s.g[i][j] if x != s.bg else s.bg for x in row] for row in tile]
                 for tile, (i,j) in zip(tiles, keys)]
    if axis == 0:
        return [row for tile in tiles for row in tile]
    return [[x for row in line for x in row] for line in zip(*tiles)]


def _asymmetric(s, *, horizontal=False):
    parts = s.objects(8, False)
    if not 2 <= len(parts) <= 32:
        return None
    images = [_crop(s.g, _box(p)) for p in parts]
    odd = [g for g in images if (g != g[::-1] if horizontal else any(row != row[::-1] for row in g))]
    if len(odd) == 1:
        return odd[0]


def _chart(s, metric, size=None):
    if not s.colors:
        return None
    if metric == 'components':
        counts = Counter(s.g[p[0][0]][p[0][1]] for p in s.objects(4,True))
    else:
        counts = Counter({x:max(r for r,c in pts)-min(r for r,c in pts)+1 for x,pts in s.colors.items()})
    if size:
        h, w = size
        values = [x for x,n in sorted(counts.items(),reverse=True) for _ in range(n)]
        if len(values) > h*w:
            return None
        values += [10]*(h*w-len(values))
        return [values[i:i+w] for i in range(0,len(values),w)]
    if max(counts.values()) > 30 or len(set(counts.values())) != len(counts):
        return None
    n = max(counts.values())
    if metric == 'components':
        return [[s.bg]*(n-k)+[x]*k for x,k in counts.most_common()]
    return [[x if i<k else s.bg for x,k in counts.most_common()] for i in range(n)]


def _dominant_component(s, size):
    parts = sorted(s.objects(4,True), key=len, reverse=True)
    if not parts or len(parts)>1 and len(parts[0]) == len(parts[1]):
        return None
    i,j = parts[0][0]
    return [[s.g[i][j]] * size[1] for _ in range(size[0])]


def infer_extractions(engine):
    pairs = list(zip(engine.scenes, engine.answers))
    dims = [_dims(g) for s,g in pairs]
    if any(h*w >= s.h*s.w or not s.bounds for (s,_),(h,w) in zip(pairs,dims)):
        return
    offer = engine.offer
    # A role swap transfers to a disjoint palette even when a literal mapping fits.
    if all(len(s.colors) == 2 for s,_ in pairs):
        offer('exchange foreground colors after trimming',4,_swap)
    if all(h > 1 and w > 1 for h,w in dims):
        offer('crop the object inside a broken frame',3,_broken_frame)
    offer('crop only object lacking left-right symmetry',3,_asymmetric)
    offer('crop only object lacking top-bottom symmetry',3,partial(_asymmetric, horizontal=True))
    if simple_fit(engine.groups):
        return
    infer_tallies(engine,pairs,dims)
    if all(w == 1 and h == len(s.colors) for (s,_),(h,w) in zip(pairs,dims)):
        offer('read overlapping rectangular frames from back to front',5,partial(_frame_order,concentric=False))
    if all(h*w == 1 for h,w in dims):
        return
    if all(h == w for h,w in dims):
        offer('make concentric frames by side length',5,_rings)
        offer('make concentric frames by drawing order',5,partial(_frame_order,concentric=True))
    if len(set(dims)) == 1:
        size = dims[0]
        if all(len({x for row in g for x in row}) == 1 for _,g in pairs):
            offer(f'fill {size} with largest connected component color',5,partial(_dominant_component,size=size))
        if size[0]*size[1] <= 36:
            offer(f'pack component counts in descending color order into {size}',6,
                  partial(_chart,metric='components',size=size),recolor='marks')
    for metric in ('components','vertical span'):
        offer('plot color histogram by '+metric,5,partial(_chart,metric=metric))
    for mode in ('all','outlines','keys'):
        offer('concatenate aligned shapes by separation, '+mode,5,partial(_join,mode=mode))
    for label, fn in [('collapse runs after trimming background', _compact),
                      ('extract quadrant of trimmed reflection', _quarter),
                      ('fill outlined rectangle with enlarged motif', _framed),
                      ('recolor fullest frame with interior ink', _fullest_frame),
                      ('recolor patch using detached dominoes', _legend),
                      ('superimpose patches on their common backing', _combine_patches),
                      ('superimpose centered color layers', _center_colors)]:
        offer(label,5,fn)
    _panel_extractions(engine,pairs,dims)
    infer_motifs(engine,pairs,dims)
    scales = set()
    for (s,_), (h,w) in zip(pairs,dims):
        t,l,b,r = s.bounds
        if h%(b-t+1) or w%(r-l+1):
            return
        scales.add((h//(b-t+1), w//(r-l+1)))
    if len(scales) == 1 and (1,1) not in scales:
        sy,sx = scales.pop()
        for mode in ('tile','stretch'):
            offer(f'crop then {mode} {sy}x{sx}',4,partial(_enlarge,sy=sy,sx=sx,mode=mode))

def _between(s, a, b):
    """Read the intervals enclosed by two marker runs on each marked row."""
    out = []
    for row in s.g:
        if a not in row and b not in row:
            continue
        runs = []
        for j, v in enumerate(row):
            if v in (a,b) and (not j or row[j-1] != v):
                runs.append(j)
        if len(runs) != 2 or [row[j] for j in runs] != [a,b]:
            return None
        l,r = runs
        while l < r and row[l] == a:
            l += 1
        if l == r or out and r-l != len(out[0]):
            return None
        out.append(row[l:r])
    return out or None


def _difference(s):
    parts = s.objects(4, False)
    if len(parts) != 2:
        return None
    a, b = [_crop(s.g, _box(p)) for p in parts]
    if _dims(a) != _dims(b):
        return None
    mask = [[10+int(v != w) for v,w in zip(row,col)] for row,col in zip(a,b)]
    return _trim(_Scene(mask,10))


def _fewest_accents(s):
    pieces = s.objects(4, False)
    if not 2 <= len(pieces) <= 32:
        return None
    base = s.color_roles.get('common')
    if base is None:
        return None
    scores = [sum(s.g[i][j] != base for i,j in p) for p in pieces]
    if scores.count(min(scores)) == 1:
        return _crop(s.g,_box(pieces[scores.index(min(scores))]))


def _divider(g):
    dividers = {row[0] for row in g if len(set(row)) == 1}
    dividers &= {col[0] for col in zip(*g) if len(set(col)) == 1}
    if len(dividers) == 1:
        return dividers.pop()


def _summarize_grid(s, trim, mirror):
    g = _trim(s) if trim else s.g
    if not g:
        return None
    x = _divider(g)
    if x is None:
        return None
    out = _summarize(_Scene(g,s.bg),x)
    if out:
        return [row[::-1] for row in out] if mirror else out


def _trim_panels(s):
    """Discard the ruling and trim the margins of every individual tile."""
    x = _divider(s.g)
    if x is None or x == s.bg:
        return None
    def bands(lines):
        starts = []
        for i, line in enumerate(lines):
            if any(v != x for v in line):
                if not starts or starts[-1][1] < i:
                    starts.append([i, i+1])
                else:
                    starts[-1][1] = i+1
        return starts
    rows, cols = bands(s.g), bands(zip(*s.g))
    if min(len(rows), len(cols)) < 2 or len(rows)*len(cols) > 36:
        return None
    widths = None
    out = []
    for t, b in rows:
        tiles = [_trim(_Scene([line[l:r] for line in s.g[t:b]], s.bg)) for l, r in cols]
        if not all(tiles) or len(set(map(len, tiles))) != 1:
            return None
        new = [len(tile[0]) for tile in tiles]
        if widths is not None and widths != new:
            return None
        widths = new
        out.extend([[v for row in line for v in row] for line in zip(*tiles)])
    return out


def _header_shift(s):
    """A matching pair of border marks defines a new cyclic origin."""
    if min(s.h, s.w) < 4:
        return None
    top, left = s.g[0][1:], [row[0] for row in s.g[1:]]
    a, b = Counter(top), Counter(left)
    if len(a) != 2 or a.keys() != b.keys():
        return None
    marks = [x for x in a if a[x] == b[x] == 1]
    if len(marks) != 1:
        return None
    x, = marks
    dy, dx = left.index(x), top.index(x)
    return [[s.g[1+(i-dy) % (s.h-1)][1+(j-dx) % (s.w-1)]
             for j in range(s.w-1)] for i in range(s.h-1)]


def _header_band(s):
    """Keep a single repeated band and stamp its last row with the heading."""
    lines = [i for i in range(1, s.h) if any(v != s.bg for v in s.g[i])]
    if len(lines) < 2 or lines[0] != 1 or lines[1] == 2:
        return None
    step = lines[1]-1
    if lines != list(range(1, s.h, step)) or any(s.g[i] != s.g[1] for i in lines):
        return None
    return s.g[:step] + [[10 if v != s.bg else v for v in s.g[0]]]


def _on_plate(s):
    g = _trim(s)
    if not g or s.bg in {x for row in g for x in row}:
        return None
    base = s.color_roles.get('common')
    if base is None:
        return None
    rows = [[s.bg if x == base else x for x in row] for row in g if any(x != base for x in row)]
    if not rows:
        return None
    cols = [col for col in _transpose(rows) if any(x != s.bg for x in col)]
    return _compress(_transpose(_compress(cols)))


def _matrix(s, min_side):
    """Quantize an array of solid rectangles by overlap, not fixed coordinates."""
    rects = []
    for p in s.objects(4, True):
        if len(p) < min_side**2:
            continue
        t,l,b,r = _box(p)
        if min(b-t+1,r-l+1) >= min_side and (b-t+1)*(r-l+1) == len(p):
            rects.append((t,l,b,r,s.g[t][l]))
    if not 2 <= len(rects) <= 100:
        return None
    def partition(axis):
        bands = []
        for start, end in sorted((box[axis],box[axis+2]) for box in rects):
            if not bands or start > bands[-1][1]:
                bands.append([start,end])
            else:
                bands[-1][1] = max(end,bands[-1][1])
        return {i:n for n,(a,b) in enumerate(bands) for i in range(a,b+1)}
    rr,cc = partition(0),partition(1)
    h,w = max(rr.values())+1,max(cc.values())+1
    if h*w != len(rects):
        return None
    out = [[s.bg]*w for _ in range(h)]
    for t,l,b,r,x in rects:
        if out[rr[t]][cc[l]] != s.bg:
            return None
        out[rr[t]][cc[l]] = x
    return out


def _fit_layers(layers, h, w, bg):
    """Overlay without collision. A single misplaced layer may slide to a
    uniquely nearest free position. Do not guess among tied translations.
    """
    occupied = [set(layer) for layer in layers]
    n = sum(map(len, layers))
    if n > h*w:
        return None
    if len(set.union(*occupied)) < n:
        best = h+w
        result = None
        for k, layer in enumerate(layers):
            other = set.union(*(o for i,o in enumerate(occupied) if i != k))
            if len(other) != n-len(layer):
                continue
            t,l,b,r = _box(layer)
            for dy in range(-t,h-b):
                for dx in range(-l,w-r):
                    distance = abs(dy)+abs(dx)
                    if distance > best or any((i+dy,j+dx) in other for i,j in layer):
                        continue
                    if distance == best:
                        result = None
                        continue
                    best = distance
                    result = layers[:]
                    result[k] = {(i+dy,j+dx): x for (i,j),x in layer.items()}
        if result is None:
            return None
        layers = result
    out = [[bg]*w for _ in range(h)]
    for layer in layers:
        for (i,j), x in layer.items():
            out[i][j] = x
    return out


def _panorama(s, ny, nx, style):
    panels = _pieces(s,ny,nx)
    if not panels:
        return None
    if ny > 1:
        panels = [_transpose(p) for p in panels]
    h,w = _dims(panels[0])
    if style == 'stack':
        rows = [row for p in reversed(panels) for row in p if any(x != s.bg for x in row)]
        if len(rows) > h:
            return None
        out = [[s.bg]*w for _ in range(h-len(rows))] + rows
    else:
        layers = []
        for index, p in enumerate(panels):
            scene = _Scene(p,s.bg)
            if style == 'rank':
                parts = scene.objects(4,True)
                if len(parts) != len(panels):
                    return None
                centers = [min(j for i,j in q) + max(j for i,j in q) for q in parts]
                if len(set(centers)) != len(centers):
                    return None
                chosen = sorted(zip(centers,parts))[index][1]
            else:
                parts = sorted(scene.objects(4,False),key=len,reverse=True)
                if len(parts) < 2 or len(parts[0]) == len(parts[1]):
                    return None
                chosen = parts[0]
            layers.append({(i,j):p[i][j] for i,j in chosen})
        out = _fit_layers(layers,h,w,s.bg)
    return _transpose(out) if out and ny > 1 else out


def _growth(s, size, ny, nx):
    panels = _pieces(s,ny,nx)
    if not panels:
        return None
    a,b = (Counter(v for row in p for v in row) for p in panels)
    delta = sorted((b[x]-a[x], x) for x in a.keys() & b.keys() if x != s.bg)
    if len(delta) >= 2 and delta[-1][0] > max(0,delta[-2][0]):
        return [[delta[-1][1]]*size[1] for _ in range(size[0])]


def _fill_missing_panel(s):
    panels = _pieces(s,2,2)
    if not panels:
        return None
    freq = [Counter(x for row in p for x in row) for p in panels]
    if not (freq[0] == freq[1] == freq[2]) or len(freq[0]) < 2 or len(freq[3]) != 1:
        return None
    h,w = _dims(panels[0])
    total = {x:4*n//(h*w) for x,n in freq[0].items()}
    if sum(total.values()) != 4:
        return None
    out = []
    for i in range(h):
        row = []
        for j in range(w):
            need = Counter(total)
            need.subtract(p[i][j] for p in panels[:3])
            if min(need.values()) < 0:
                return None
            row.append(next(need.elements()))
        out.append(row)
    return out


def _mirror_cross(s):
    if s.h % 2 != 1 or s.w % 2 != 1:
        return None
    m,n = s.h//2, s.w//2
    color = s.g[m][n]
    if color == s.bg or not all(v == color for v in s.g[m]) or any(row[n] != color for row in s.g):
        return None
    if any(i != m and j != n and (i > m or j > n) for i,j in s.ink):
        return None
    rows = [[color if x != s.bg else s.bg for x in row[:n]] for row in s.g[:m]]
    out = [row+row[::-1] for row in rows]
    return out+out[::-1]


def _exact_cover(s, size):
    """Use every connected piece exactly once, allowing translation only."""
    h,w = size
    if h*w != len(s.ink):
        return None
    parts = sorted(s.objects(4,True),key=len,reverse=True)
    if not 2 <= len(parts) <= 10:
        return None
    choices = []
    for p in parts:
        t,l,b,r = _box(p)
        mask = sum(1 << ((i-t)*w+j-l) for i,j in p)
        possible = [mask << (i*w+j) for i in range(h-b+t) for j in range(w-r+l)]
        if not possible:
            return None
        choices.append((s.g[p[0][0]][p[0][1]],possible))
    solution = None
    budget = 4096
    def place(i, used, layers):
        nonlocal solution,budget
        if i == len(choices):
            if solution is not None and solution != layers:
                return False
            solution = layers
            return True
        color, options = choices[i]
        for mask in options:
            budget -= 1
            if budget < 0:
                return False
            if not mask & used:
                updated = layers.copy()
                updated[color] = updated.get(color,0) | mask
                if not place(i+1,used|mask,updated):
                    return False
        return True
    if not place(0,0,{}) or not solution:
        return None
    return [[next(x for x,mask in solution.items() if mask & (1 << (i*w+j)))
             for j in range(w)] for i in range(h)]


def _panel_extractions(engine, pairs, dims):
    offer = engine.offer
    if all(h == s.h-1 and w == s.w-1 for (s,_),(h,w) in zip(pairs,dims)):
        offer('remove centered cross and reflect quadrant in its ink',5,_mirror_cross)
        if not engine.extra:
            offer('shift cyclically by top and left marker positions',5,_header_shift)
    if all(w == s.w and 2 < h < s.h for (s,_),(h,w) in zip(pairs,dims)):
        offer('fill last row of first repeated band using heading mask',6,_header_band,recolor='marks')
    if all(h < s.h and w < s.w for (s,_),(h,w) in zip(pairs,dims)):
        offer('trim every ruled panel and reassemble',5,_trim_panels)
    if len(set(dims)) == 1:
        size = dims[0]
        if size[0]*size[1] <= 64 and all(len(s.ink) == size[0]*size[1] for s,_ in pairs):
            offer(f'pack every piece by translation to tile {size}',6,partial(_exact_cover,size=size))
        if all(len({x for row in g for x in row})==1 for _,g in pairs):
            for ny,nx in ((1,2),(2,1)):
                offer(f'fill {size} with fastest growing panel color {ny}x{nx}',6,
                      partial(_growth,size=size,ny=ny,nx=nx))
    for n in (2,3,4):
        for ny,nx in ((1,n),(n,1)):
            if all(s.h-ny*h in (0,ny-1) and s.w-nx*w in (0,nx-1)
                   for (s,_),(h,w) in zip(pairs,dims)):
                for style in ('rank','stack','largest'):
                    offer(f'assemble {ny}x{nx} panels by {style}',5, partial(_panorama,ny=ny,nx=nx,style=style))
    if all((h,w)==(s.h//2,s.w//2) for (s,_),(h,w) in zip(pairs,dims)):
        offer('infer missing quadrant with equal color totals per position',5,_fill_missing_panel)
    for trim in (False,True):
        for mirror in (False,True):
            offer(f'summarize grid using shared dividers, trim={trim}, mirror={mirror}',5,
                  partial(_summarize_grid,trim=trim,mirror=mirror))
    offer('extract marks from a solid plate and collapse empty gaps',5,_on_plate)
    offer('crop patch with fewest accents',5,_fewest_accents)
    if all(h*w <= 100 for h,w in dims):
        for side in (2,3):
            offer(f'extract array of solid rectangles, minimum side {side}',5,partial(_matrix,min_side=side))
    if all(len({x for row in g for x in row}) == 2 for _,g in pairs):
        offer('trim difference mask of two corresponding objects',5,_difference,recolor='marks',mask='binary')
    if not engine.extra:
        shared = sorted(set.intersection(*({v for row in s.g for v in row} for s,_ in pairs)))
        for a in shared:
            for b in shared:
                if all(sum(a in row or b in row for row in s.g) == h for (s,_),(h,w) in zip(pairs,dims)):
                    offer(f'extract row intervals between {a} and {b}',5,partial(_between,a=a,b=b))
