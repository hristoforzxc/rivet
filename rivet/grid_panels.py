"""Infer spatial correspondences and overlays from repeated panel structure."""
from collections import Counter, defaultdict
from itertools import permutations

from .grid_layouts import _dims, _reduce
from .grid_search import _transpose


def _routes(pairs):
    """Infer a gather map only from coordinates that vary across examples.

    Indistinguishable sources form one equivalence class. Only use a class
    when all its members agree on the new grid, without any tie breaking.
    """
    if len(pairs) < 3:
        return None
    source, target = pairs[0]
    h, w = _dims(target)
    if not 2 <= h*w <= 100 or source.h*source.w > 100:
        return None
    if any((s.h,s.w) != (source.h,source.w) or _dims(out) != (h,w) for s,out in pairs):
        return None
    signatures = defaultdict(list)
    for r in range(source.h):
        for c in range(source.w):
            stamp = tuple(s.g[r][c] for s,_ in pairs)
            if len(set(stamp)) > 1:
                signatures[stamp].append((r,c))
    routes = []
    for r in range(h):
        for c in range(w):
            stamp = tuple(out[r][c] for _,out in pairs)
            if stamp not in signatures:
                return None
            routes.append(tuple(signatures[stamp]))
    if len(set(routes)) < 2:
        return None

    def gather(s):
        if (s.h,s.w) != (source.h,source.w):
            return None
        values = []
        for positions in routes:
            colors = {s.g[r][c] for r,c in positions}
            if len(colors) != 1:
                return None
            values.append(colors.pop())
        return [values[i:i+w] for i in range(0,len(values),w)]
    return gather


def _stripes(s):
    """Recover ordered stripes along the axis with the fewest exceptions."""
    candidates = []
    for columns, bands in ((False, s.g), (True, zip(*s.g))):
        errors = 0
        colors = []
        for band in bands:
            best = Counter(band).most_common(2)
            if len(best) > 1 and best[0][1] == best[1][1]:
                break
            color, count = best[0]
            errors += len(band) - count
            if not colors or colors[-1] != color:
                colors.append(color)
        else:
            if len(colors) > 1:
                candidates.append((errors, [colors] if columns else [[x] for x in colors]))
    if candidates and (len(candidates) == 1 or candidates[0][0] != candidates[1][0]):
        return min(candidates, key=lambda t:t[0])[1]


def _ordered_bands(s):
    # A ragged boundary can cause ties along the transition. Orthogonal
    # scanlines still visit the same colors in the same order.
    possible = []
    for rows, lines in ((True,zip(*s.g)), (False,s.g)):
        orders = [[x for i,x in enumerate(line) if not i or x != line[i-1]] for line in lines]
        longest = max(orders,key=len)
        if len(longest) < 2 or len(set(longest)) != len(longest):
            continue
        if all([x for x in longest if x in order] == order for order in orders):
            possible.append([[x] for x in longest] if rows else [longest])
    if len(possible) == 1:
        return possible[0]


def _layer_order(s):
    """Full straight strokes. Occluded cells give a partial order on the inks."""
    if not 2 <= len(s.colors) <= 9:
        return None
    above = {}
    for color,pts in s.colors.items():
        if len(pts) < 2:
            return None
        r,c = pts[0]
        axes = [(dy,dx) for dy,dx in ((1,0),(0,1),(1,1),(1,-1))
                if all((y-r)*dx == (x-c)*dy for y,x in pts)]
        if len(axes) != 1:
            return None
        dy,dx = axes[0]
        while s.inside(r-dy,c-dx):
            r,c = r-dy,c-dx
        values = set()
        while s.inside(r,c):
            values.add(s.g[r][c])
            r,c = r+dy,c+dx
        if s.bg in values:
            return None
        above[color] = values-{color}
    layers = []
    while above:
        options = [x for x,upper in above.items() if not upper]
        if len(options) != 1:
            return None
        color = options[0]
        del above[color]
        layers.append(color)
        for upper in above.values():
            upper.discard(color)
    return [layers[::-1]]


def _corners(s,h,w):
    if 2*h-1>s.h or 2*w-1>s.w:
        return None
    result = []
    for r in range(h):
        line = []
        for c in range(w):
            inks = {s.g[y][x] for y in (r,s.h-h+r) for x in (c,s.w-w+c)}-{s.bg}
            if len(inks) > 1:
                return None
            line.append(inks.pop() if inks else s.bg)
        result.append(line)
    return result


def _quadrants(s, pad):
    h,w = s.h-2*pad,s.w-2*pad
    if min(h,w)<2 or h%2 or w%2:
        return None
    return [[s.g[-1 if r>=h//2 else 0][-1 if c>=w//2 else 0]
             if s.g[r+pad][c+pad] != s.bg else s.bg for c in range(w)] for r in range(h)]


def _pieces(s, ny, nx):
    h, dy = divmod(s.h, ny)
    w, dx = divmod(s.w, nx)
    if not h or not w or dy not in (0, ny-1) or dx not in (0, nx-1):
        return None
    sy, sx = h + bool(dy), w + bool(dx)
    return [[row[c:c+w] for row in s.g[r:r+h]] for r in range(0,s.h,sy) for c in range(0,s.w,sx)]


def _select(parts, bg, metric, choose):
    if not parts:
        return None
    if metric == 'frequency':
        keys = [tuple(map(bytes, p)) for p in parts]
        freq = Counter(keys)
        scores = [freq[k] for k in keys]
    elif metric == 'palette':
        scores = [len({v for row in p for v in row}) for p in parts]
    else:
        scores = [sum(x != bg for row in p for x in row) for p in parts]
    target = choose(scores)
    if scores.count(target) == 1:
        return parts[scores.index(target)]


def _overlay(parts, bg, order, *, flip=None, vertical=False, require_clear=False):
    if not parts:
        return None
    def orient(i):
        p = parts[i]
        if flip != i:
            return p
        return p[::-1] if vertical else [row[::-1] for row in p]
    out = [row[:] for row in orient(order[0])]
    for i in order[1:]:
        layer = orient(i)
        if require_clear and any(x != bg and y != bg for a,b in zip(out,layer) for x,y in zip(a,b)):
            continue
        for a,b in zip(out,layer):
            for c,y in enumerate(b):
                if a[c] == bg:
                    a[c] = y
    return out


def _panel_rules(engine, pairs, ny, nx):
    # Split each scene once. The first call for a query comes only after the
    # rule has passed every example in engine.offer.
    cache = {}
    def panels(s):
        if s not in cache:
            cache[s] = _pieces(s, ny, nx)
        return cache[s]
    label = f'{ny}x{nx} panels'
    n = ny*nx
    for metric in (('frequency','palette','area') if ny > 1 and nx > 1 else ('frequency',)):
        for choose in (min,max):
            engine.offer(f'select {choose.__name__} {metric} in {label}', 4,
                         lambda s: _select(panels(s), s.bg, metric, choose))
    if n == 2:
        for order in ((0,1),(1,0)):
            engine.offer(f'overlay {label} if disjoint, keep {order[0]} otherwise', 5,
                         lambda s: _overlay(panels(s),s.bg,order,require_clear=True))
            for mirror in (0,1):
                engine.offer(f'fold {label}, mirror {mirror}, keep {order[0]} on top', 4,
                             lambda s: _overlay(panels(s),s.bg,order,flip=mirror,vertical=ny>1))
        return
    if n > 4:
        return
    # Only enumerate priority orders when each target cell can be copied
    # from a foreground layer, or all the corresponding cells are empty.
    for s,out in pairs:
        engine.tick()
        views = panels(s)
        for r, row in enumerate(out):
            for c, color in enumerate(row):
                visible = {p[r][c] for p in views} - {s.bg}
                if color not in (visible or {s.bg}):
                    return
    for order in permutations(range(n)):
        if (ny == 1 or nx == 1) and order in (tuple(range(n)), tuple(reversed(range(n)))):
            continue  # already covered by the straight panel union rules
        engine.offer(f'overlay {label} with priority {order}', 5,
                     lambda s: _overlay(panels(s), s.bg, order))


def infer_panels(engine, same):
    pairs = list(zip(engine.scenes,engine.answers))
    if not engine.groups and not engine.extra:
        route = _routes(pairs)
        if route:
            engine.offer('gather cells by consistent coordinate correspondence', 9, route)
    if same:
        return
    dims = [_dims(out) for _,out in pairs]
    if not engine.extra and all(1 in size for size in dims):
        engine.offer('extract ordered stripe colors along best axis', 4, _stripes)
        engine.offer('extract consistent stripe order on parallel scanlines', 3, _ordered_bands)
    if all(h == 1 and w == len(s.colors) for (s,_),(h,w) in zip(pairs,dims)):
        engine.offer('order intersecting strokes from back to front',3,_layer_order)
    if any(h > s.h or w > s.w for (s,_),(h,w) in zip(pairs,dims)):
        return
    if len(set(dims)) == 1 and min(dims[0]) > 1:
        h,w = dims[0]
        if h*w<=100 and all(s.h>=2*h-1 and s.w>=2*w-1 for s,_ in pairs):
            engine.offer(f'overlay {h}x{w} corners without mirroring',4,lambda s:_corners(s,h,w))
    for pad in (1,2):
        if all(h==s.h-2*pad and w==s.w-2*pad for (h,w),(s,_) in zip(dims,pairs)):
            engine.offer(f'paint inner quadrants with nearest corner, margin {pad}',4,
                         lambda s:_quadrants(s,pad))
    if len(set(dims)) == 1 and all(s.h % h == s.w % w == 0 for (s,_),(h,w) in zip(pairs,dims)):
        h,w = dims[0]
        if len({(s.h,s.w) for s,_ in pairs}) > 1:
            for mode in ('ink','dominant','rarest'):
                def reduce(s):
                    if s.h % h or s.w % w:
                        return None
                    return _reduce(s,ny=s.h//h,nx=s.w//w,mode=mode)
                engine.offer(f'pool {mode} colors into {h}x{w} equal blocks', 4, reduce, recolor=True)
    for ny,nx in ((1,2),(2,1),(1,3),(3,1),(1,4),(4,1),(2,2),(3,3)):
        if all(s.h-ny*h in (0,ny-1) and s.w-nx*w in (0,nx-1)
               for (s,_),(h,w) in zip(pairs,dims)):
            _panel_rules(engine,pairs,ny,nx)
