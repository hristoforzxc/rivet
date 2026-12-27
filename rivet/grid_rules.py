"""Inductive grid rules for shapes, periodic signals and incomplete patterns.

Only labeled examples supply parameters. All rules return a whole grid or
abstain. The caller must check every rule on *every* training example.
"""
from collections import Counter
from functools import partial
from itertools import chain


_NEIGHBORS = ((-1, 0), (0, -1), (1, 0), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1))


def _colors(g):
    return Counter(chain.from_iterable(g))


def _cells(g):
    return ((r, c) for r, row in enumerate(g) for c in range(len(row)))


def _bounds(coords):
    rows, cols = zip(*coords)
    return min(rows), min(cols), max(rows)+1, max(cols)+1


def _parts(points, degree=4):
    pending = set(points)
    while pending:
        group = [pending.pop()]
        for r, c in group:
            for dr, dc in _NEIGHBORS[:degree]:
                pos = r+dr, c+dc
                if pos in pending:
                    pending.remove(pos)
                    group.append(pos)
        yield group


def _marker(g, color):
    marked = [(r, c) for r, c in _cells(g) if g[r][c] == color]
    if marked:
        a, b, u, v = _bounds(marked)
        if (u-a)*(v-b) == len(marked):
            return a, b, u, v


def _periodic_infill(g, *, color, crop):
    """Infer a rectangular tile from visible cells, never guess a hidden phase."""
    h, w = len(g), len(g[0])
    holes = [(r, c) for r, c in _cells(g) if g[r][c] == color]
    if not holes or (crop and not _marker(g, color)):
        return None

    def periods(lines):
        n = len(lines)
        # At least two repeats on every claimed periodic axis. Keeping the
        # whole other axis also permits stripes whose rows are independent.
        for step in range(1, n // 2 + 1):
            if all(x == y or color in (x, y) for a, b in zip(lines, lines[step:])
                   for x, y in zip(a, b)):
                yield step
        yield n

    sizes = sorted((a * b, a, b) for a in periods(g) for b in periods(list(zip(*g)))
                   if a * b <= h * w - len(holes))
    visible = [(r, c, g[r][c]) for r, c in _cells(g) if g[r][c] != color]
    best = area = None
    for size, dy, dx in sizes:
        if area is not None and size > area:
            break
        tile = {}
        if any(tile.setdefault((r % dy, c % dx), x) != x for r, c, x in visible):
            continue
        if len(tile) != size:
            continue
        values = [tile[r % dy, c % dx] for r, c in holes]
        if best is not None and values != best:
            return None
        best, area = values, size
    if best is None:
        return None
    if crop:
        top, left, bottom, right = _bounds(holes)
        return [best[i:i + right - left] for i in range(0, len(best), right - left)]
    out = [row[:] for row in g]
    for (r, c), value in zip(holes, best):
        out[r][c] = value
    return out


def _block_mirrors(g, color, axes, missing):
    """Fold both axes, then check transpose symmetry between off-diagonal tiles.

    A crop may have removed the only direct mirror of a cell. A second
    symmetry can supply it only if it is backed by visible, varied pairs.
    Never infer values inside unconstrained diagonal tiles.
    """
    if len(axes) != 2:
        return None

    def fold(n, axis):
        return [min(i, axis - i) + max(0, n - 1 - axis) for i in range(n)]

    rows = fold(len(g), axes[0])
    cols = fold(len(g[0]), axes[1])
    size = max(rows) + 1
    if size != max(cols) + 1:
        return None
    cells = {(rows[r], cols[c]): g[r][c] for r, c in _cells(g) if g[r][c] != color}
    needs = [(rows[r], cols[c]) for r, c in missing]
    if any((c, r) not in cells for r, c in needs):
        return None
    for width in range(1, size // 2 + 1):
        if size % width or any(r // width == c // width for r, c in needs):
            continue
        pairs = [(x, cells[c, r]) for (r, c), x in cells.items()
                 if r // width > c // width and (c, r) in cells]
        if (len(pairs) >= max(4, size * (size - width) // 4)
                and len(set(pairs)) > 1 and all(a == b for a, b in pairs)):
            return {pos: cells[c, r] for pos, (r, c) in zip(missing, needs)}
    return None


def _restore(g, *, color, crop):
    """Find axes from visible evidence, including axes offset from the image center."""
    box = _marker(g, color)
    if not box:
        return None
    top, left, bottom, right = box
    h, w = len(g), len(g[0])
    holes = [(r,c) for r in range(top,bottom) for c in range(left,right)]
    # Symmetry may be local to the overlap (a cropped periodic image). No
    # fixed axis, grid size, color or local alignment is assumed here.
    def index(r, c):
        return r*w+c
    parent = list(range(h*w))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def link(a,b):
        parent[find(a)] = find(b)
    reflections = []
    for vertical in (True, False):
        lines = g if vertical else list(zip(*g))
        n = len(lines)
        # Prefer coverage. Count only distinct non-occluded pairs.
        axes = sorted(range(1,2*n-2),key=lambda k:abs(k-n+1))
        for axis in axes:
            pairs = [(i,axis-i) for i in range(max(0,axis-n+1),(axis+1)//2)]
            if 4*len(pairs) < n:
                break
            visible = 0
            for a, b in pairs:
                x, y = lines[a], lines[b]
                if any(p != q and color not in (p,q) for p,q in zip(x,y)):
                    break
                visible += sum(color not in (p,q) for p,q in zip(x,y))
            else:
                if visible < max(1, h*w//10):
                    continue
                reflections.append(axis)
                for a,b in pairs:
                    for j in range(len(lines[0])):
                        if vertical:
                            link(index(a,j),index(b,j))
                        else:
                            link(index(j,a),index(j,b))
                break
    if not reflections:
        return None
    known = {}
    for r,c in _cells(g):
        x = g[r][c]
        if x != color and known.setdefault(find(index(r,c)),x) != x:
            return None
    missing = [(r,c) for r,c in holes if find(index(r,c)) not in known]
    fallback = _block_mirrors(g, color, reflections, missing) if missing else {}
    if fallback is None:
        return None
    out = [row[:] for row in g]
    for r,c in holes:
        out[r][c] = fallback[r,c] if (r,c) in fallback else known[find(index(r,c))]
    return [row[left:right] for row in out[top:bottom]] if crop else out


def _layers(g, *, degree, separator):
    """Propagate sparse color cues by distance to the boundary of each region."""
    colors = _colors(g).most_common()
    bg = colors[0][0]
    if separator == 'second':
        if len(colors) < 2:
            return None
        wall = colors[1][0]
    else:
        wall = separator
    out = [row[:] for row in g]
    for region in _parts((r,c) for r,c in _cells(g) if g[r][c] != wall):
        seeds = [(r,c) for r,c in region if g[r][c] != bg]
        if not seeds:
            continue
        points = set(region)
        offsets = _NEIGHBORS[:degree]
        queue = [(r,c) for r,c in region if any((r+dr,c+dc) not in points for dr,dc in offsets)]
        depths = dict.fromkeys(queue,0)
        for r,c in queue:
            for dr, dc in offsets:
                p = r+dr, c+dc
                if p in points and p not in depths:
                    depths[p] = depths[r,c]+1
                    queue.append(p)
        pattern = {}
        for r,c in seeds:
            if pattern.setdefault(depths[r,c],g[r][c]) != g[r][c]:
                return None
        period = max(pattern)+1
        for r,c in region:
            out[r][c] = pattern.get(depths[r,c] % period,bg)
    return out


def _series(g, *, endpoint):
    """Continue edge-anchored arithmetic progressions. A marker can stop a line."""
    bg = _colors(g).most_common(1)[0][0]
    def transpose(rows):
        return [list(x) for x in zip(*rows)]
    opts = []
    for vertical in (False,True):
        lines = transpose(g) if vertical else g
        for reverse in (False,True):
            out = []
            chains = 0
            for source in lines:
                row = source[::-1] if reverse else source[:]
                ink = [i for i,x in enumerate(row) if x != bg]
                if not ink:
                    out.append(row)
                    continue
                if len(ink) < 2 or ink[0] or row[0] != row[ink[1]]:
                    break
                chains += 1
                step = ink[1]
                end, color = len(row),row[0]
                if len(ink)>2:
                    mark = ink[-1]
                    if endpoint == 'always' or (endpoint == 'aligned' and mark % step == 0):
                        end, color = mark+1,row[mark]
                for j in range(0,end,step):
                    row[j] = color
                out.append(row[::-1] if reverse else row)
            else:
                if chains:
                    opts.append((chains,transpose(out) if vertical else out))
    return max(opts,key=lambda v:v[0])[1] if opts else None


def _tile_repair(g, *, wall, axis):
    """Fit short repeating stripes by Hamming loss in rectangular framed areas."""
    if wall == 'detected':
        # A frame is a geometric role. Its color may change with the image.
        # Prefer the fewest changed cells among actual repairs. Nested frames
        # can also look periodic if their own edges are counted as noise.
        best = loss = None
        ambiguous = False
        for color in _colors(g):
            candidate = _tile_repair(g, wall=color, axis=axis)
            if candidate is None:
                continue
            errors = sum(a != b for x, y in zip(g, candidate) for a, b in zip(x, y))
            if loss is None or errors and (not loss or errors < loss):
                best, loss, ambiguous = candidate, errors, False
            elif loss == errors and candidate != best:
                ambiguous = True
        return None if ambiguous else best
    h,w = len(g),len(g[0])
    out = [row[:] for row in g]
    matched = False
    for part in _parts((r,c) for r,c in _cells(g) if g[r][c] != wall):
        top,left,bottom,right = _bounds(part)
        if wall is not None and (top==0 or left==0 or bottom==h or right==w):
            continue
        if len(part) != (bottom-top)*(right-left):
            continue
        patch = [row[left:right] for row in g[top:bottom]]
        if axis == 'vertical' or (axis=='longest' and len(patch)>len(patch[0])):
            patch = list(zip(*patch))
            transposed = True
        else:
            transposed = False
        n = len(patch[0])
        if n < 4:
            continue
        def propose(period):
            tile = [[Counter(row[j::period]).most_common(1)[0][0] for j in range(period)] for row in patch]
            prediction = [[row[j % period] for j in range(n)] for row in tile]
            errors = sum(x != y for a,b in zip(patch,prediction) for x,y in zip(a,b))
            return errors,period,prediction
        loss,period,corrected = min(propose(p) for p in range(1,n//2+1))
        if loss > max(1,len(part)//4):
            continue
        matched = True
        if transposed:
            corrected = zip(*corrected)
        for i,row in enumerate(corrected,top):
            out[i][left:right] = row
    return out if matched else None


def _stamp(g, *, offsets, old, new, policy):
    """Recognize a shape as a subset, including instances attached to other ink."""
    h, w = len(g),len(g[0])
    dh = max(r for r,c in offsets)
    dw = max(c for r,c in offsets)
    out = [row[:] for row in g]
    for r in range(h-dh):
        for c in range(w-dw):
            if not all(g[r+i][c+j] == old for i,j in offsets):
                continue
            if policy == 'disjoint' and any(out[r+i][c+j] != old for i,j in offsets):
                continue
            for i,j in offsets:
                out[r+i][c+j] = new
    return out


def _overlapping_windows(anchors, height, width):
    """Connect two minimum windows exactly when they share at least one cell."""
    if height == width == 2:
        yield from _parts(anchors, degree=8)
        return
    pending = set(anchors)
    while pending:
        group = [pending.pop()]
        for row, col in group:
            linked = [p for p in pending if abs(row - p[0]) < height and abs(col - p[1]) < width]
            pending.difference_update(linked)
            group.extend(linked)
        yield group


def _largest_windows(g, *, old, new, height, width):
    """Extend overlapping windows into a unique largest solid rectangle per cluster."""
    h, w = len(g), len(g[0])
    # Rightward run lengths give the widest rectangle for any left edge and
    # row interval. A narrower rectangle in the same interval cannot win.
    runs = [[0] * (w + 1) for _ in range(h)]
    for r, row in enumerate(g):
        for c in range(w - 1, -1, -1):
            if row[c] == old:
                runs[r][c] = 1 + runs[r][c + 1]
    candidates = {}
    for top in range(h - height + 1):
        for left in range(w - width + 1):
            span = w - left
            for row in range(top, h):
                span = min(span, runs[row][left])
                if span < width:
                    break
                depth = row - top + 1
                if depth >= height:
                    candidates.setdefault((top, left), []).append((depth * span, depth, span))
    out = [row[:] for row in g]
    for group in _overlapping_windows(candidates, height, width):
        best = 0
        for top, left in group:
            for area, depth, span in candidates[top, left]:
                if area > best:
                    best, choice = area, (top, left, depth, span)
                elif area == best:
                    choice = None
        if choice is None:
            return None  # Tied alternatives must not depend on the scan order.
        top, left, depth, span = choice
        for r in range(top, top + depth):
            out[r][left:left + span] = [new] * span
    return out


def _motifs(train):
    changes = set()
    patterns = set()
    boxes = []
    solid, multiple = True, False
    for pair in train:
        a,b = pair['input'],pair['output']
        diffs = [(r,c) for r,c in _cells(a) if a[r][c] != b[r][c]]
        changes.update((a[r][c],b[r][c]) for r,c in diffs)
        if len(changes)>1:
            return
        before = len(boxes)
        for component in _parts(diffs):
            top,left,bottom,right = _bounds(component)
            depth, span = bottom - top, right - left
            solid &= min(depth, span) >= 2 and len(component) == depth * span
            boxes.append((depth, span))
            if 2 <= len(component) <= 64:
                patterns.add(tuple(sorted((r-top,c-left) for r,c in component)))
        multiple |= len(boxes) - before > 1
    if len(changes)!=1:
        return
    (old,new), = changes
    for points in sorted(patterns,key=lambda x:(len(x),x))[:6]:
        for policy in ('all','disjoint'):
            label = f'recolor {policy} matches of a {len(points)}-cell motif from {old} to {new}'
            yield label,partial(_stamp,offsets=points,old=old,new=new,policy=policy)
    # One winner per grid does not justify per-cluster selection. Square-only
    # examples cannot distinguish free rectangles from square packing.
    if solid and multiple and len(train) >= 2 and any(h != w for h, w in boxes):
        height, width = map(min, zip(*boxes))
        if (height, width) in boxes:
            # Offer the stronger restriction only if a complete window was
            # deliberately left partly unpainted in a labeled example.
            offsets = [(r, c) for r in range(height) for c in range(width)]
            paint = partial(_stamp, offsets=offsets, old=old, new=new, policy='all')
            if any(paint(p['input']) != p['output'] for p in train):
                label = f'largest solid rectangles per cluster, minimum {height}x{width}, {old} to {new}'
                yield label, partial(_largest_windows, old=old, new=new, height=height, width=width)


def _rays(g, *, recolor):
    """Trace diagonal rays from bent three-cell emitters, reflecting at solid pixels."""
    h,w = len(g), len(g[0])
    bg = _colors(g).most_common(1)[0][0]
    out = [row[:] for row in g]
    starts = []
    for color in _colors(g):
        if color == bg:
            continue
        for obj in _parts((r,c) for r,c in _cells(g) if g[r][c] == color):
            if len(obj)!=3:
                continue
            top,left,bottom,right = _bounds(obj)
            if bottom-top!=2 or right-left!=2:
                continue
            # The bend touches its two arms orthogonally. Continue along the
            # outer angle bisector, away from the missing corner.
            (rr,cc), = ((r,c) for r in range(top,bottom) for c in range(left,right) if (r,c) not in obj)
            r,c = top+bottom-1-rr, left+right-1-cc
            starts.append((r,c,r-rr,c-cc,color))
    if not starts or len(starts)>32:
        return None
    for r,c,dr,dc,color in sorted(starts):
        seen = set()
        while 0<=r+dr<h and 0<=c+dc<w:
            r,c = r+dr,c+dc
            if (r,c,dr,dc) in seen or g[r][c]!=bg:
                break
            seen.add((r,c,dr,dc))
            if len(seen)>4*max(h,w):
                return None
            hit_y = g[r+dr][c] if 0<=r+dr<h else bg
            hit_x = g[r][c+dc] if 0<=c+dc<w else bg
            if hit_y!=bg:
                dr = -dr
                if recolor:
                    color = hit_y
            if hit_x!=bg:
                dc = -dc
                if recolor:
                    color = hit_x
            if out[r][c] not in (bg,color):
                return None
            out[r][c] = color
    return out


def _commands(g):
    """Split two adjacent panels into a list of symbols and a marked canvas."""
    bg = _colors(g).most_common(1)[0][0]
    for vertical in (True,False):
        rows = g if vertical else [list(row) for row in zip(*g)]
        bars = [c for c,col in enumerate(zip(*rows)) if col[0]!=bg and len(set(col))==1]
        if len(bars)!=1 or bars[0] in (0,len(rows[0])-1):
            continue
        a,b = [row[:bars[0]] for row in rows], [row[bars[0]+1:] for row in rows]
        if not vertical:
            a,b = ([list(row) for row in zip(*part)] for part in (a,b))
        for program,canvas in ((a,b),(b,a)):
            points = [(r,c) for r,c in _cells(canvas) if canvas[r][c]!=bg]
            if len(points)!=1:
                continue
            components = list(_parts(((r,c) for r,c in _cells(program) if program[r][c]!=bg),8))
            if not 2 <= len(components) <= 32:
                continue
            instructions = []
            for obj in components:
                top,left,_,_ = _bounds(obj)
                colors = {program[r][c] for r,c in obj}
                if len(colors)!=1:
                    break
                instructions.append((top,left,colors.pop()))
            else:
                return bg,canvas,points[0],instructions


def _order(commands, mode):
    first,second,flip = mode
    return [a[2] for a in sorted(commands, key=lambda item: (first*item[flip],second*item[1-flip]))]


def _stroke(g, *, codebook, order):
    program = _commands(g)
    if not program:
        return None
    bg,out,(r,c),icons = program
    for color in _order(icons,order):
        if color not in codebook:
            return None
        for dr,dc in codebook[color]:
            r,c = r+dr,c+dc
            if not (0<=r<len(out) and 0<=c<len(out[0])) or out[r][c]!=bg:
                return None
            out[r][c] = color
    return out


def _draw_rules(train):
    """Learn a consistent displacement and run length per symbol, with a bounded search."""
    lengths,examples = {},[]
    for pair in train:
        item = _commands(pair['input'])
        if not item:
            return
        bg,blank,origin,icons = item
        target = pair['output']
        if len(blank)!=len(target) or len(blank[0])!=len(target[0]):
            return
        r,c = origin
        if blank[r][c]!=target[r][c]:
            return
        ink = _colors(target)
        ink.subtract(_colors(blank))
        ink.pop(bg,None)
        totals = Counter(i[2] for i in icons)
        if set(+ink)!=set(totals):
            return
        for color,count in totals.items():
            n, rem = divmod(ink[color],count)
            if rem or not 1<=n<=30 or lengths.setdefault(color,n)!=n:
                return
        examples.append((origin,icons,target))
    for flip in (0,1):
        for first,second in ((1,1),(-1,1),(1,-1),(-1,-1)):
            order = first,second,flip
            states = [{}]
            budget = 4096
            for origin,icons,target in examples:
                pending = [(origin,{origin},book) for book in states]
                for color in _order(icons,order):
                    n = lengths[color]
                    options = [(lead,)+(step,)*(n-1) for lead in _NEIGHBORS[:4]
                               for step in (_NEIGHBORS[:4] if n>1 else [lead])]
                    following = []
                    for start,visited,book in pending:
                        for move in ([book[color]] if color in book else options):
                            budget -= 1
                            if budget < 0:
                                break
                            r,c = start
                            path = set()
                            for dr,dc in move:
                                r,c = r+dr,c+dc
                                if (not 0<=r<len(target) or not 0<=c<len(target[0]) or target[r][c]!=color
                                        or (r,c) in visited or (r,c) in path):
                                    break
                                path.add((r,c))
                            else:
                                following.append(((r,c),visited|path,{**book,color:move}))
                        if budget<0 or len(following)>48:
                            following = []
                            break
                    pending = following
                    if not pending:
                        break
                states = [book for _,_,book in pending]
                if not states:
                    break
            for book in states:
                order_name = 'column' if flip else 'row'
                label = f'draw learned strokes in {order_name} order ({first:+d},{second:+d}) from canvas seed'
                yield label,partial(_stroke,codebook=book,order=order)


def _pack_contours(g):
    """Slide detached pieces into complete, flat-ended stacks on a spanning band."""
    bg = _colors(g).most_common(1)[0][0]
    h, w = len(g), len(g[0])
    parts = list(_parts({(r, c) for r, row in enumerate(g) for c, v in enumerate(row) if v != bg}))
    bands = [i for i, p in enumerate(parts) if (b := _bounds(p))[2] - b[0] == h or b[3] - b[1] == w]
    if len(bands) != 1 or len(parts) < 2:
        return None
    band = parts.pop(bands[0])
    top, left, bottom, right = _bounds(band)
    if bottom - top == h and right - left == w:
        return None
    vertical = bottom - top == h
    if vertical:
        g = list(zip(*g))
        h, w = w, h
        band = [(c, r) for r, c in band]
        parts = [[(c, r) for r, c in p] for p in parts]

    # Exclusive lower boundaries allow matching two profiles by translation.
    profiles = []
    for p in parts + [band]:
        top, left, bottom, right = _bounds(p)
        upper, lower = [bottom] * (right - left), [top] * (right - left)
        for r, c in p:
            upper[c - left] = min(upper[c - left], r)
            lower[c - left] = max(lower[c - left], r + 1)
        if sum(lower) - sum(upper) != len(p):
            return None
        profiles.append((upper, lower, left, top, bottom))
    base = profiles.pop()

    def shape(edge):
        return tuple(r - edge[0] for r in edge)

    options = [[] for _ in parts]
    budget = 4096
    for side in (0, 1):
        fits = {}
        for i, profile in enumerate(profiles):
            key = shape(profile[1 - side])
            if any(key):
                fits.setdefault(key, []).append(i)

        def grow(edge, col, used, stack):
            nonlocal budget
            for i in fits.get(shape(edge), ()):
                budget -= 1
                if budget < 0:
                    return False
                if used & (1 << i):
                    continue
                profile = profiles[i]
                dr = edge[0] - profile[1 - side][0]
                if profile[3] + dr < 0 or profile[4] + dr > h:
                    continue
                mask = used | (1 << i)
                chain = stack + [(i, dr, col - profile[2])]
                outer = [r + dr for r in profile[side]]
                if min(outer) == max(outer):
                    # Stacks on the same side cannot share any columns.
                    span = ((1 << len(edge)) - 1) << (side * w + col)
                    for j, _, _ in chain:
                        options[j].append((mask, span, chain))
                elif not grow(outer, col, mask, chain):
                    return False
            return True

        for width in {len(key) for key in fits}:
            for col in range(w - width + 1):
                if not grow(base[side][col:col + width], col, 0, []):
                    return None

    solution = None
    order = sorted(range(len(parts)), key=lambda i: len(options[i]))

    def cover(remaining, occupied, moves):
        nonlocal solution, budget
        if not remaining:
            out = [[bg] * w for _ in range(h)]
            for r, c in band:
                out[r][c] = g[r][c]
            for i, dr, dc in moves:
                for r, c in parts[i]:
                    out[r + dr][c + dc] = g[r][c]
            if solution is not None and solution != out:
                return False
            solution = out
            return True
        i = next(i for i in order if remaining & (1 << i))
        for mask, span, stack in options[i]:
            budget -= 1
            if budget < 0:
                return False
            if mask & remaining == mask and not span & occupied:
                if not cover(remaining ^ mask, occupied | span, moves + stack):
                    return False
        return True

    if not cover((1 << len(parts)) - 1, 0, []) or solution is None:
        return None
    return [list(row) for row in zip(*solution)] if vertical else solution


def rules(train):
    """Yield parameters derived solely from labeled data. Never inspect task names."""
    inputs = [p['input'] for p in train]
    shared = sorted(set.intersection(*(set(_colors(g)) for g in inputs)))
    same = all((len(a),len(a[0])) == (len(b),len(b[0]))
               for a,b in ((p['input'],p['output']) for p in train))
    if same:
        changed = {x for p in train for a, b in zip(p['input'], p['output'])
                   for x, y in zip(a, b) if x != y}
        if len(changed) == 1 and changed <= set(shared):
            mask, = changed
            yield f'infill color {mask} from a periodic tile', partial(_periodic_infill, color=mask, crop=False)
    for color in shared:
        boxes = [_marker(g,color) for g in inputs]
        if not all(boxes):
            continue
        if not same and not all((u-a,v-b)==(len(p['output']),len(p['output'][0]))
                                for (a,b,u,v),p in zip(boxes,train)):
            continue
        yield (f'restore solid color {color} mask by reflection' + (' and crop' if not same else ''),
               partial(_restore,color=color,crop=not same))
        if not same:
            yield f'crop color {color} mask from a periodic tile', partial(_periodic_infill, color=color, crop=True)
    if not same:
        yield from _draw_rules(train)
        return
    yield 'pack matching contours into flat stacks along a spanning band', _pack_contours
    yield from _motifs(train)
    for recolor in (True,False):
        yield ('reflect diagonal rays from elbows, adopt wall color='+str(recolor),partial(_rays,recolor=recolor))
    for ending in ('aligned','always','never'):
        yield f'extend equally spaced edge marks, stop={ending}',partial(_series,endpoint=ending)
    for sep in ('second',None,*shared):
        for degree in (4,8):
            yield (f'cycle boundary colors by {degree}-neighbor depth, wall={sep}',
                   partial(_layers,degree=degree,separator=sep))
    yield ('repair repeating stripes within detected frames along their longest axes',
           partial(_tile_repair, wall='detected', axis='longest'))
    for wall in (None,*shared):
        for axis in ('longest','horizontal','vertical'):
            yield (f'repair repeating stripes along {axis} axis, frame={wall}',
                   partial(_tile_repair,wall=wall,axis=axis))
