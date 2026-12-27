"""Extrapolate strokes and find paths without changing the observed obstacles."""
from collections import deque
from itertools import groupby, product
from math import gcd

from .grid_search import _STEPS, _box, _GEOMETRY


def _shortest(s, key, degree, unique):
    """One shortest path if forced, or the union of all shortest paths."""
    if len(s.colors.get(key, ())) != 2:
        return None
    start, goal = s.colors[key]
    parents = {start: []}
    distance = {start: 0}
    queue = [start]
    for p in queue:
        if p == goal:
            break
        for dr, dc in _STEPS[:degree]:
            y, x = q = (p[0]+dr, p[1]+dc)
            if q != goal and (not s.inside(y, x) or s.g[y][x] != s.bg):
                continue
            if q not in parents:
                parents[q] = []
                distance[q] = distance[p] + 1
                queue.append(q)
            if distance[q] == distance[p] + 1:
                parents[q].append(p)
    if goal not in parents:
        return None
    out, reached = s.canvas(), {goal}
    for p in reversed(queue):
        if p not in reached:
            continue
        if unique and len(parents[p]) > 1:
            return None
        reached.update(parents[p])
        if p not in (start, goal):
            out[p[0]][p[1]] = 10
    return out


def _beam(s, color, heading, turns):
    # A state is a point and an incoming direction. Merged or cyclic beams
    # cannot consume more than four states per cell. Only original ink blocks.
    pts = s.colors.get(color)
    if not pts or len(pts) != 1:
        return None
    y, x = pts[0]
    dr, dc = _STEPS[heading]
    if s.inside(y-dr, x-dc):
        return None
    active = deque([(y, x, heading)])
    seen = set()
    out = s.canvas()
    while active:
        state = active.popleft()
        if state in seen:
            continue
        seen.add(state)
        r, c, idx = state
        dr, dc = _STEPS[idx]
        a, b = r+dr, c+dc
        if not s.inside(a, b):
            continue
        obstacle = s.g[a][b]
        if obstacle == s.bg:
            out[a][b] = color
            active.append((a, b, idx))
        elif obstacle != color:
            choices = (-1, 1) if turns is None else turns.get(obstacle)
            if choices is None:
                return None
            for delta in choices:
                active.append((r, c, (idx + delta) % 4))
    return out


def _beams(engine, pairs, color):
    if not all(len(s.colors.get(color, ())) == 1 for s, _ in pairs):
        return
    stops = sorted(set.union(*(set(s.colors) for s, _ in pairs)) - {color})
    if not stops:
        return
    for d, (dr, dc) in enumerate(_STEPS[:4]):
        if any(s.inside(r-dr, c-dc) for s, _ in pairs for r, c in s.colors[color]):
            continue
        label = f'beam of color {color} from edge along ({dr},{dc})'
        engine.offer(label + ', fork at obstacles', 5, lambda s: _beam(s, color, d, None))
        if len(stops) <= 3:
            for choices in product((-1, 1), repeat=len(stops)):
                lookup = {stop: (turn,) for stop, turn in zip(stops, choices)}
                turns = ', '.join(str(k)+(' left' if v[0]<0 else ' right') for k,v in lookup.items())
                engine.offer(label + ', turn at ' + turns, 5+len(stops), lambda s: _beam(s, color, d, lookup))


def _corner(s):
    if len(s.ink) != 1:
        return None
    r, c = s.ink[0]
    if 2*r == s.h-1 or 2*c == s.w-1:
        return None
    g = s.canvas()
    rows = range(r+1) if 2*r < s.h-1 else range(r, s.h)
    cols = range(c+1) if 2*c < s.w-1 else range(c, s.w)
    for i in rows:
        for j in cols:
            g[i][j] = s.g[r][c]
    return g


def _project(s, column_colors, rows_above):
    rows, cols = {}, {}
    for r,c in s.ink:
        x = s.g[r][c]
        group, index = (cols,c) if x in column_colors else (rows,r)
        if group.setdefault(index, x) != x:
            return None
    if not rows or not cols:
        return None
    return [[rows.get(r,cols.get(c,s.bg)) if rows_above else cols.get(c,rows.get(r,s.bg))
             for c in range(s.w)] for r in range(s.h)]


def _projections(engine, pairs):
    # A row/column can be attributed to a color only if its new ink is
    # visible outside the original marks. Avoid enumerating every palette.
    choices = {}
    for s, out in pairs:
        for color, points in s.colors.items():
            if len(points) > max(s.w, s.h):
                return
            options = choices.setdefault(color, {False, True})
            rows, cols = map(set, zip(*points))
            for r,row in enumerate(out):
                for c,x in enumerate(row):
                    if x != color:
                        continue
                    if r not in rows:
                        options.discard(False)
                    if c not in cols:
                        options.discard(True)
            if not options:
                return
    if len(choices)<2 or sum(len(v)>1 for v in choices.values())>2:
        return
    for options in product(*choices.values()):
        vertical = {x for x, col in zip(choices, options) if col}
        if not vertical or len(vertical) == len(options):
            continue
        for priority in (False, True):
            def paint(s):
                if s.colors.keys() <= choices.keys():
                    return _project(s,vertical,priority)
            engine.offer(f'extend colors {sorted(vertical)} vertically, others horizontally; rows on top={priority}',
                         5, paint)


def _raster(g, bg, kind):
    w = len(g[0])
    out = []
    tail = bg
    for row in g:
        points = [c for c, value in enumerate(row) if value != bg]
        if len(points) > 1:
            return None
        x = row[:]
        if points:
            c = points[0]
            tail = row[c]
            for j in range(c+1, w):
                x[j] = 10 if kind == 'alternate' and (j-c)%2 else tail
        elif kind == 'turn':
            x[-1] = tail
        out.append(x)
    return out


def _oriented(s, i, fn, *args):
    view = _GEOMETRY[i][1](s.g)
    out = fn(view, s.bg, *args)
    if out:
        return _GEOMETRY[{5: 6, 6: 5}.get(i, i)][1](out)


def _with_satellites(s):
    """Attach a lone corner dot only when one component can claim it."""
    parts = [part[:] for part in s.objects(4, False) if len(part) > 1]
    owners = {p: i for i, part in enumerate(parts) for p in part}
    for part in s.objects(4, False):
        if len(part) != 1:
            continue
        (r,c), = part
        adjacent = {owners[q] for dr,dc in _STEPS[4:] if (q := (r+dr,c+dc)) in owners}
        if len(adjacent) == 1:
            parts[adjacent.pop()].extend(part)
    return parts


def _boxes(s, degree, border):
    out = s.canvas()
    for obj in _with_satellites(s) if degree is None else s.objects(degree, False):
        top, left, bottom, right = _box(obj)
        for r in range(top, bottom+1):
            for c in range(left, right+1):
                if s.g[r][c] == s.bg and (not border or r in (top,bottom) or c in (left,right)):
                    out[r][c] = 10
    return out


def _tile_side(pairs):
    """A union of square tiles has runs divisible by the same side on both axes."""
    size = 0
    for s,out in pairs:
        for lines in (out, zip(*out)):
            for row in lines:
                for marked, run in groupby(row, key=lambda color: color != s.bg):
                    if marked:
                        size = gcd(size, sum(1 for _ in run))
                        if size == 1:
                            return 1
    return size


def _occupied_tiles(s, size):
    if not s.bounds:
        return None
    a,b,_,_ = s.bounds
    blocks = {((r-a)//size, (c-b)//size) for r,c in s.ink}
    out = s.canvas()
    for i,j in blocks:
        y,x = a+i*size,b+j*size
        if y+size > s.h or x+size > s.w:
            return None
        for r in range(y,y+size):
            for c in range(x,x+size):
                if s.g[r][c] == s.bg:
                    out[r][c] = 10
    return out


def _largest_rectangle(s, min_side=1, inset=0):
    """Largest empty rectangle from a histogram per row. Retain all ties."""
    heights = [0]*s.w
    area, boxes = 0, []
    for r, row in enumerate(s.g):
        stack = []
        heights = [h+1 if x==s.bg else 0 for h,x in zip(heights,row)]
        for c,h in enumerate(heights+[0]):
            first = c
            while stack and stack[-1][1] > h:
                first, old = stack.pop()
                if min(c-first, old) < min_side:
                    continue
                n = (c-first)*old
                if n > area:
                    area, boxes = n, []
                if n == area:
                    boxes.append((r+1-old, first, r+1, c))
            if h and (not stack or stack[-1][1] < h):
                stack.append((first,h))
    out = s.canvas()
    for top,left,bottom,right in boxes:
        for i in range(top+inset,bottom-inset):
            out[i][left+inset:right-inset] = [10]*(right-left-2*inset)
    return out


def extend_paths(engine, pairs, changes):
    if not all(s.ink for s,_ in pairs):
        return
    paints = {y for _,_,y in changes}
    if len(paints) == 1:
        ink = next(iter(paints))
        _beams(engine, pairs, ink)
        shared = sorted(set.intersection(*(set(s.colors) for s,_ in pairs)))
        for key in shared:
            if all(len(s.colors[key])==2 for s,_ in pairs):
                for degree in (4,8):
                    for unique in (True,False):
                        engine.offer(f'join {key} by shortest {degree}-way routes, require unique={unique}',
                                     4+int(not unique),lambda s:_shortest(s,key,degree,unique),recolor='marks')
        engine.offer('paint largest empty rectangles', 5, _largest_rectangle, recolor='marks')
        engine.offer('paint largest empty rectangles at least two cells on each side', 6,
                     lambda s: _largest_rectangle(s, 2), recolor='marks')
        engine.offer('paint interior of largest empty rectangles with one cell of padding', 5,
                     lambda s: _largest_rectangle(s, 3, 1), recolor='marks')
        side = _tile_side(pairs)
        if side > 1:
            engine.offer(f'fill occupied {side}x{side} tiles from foreground origin', 5,
                         lambda s: _occupied_tiles(s, side), recolor='marks')
        engine.offer('fill component boxes with unambiguous diagonal dots', 6,
                     lambda s: _boxes(s, None, False), recolor='marks')
        for degree in (4,8):
            for border in (False, True):
                engine.offer(f'paint empty cells in {degree}-connected object bounds, border={border}', 4,
                             lambda s:_boxes(s,degree,border),recolor='marks')
    if all(len(s.ink)==1 for s,_ in pairs):
        engine.offer('fill between a mark and the closest corner', 3, _corner)
    if all(y in s.colors for s,_,y in changes):
        _projections(engine, pairs)
    if all(len(s.ink) <= max(s.h,s.w) for s,_ in pairs):
        for i, (label, _) in enumerate(_GEOMETRY):
            for kind in ('turn','alternate'):
                engine.offer(f'extend to edge then {kind}, view={label}', 5,
                             lambda s:_oriented(s,i,_raster,kind), recolor='marks')
