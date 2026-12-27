"""Constrained completions for a fixed canvas. Empty cells are the only targets."""
from collections import defaultdict
from functools import partial

from .grid_search import _GEOMETRY, _transpose


def _complete(s, indices, mark):
    g = s.canvas()
    for index in indices:
        view = _GEOMETRY[index][1](s.g)
        if len(view) != s.h or len(view[0]) != s.w:
            return None
        for r, row in enumerate(view):
            for c, color in enumerate(row):
                if color == s.bg or s.g[r][c] != s.bg:
                    continue
                paint = 10 if mark else color
                if g[r][c] not in (s.bg, paint):
                    return None
                g[r][c] = paint
    return g


def _latin(s):
    # Propagate singles only. Refuse to guess a missing symbol or break a tie.
    if s.h != s.w or len(s.colors) != s.h or s.h < 2:
        return None
    g = s.canvas()
    symbols = set(s.colors)
    rows = [symbols.difference(line) for line in g]
    cols = [symbols.difference(line) for line in zip(*g)]
    todo = [(r,c) for r,row in enumerate(g) for c,x in enumerate(row) if x == s.bg]
    if any(sum(map(len, pending)) != len(todo) for pending in (rows,cols)):
        return None
    while todo:
        left = []
        for r,c in todo:
            options = rows[r] & cols[c]
            if not options:
                return None
            if len(options) > 1:
                left.append((r,c))
                continue
            color, = options
            rows[r].remove(color)
            cols[c].remove(color)
            g[r][c] = color
        if len(left) == len(todo):
            return None
        todo = left
    return g


def _cycle(s, dr, dc):
    period = len(s.colors)
    if period < 2:
        return None
    palette = {}
    for r,c in s.ink:
        index = (dr*r+dc*c) % period
        if palette.setdefault(index, s.g[r][c]) != s.g[r][c]:
            return None
    if len(palette) != period:
        return None
    return [[palette[(dr*r+dc*c) % period] for c in range(s.w)] for r in range(s.h)]


def _parity(s, coord):
    # Encode the phase as one of a few symbols. The training palette must
    # assign a unique output to every class used on a new grid.
    return [[x if x != s.bg else 10+coord(r,c) for c,x in enumerate(row)] for r,row in enumerate(s.g)]


def _squares(s, size, any_color=False):
    g = s.canvas()
    # Test the input so overlapping windows cannot hide one another.
    for r in range(s.h-size+1):
        for c in range(s.w-size+1):
            color = s.g[r][c] if any_color else s.bg
            if all(row[c:c+size].count(color) == size for row in s.g[r:r+size]):
                for line in g[r:r+size]:
                    line[c:c+size] = [10]*size
    return g


def _prefix(s, transpose, reverse):
    rows = _transpose(s.g) if transpose else s.g
    if reverse:
        rows = rows[::-1]
    n = max((i+1 for i,row in enumerate(rows) if any(x != s.bg for x in row)), default=0)
    if not 2 <= n < len(rows):
        return None
    for step in range(1,n):
        # A repeat requires a second actual mark and exact equality up to the
        # final non-blank line. Trailing space need not fit a whole period.
        if rows[step:n] == rows[:n-step]:
            out = [rows[i % step] for i in range(len(rows))]
            if reverse:
                out.reverse()
            return _transpose(out) if transpose else out
    return None


def _rulings(s, marked):
    # Extend an axis-aligned stroke in both directions and mark crossings.
    rows, cols = {}, {}
    for r,c in s.ink:
        color = s.g[r][c]
        if c and s.g[r][c-1] == color:
            if rows.setdefault(r,color) != color:
                return None
        if r and s.g[r-1][c] == color:
            if cols.setdefault(c,color) != color:
                return None
    if not (rows or cols):
        return None
    g = s.canvas()
    for r,row in enumerate(g):
        for c,x in enumerate(row):
            if r in rows and c in cols and marked and x == s.bg:
                row[c] = 10
            elif x == s.bg:
                row[c] = rows.get(r,cols.get(c,x))
    return g


def _multi_stamp(s, table):
    g = s.canvas()
    for r,c in s.ink:
        for dy,dx,new in table.get(s.g[r][c], ()):
            y,x = r+dy,c+dx
            if s.inside(y,x) and s.g[y][x] == s.bg:
                if g[y][x] not in (s.bg,new):
                    return None
                g[y][x] = new
    return g


def _stencils(engine,pairs):
    if sum(len(s.ink) for s,_ in pairs) > 128:
        return
    # Intersect observed color-specific offsets, excluding clipped sites
    # and positions occupied in the input. Require evidence on two sources.
    table = defaultdict(list)
    sites = defaultdict(list)
    for s,out in pairs:
        for r,c in s.ink:
            sites[s.g[r][c]].append((s,out,r,c))
    if len(sites) < 2:
        return
    for color, anchors in sorted(sites.items()):
        engine.tick()
        if len(anchors) < 2:
            continue
        for dy in range(-2,3):
            for dx in range(-2,3):
                values, scenes = set(), set()
                for s,out,r,c in anchors:
                    y,x = r+dy,c+dx
                    if s.inside(y,x) and s.g[y][x] == s.bg:
                        if out[y][x] == s.bg:
                            break
                        values.add(out[y][x])
                        scenes.add(s)
                else:
                    if len(values) == 1 and len(scenes) > 1:
                        table[color].append((dy,dx,values.pop()))
    if len(table) >= 2 and sum(map(len, table.values())) <= 30:
        engine.offer(f'combine learned stencils for {len(table)} colors', 6+len(table),
                     partial(_multi_stamp,table=table))


def complete_patterns(engine, pairs, changes):
    constant = len({y for _,_,y in changes}) == 1
    complete = all(s.bg not in row for s,out in pairs for row in out)
    if complete:
        engine.offer('complete rows and columns as a Latin square', 4, _latin)
        for dr,dc in ((1,1),(1,-1),(1,0),(0,1)):
            engine.offer(f'extend repeating color sequence along {dr},{dc}', 4,
                         lambda s: _cycle(s,dr,dc))
    for name,indices in [('half-turn',(3,)),('main diagonal',(4,)),('anti-diagonal',(7,)),
                         ('both axes',(1,2,3)),('quarter turns',(3,5,6)),('all symmetries',tuple(range(1,8)))]:
        if max(indices) >= 4 and any(s.w != s.h for s,_ in pairs):
            continue
        for marked in ((False, True) if constant else (False,)):
            engine.offer('complete '+name, 4+marked,lambda s: _complete(s,indices,marked),
                         recolor='marks' if marked else False)
    for name,phase in [('row parity', lambda r,c:r%2), ('column parity', lambda r,c:c%2),
                       ('checkerboard',lambda r,c:(r+c)%2), ('2x2 tile',lambda r,c:r%2*2+c%2)]:
        engine.offer('fill background by '+name, 5,lambda s: _parity(s,phase),
                     recolor='marks',mask='occupancy')
    if constant:
        for size in range(2, min(6,1+min(min(s.h,s.w) for s,_ in pairs))):
            engine.offer(f'fill blank {size}x{size} windows', 5,lambda s: _squares(s,size),recolor='marks')
    if all(y in s.colors for s,_,y in changes):
        for axis in ('rows','columns'):
            for reverse in (False, True):
                engine.offer(f'repeat prefix of {axis}, reverse={reverse}', 4,
                             lambda s: _prefix(s, axis=='columns', reverse))
    for marked in (False,True):
        engine.offer('extend horizontal and vertical strokes through intersections', 4+marked,
                     lambda s: _rulings(s,marked),recolor='marks' if marked else False)
    _stencils(engine,pairs)
