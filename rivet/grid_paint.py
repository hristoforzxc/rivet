"""Palette transfers and low-cardinality classifications of grid cells."""
from collections import Counter, defaultdict
from functools import partial

from .grid_search import _box, _groups, _shift, _transpose


def _swap(scene, degree):
    grid = scene.canvas()
    active = False
    for obj in scene.objects(degree,False):
        colors = {scene.g[r][c] for r,c in obj}
        if len(colors) == 1:
            continue
        if len(colors) != 2:
            return None
        active = True
        a,b = sorted(colors)
        for r,c in obj:
            grid[r][c] = b if scene.g[r][c] == a else a
    return grid if active else None


def _edge_color(s):
    for vertical in (False,True):
        g = _transpose(s.g) if vertical else s.g
        if (len(g) < 3 or len(set(g[0])) != 1 or len(set(g[-1])) != 1
                or s.bg in (g[0][0],g[-1][0]) or g[0][0] == g[-1][0]):
            continue
        out = []
        for i,row in enumerate(g):
            if 2*i == len(g)-1 and any(x != s.bg for x in row):
                return None
            fill = g[0][0] if 2*i < len(g)-1 else g[-1][0]
            out.append([x if x == s.bg else fill for x in row])
        return _transpose(out) if vertical else out


def _mask(s, key, base):
    palette = {x for row in s.g for x in row}
    if key in palette and len(palette) == 2:
        other, = palette - {key}
        return [[other if x == key else base for x in row] for row in s.g]


def _palette_transfers(engine,pairs):
    shared = set.intersection(*({x for row in s.g for x in row} for s,_ in pairs))
    seen = set.intersection(*({x for row in out for x in row} for _,out in pairs))
    for key in sorted(shared):
        for base in sorted(seen):
            engine.offer(f'replace marker {key} by other color, remainder by {base}',4,
                         lambda s:_mask(s,key,base))
    if all(len(s.colors)==1 for s,_ in pairs):
        # Classify background and marks using a palette selected by the input ink.
        def keyed(s):
            if len(s.colors) != 1:
                return None
            ink, = s.colors
            return [[10+2*ink+(x!=s.bg) for x in row] for row in s.g]
        engine.offer('map binary mask by foreground color',6,keyed,recolor='marks',mask='occupancy')


def _sides(n):
    return [(2*i > n-1)-(2*i < n-1) for i in range(n)]


def _components(s, points):
    # Per-component facts, including the connected regions of the background.
    for obj in _groups(s.g, points, 4, True):
        r0,c0,r1,c1 = _box(obj)
        h,w = r1-r0+1, c1-c0+1
        rows,cols = _sides(h),_sides(w)
        edges = (r0 == 0)+(c0 == 0)+(r1 == s.h-1)+(c1 == s.w-1)
        for r,c in obj:
            y,x = r-r0,c-c0
            left = c == c0 or s.g[r][c-1] != s.g[r][c]
            right = c == c1 or s.g[r][c+1] != s.g[r][c]
            top = r == r0 or s.g[r-1][c] != s.g[r][c]
            bottom = r == r1 or s.g[r+1][c] != s.g[r][c]
            yield r,c,(
                ('row half', rows[y]), ('column half', cols[x]),
                ('horizontal endpoints', int(left)+2*right), ('vertical endpoints',int(top)+2*bottom),
                ('exposed sides',left+right+top+bottom),
                ('box boundary', (y in (0,h-1)) + (x in (0,w-1))),
                ('box depth',min(y,x,h-1-y,w-1-x)), ('edge contacts',edges),
                ('row fraction',3*y//h), ('column fraction',3*x//w),
                ('relative checkerboard',(y+x)%2), ('diagonal band',x+y), ('other diagonal',y-x),
                ('quadrant',rows[y]*3+cols[x]), ('relative row',y), ('relative column',x),
                ('area class', min(12,len(obj))), ('solid',len(obj)==h*w),
            )


def _features(s,mode):
    pts = [(r,c) for r,row in enumerate(s.g) for c,x in enumerate(row)
           if mode == 'all' or (x != s.bg) == (mode == 'ink')]
    side_y,side_x = _sides(s.h),_sides(s.w)
    occupied = Counter(x for row in s.g for x in row)
    rows = [tuple(i for i,x in enumerate(line) if x != s.bg) for line in s.g]
    cols = [tuple(i for i,x in enumerate(line) if x != s.bg) for line in zip(*s.g)]
    fields = defaultdict(list)
    if mode != 'all':
        for r,c,props in _components(s,pts):
            for key,value in props:
                fields['region '+key].append((r,c,value))
    for r,c in pts:
        for name, value in (('row side',side_y[r]), ('column side',side_x[c]),
                            ('row count',len(rows[r])), ('column count',len(cols[c])),
                            ('first populated column',rows[r][0] if rows[r] else -1),
                            ('first populated row',cols[c][0] if cols[c] else -1),
                            ('row parity',r%2), ('column parity',c%2), ('checkerboard',(r+c)%2),
                            ('diagonal',r+c), ('other diagonal',r-c),
                            ('frame depth',min(r,c,s.h-r-1,s.w-c-1)),
                            ('color frequency',occupied[s.g[r][c]])):
            fields[name].append((r,c,value))
    return fields


def _labels(engine,pairs,mode):
    cache = {}
    def facts(s):
        if s not in cache:
            cache[s] = _features(s,mode)
        return cache[s]
    first = pairs[0][0]
    for field in facts(first):
        engine.tick()
        choices, support = {}, Counter()
        observations = 0
        for s,out in pairs:
            seen = set()
            for r,c,value in facts(s).get(field,()):
                observations += 1
                if choices.setdefault(value,out[r][c]) != out[r][c] or len(choices)>7:
                    break
                seen.add(value)
            else:
                support.update(seen)
                continue
            break
        else:
            # Two tiny examples can make a literal output column appear to be
            # a diagonal class. Require evidence beyond one cell per class per pair.
            if (len(set(choices.values())) < 2 or not support or min(support.values()) < 2
                    or observations < 3*len(choices)):
                continue
            def apply(s):
                grid = s.canvas()
                for r,c,value in facts(s).get(field,()):
                    if value not in choices:
                        return None
                    grid[r][c] = choices[value]
                return grid
            engine.offer(f'paint {mode} by {field} ({len(choices)} classes)', 5+len(choices),apply)


def propose_paint(engine,pairs,changes):
    if not changes:
        return
    ink = all(x != s.bg for s,x,y in changes)
    blank = all(x == s.bg for s,x,y in changes)
    if ink:
        for degree in (4,8):
            engine.offer(f'swap colors in each {degree}-connected two-color object',3,lambda s:_swap(s,degree))
        engine.offer('use nearest of two opposite colored edges',4,_edge_color)
    if not ink and not blank:
        s,out = pairs[0]
        if s.bounds:
            target = _box([(r,c) for r,row in enumerate(out) for c,x in enumerate(row) if x != s.bg])
            if target and (target[0],target[1]) != s.bounds[:2]:
                dr,dc = target[0]-s.bounds[0],target[1]-s.bounds[1]
                engine.offer(f'shift by {dr},{dc} and recolor',4,partial(_shift,dr=dr,dc=dc),recolor=True)
    if engine.extra == 0 and all(len({x for row in s.g for x in row}) == 2 for s,_ in pairs):
        _palette_transfers(engine,pairs)
    if engine.groups or len({y for s,x,y in changes}) < 2:
        return
    if sum(s.w*s.h for s,_ in pairs) > 4800:
        return
    mode = 'ink' if ink else 'blank' if blank else 'all'
    # Each feature class has one output color. A feature with more than
    # seven classes or fewer than three observations per class is rejected.
    targets = [y for s, out in pairs for row, goal in zip(s.g, out) for x, y in zip(row, goal)
               if mode == 'all' or (x != s.bg) == ink]
    classes = len(set(targets))
    if classes > 7 or len(targets) < 3 * classes:
        return
    _labels(engine,pairs,mode)
