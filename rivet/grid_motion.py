"""Shape-preserving movement identified from labeled grid pairs only."""
from collections import Counter
from itertools import chain

from .grid_search import _box, _GEOMETRY, _shape, _STEPS, _transpose


def _place(s, moves, *, clip=False):
    """Reject collisions and, unless requested, clipping at the boundary."""
    g = s.canvas(blank=True)
    for points, dy, dx in moves:
        for r,c in points:
            y,x = r+dy,c+dx
            if clip and not s.inside(y,x):
                continue
            if not s.inside(y,x) or g[y][x] != s.bg:
                return None
            g[y][x] = s.g[r][c]
    return g


def _components(s, mode):
    if mode == 'color':
        return list(s.colors.values())
    if mode == 'diagonal':
        return s.objects(8, True)
    return s.objects(4, mode == 'mono')


def _extent_move(s, mode, step, distance, *, clip=False, floor=False):
    dr, dc = step
    def moves():
        for part in _components(s,mode):
            top,left,bottom,right = _box(part)
            size = (bottom-top+1 if dr else right-left+1) if distance == 'span' else len(part)
            if floor and ((dr and top == bottom == (s.h-1 if dr < 0 else 0) and len(part)==s.w)
                          or (dc and left == right == (s.w-1 if dc < 0 else 0) and len(part)==s.h)):
                size = 0
            yield part, dr*size, dc*size
    return _place(s,moves(),clip=clip)


def _align(s, mode, side):
    if not s.bounds:
        return None
    return _place(s, ((part, shift if side%2 == 0 else 0, shift if side%2 else 0)
                      for part in _components(s,mode)
                      for shift in [s.bounds[side]-_box(part)[side]]))


def _rotate_objects(s, symmetry, degree):
    g = s.canvas(blank=True)
    for part in s.objects(degree,False):
        a,b,y,x = _box(part)
        tile = [[s.bg]*(x-b+1) for _ in range(y-a+1)]
        for r,c in part:
            tile[r-a][c-b] = s.g[r][c]
        mapped = symmetry(tile)
        if len(mapped) != len(tile):
            return None
        for i,row in enumerate(mapped,a):
            for j,color in enumerate(row,b):
                if color != s.bg:
                    if g[i][j] != s.bg:
                        return None
                    g[i][j] = color
    return g


def _pivot(s, key):
    centers = s.colors.get(key, ())
    if len(centers) != 1:
        return None
    a,b = centers[0]
    return _place(s, (([(r,c)],2*(a-r),2*(b-c)) for r,c in s.ink))


def _corner(s):
    if not s.bounds:
        return None
    a,b,y,x = s.bounds
    if a == y or b == x:
        return None
    def moves():
        for r,c in s.ink:
            dy = -a if 2*r < a+y else s.h-1-y if 2*r > a+y else 0
            dx = -b if 2*c < b+x else s.w-1-x if 2*c > b+x else 0
            yield [(r,c)],dy,dx
    return _place(s,moves())


def _slide(s, mode, step, fixed=None):
    """Repeated gravity. A body can move after another body vacates space."""
    dr,dc = step
    parts = _components(s, mode)
    if not parts or len(parts) > 90:
        return None
    bodies = [[(r,c,s.g[r][c]) for r,c in part] for part in parts
              if all(s.g[r][c] != fixed for r,c in part)]
    bodies.sort(key=lambda part:max(r*dr+c*dc for r,c,_ in part), reverse=True)
    g = s.canvas()
    for _ in range(max(s.h,s.w)):
        changed = False
        for i,part in enumerate(bodies):
            for r,c,_ in part:
                g[r][c] = s.bg
            if all(s.inside(r+dr,c+dc) and g[r+dr][c+dc] == s.bg for r,c,_ in part):
                bodies[i] = [(r+dr,c+dc,x) for r,c,x in part]
                changed = True
            for r,c,x in bodies[i]:
                g[r][c] = x
        if not changed:
            return g
    return g


def _wall(s, mode):
    edges = [s.g[0], [row[0] for row in s.g], s.g[-1], [row[-1] for row in s.g]]
    candidates = [(step, e[0]) for step,e in zip(((-1,0),(0,-1),(1,0),(0,1)),edges)
                  if e[0] != s.bg and len(set(e)) == 1]
    if len(candidates) != 1:
        return None
    step, fixed = candidates[0]
    return _slide(s,mode,step,fixed)


def _toward(s, key):
    wall = s.colors.get(key)
    if not wall:
        return None
    blocked = set(wall)
    moves = [(wall,0,0)]
    for part in s.objects(4,True):
        if part[0] in blocked:
            continue
        routes = []
        for dr, dc in _STEPS[:4]:
            for n in range(1,max(s.h,s.w)):
                if not all(s.inside(r+dr*n,c+dc*n) for r,c in part):
                    break
                if any((r+dr*n,c+dc*n) in blocked for r,c in part):
                    routes.append((n,dr,dc))
                    break
        if not routes:
            return None
        n, dr, dc = min(routes)
        if n > 1 and sum(m == n for m,_,_ in routes) != 1:
            return None
        moves.append((part,(n-1)*dr,(n-1)*dc))
    return _place(s,moves)


def _pack_ink(s, ink, step):
    dr,dc = step
    lines = _transpose(s.g) if dr else s.g
    result = []
    for line in lines:
        line = line[::-1] if dr+dc > 0 else line[:]
        pos = 0
        for i, color in enumerate(line):
            if color == ink:
                line[i], line[pos] = s.bg, ink
                pos += 1
            elif color != s.bg:
                pos = i+1
        result.append(line[::-1] if dr+dc > 0 else line)
    return _transpose(result) if dr else result


def _tidy_bars(s, transpose, flip):
    lines = _transpose(s.g) if transpose else s.g
    result = []
    for line in lines:
        marks = [x for x in line if x != s.bg]
        if len(set(marks)) > 1:
            return None
        pads = [s.bg]*(len(line)-len(marks))
        result.append((len(marks), marks+pads if flip else pads+marks))
    result.sort(key=lambda item:item[0])
    ordered = [row for _,row in result]
    return _transpose(ordered) if transpose else ordered


def _odd_cycle(s, transpose, shift):
    lines = _transpose(s.g) if transpose else s.g
    result = [row[-shift:]+row[:-shift] if i%2 else row[:] for i,row in enumerate(lines)]
    return _transpose(result) if transpose else result


def _stagger(s, transpose, shift):
    """Alternate rows of a stripe, with phase measured from its first mark."""
    lines = _transpose(s.g) if transpose else s.g
    first = None
    result = []
    for i,line in enumerate(lines):
        cols = [j for j,x in enumerate(line) if x != s.bg]
        if cols and first is None:
            first, pattern = i, cols
        if cols and cols != pattern:
            return None
        if cols and (i-first)%2:
            if cols[0]+shift < 0 or cols[-1]+shift >= len(line):
                return None
            line = line[-shift:]+line[:-shift]
        result.append(line)
    return _transpose(result) if transpose else result


def _reverse_ink(s):
    g = s.canvas()
    for (r,c),(y,x) in zip(s.ink,reversed(s.ink)):
        g[r][c] = s.g[y][x]
    return g


def _center_ink(s, vertical):
    if len(s.colors) != 1:
        return None
    count = len(s.ink)
    length, width = (s.h,s.w) if vertical else (s.w,s.h)
    if count > length or width%2 == 0:
        return None
    left = (length-count)//2
    out = s.canvas(blank=True)
    for i in range(left,left+count):
        r,c = (i,width//2) if vertical else (width//2,i)
        out[r][c] = next(iter(s.colors))
    return out


def _join_pairs(s, transpose, keep_last, links):
    lines = _transpose(s.g) if transpose else s.g
    out = [line[:] for line in lines]
    for row in out:
        points = [i for i,x in enumerate(row) if x != s.bg]
        if len(points) != 2:
            continue
        a,b = points
        if b-a == 1 or frozenset((row[a],row[b])) not in links:
            continue
        if keep_last:
            row[b-1],row[a] = row[a],s.bg
        else:
            row[a+1],row[b] = row[b],s.bg
    return _transpose(out) if transpose else out


def _pair_links(engine, pairs, transpose):
    links = set()
    for s,out in pairs:
        rows = zip(*s.g) if transpose else s.g
        targets = zip(*out) if transpose else out
        for before,after in zip(rows,targets):
            if before == after:
                continue
            colors = [x for x in before if x != s.bg]
            if len(colors) != 2 or colors != [x for x in after if x != s.bg]:
                return
            links.add(frozenset(colors))
    if not links or len(links) > 6:
        return
    label = 'column' if transpose else 'row'
    for last in (False,True):
        engine.offer(f'close {len(links)} matching color pairs per {label}, keep last={last}',5+len(links),
                     lambda s:_join_pairs(s, transpose, last, links))


def _clipped_motion(engine, pairs):
    # A clipped translation can only remove foreground pixels, never create a color.
    lost = False
    for s,out in pairs:
        counts = Counter(x for row in out for x in row if x != s.bg)
        if not counts or any(n > len(s.colors.get(x, ())) for x,n in counts.items()):
            return
        lost |= sum(counts.values()) < len(s.ink)
    if lost:
        for step in _STEPS[:4]:
            for measure in ('area','span'):
                engine.offer(f'move objects by {measure} along {step}, clip outside canvas',5,
                             lambda s:_extent_move(s,'mono',step,measure,clip=True))


def _remaining_side(pairs, table):
    """Require the same token and repeated evidence that its ink selects an edge."""
    if len(table) != 3 or len(set(table.values())) != 3 or len(pairs) < 5:
        return None
    shape = _shape(pairs[0][0].ink)
    distances = {ink: set() for ink in table}
    for s, _ in pairs:
        if len(s.colors) != 1 or len(s.objects(8, False)) != 1 or _shape(s.ink) != shape:
            return None
        ink, = s.colors
        a, b, y, z = s.bounds
        gap = (a, b, s.h - 1 - y, s.w - 1 - z)[table[ink]]
        if not gap:
            return None
        distances[ink].add(gap)
    if sum(len(d) >= 2 for d in distances.values()) < 2:
        return None
    side, = set(range(4)) - set(table.values())
    return shape, side


def _color_motion(engine,pairs):
    """Learn one displacement or edge per color. Abstain on unseen roles."""
    fixed, sides = {}, {}
    constant = True
    for s,out in pairs:
        if not s.colors:
            return
        for color,points in s.colors.items():
            after = [(r,c) for r,row in enumerate(out) for c,x in enumerate(row) if x == color]
            dr,dc = after[0][0]-points[0][0],after[0][1]-points[0][1]
            if any((r+dr,c+dc) != p for (r,c),p in zip(points,after,strict=True)):
                return
            if fixed.setdefault(color,(dr,dc)) != (dr,dc):
                constant = False
            a,b,y,x = _box(points)
            edges = [(-a,0), (0,-b), (s.h-1-y,0), (0,s.w-1-x)]
            sides.setdefault(color,set(range(4))).intersection_update(i for i,v in enumerate(edges) if v==(dr,dc))
    if constant and len(fixed) > 1:
        def translate(s):
            if s.colors.keys() <= fixed.keys():
                return _place(s, ((p,*fixed[x]) for x,p in s.colors.items()))
        engine.offer(f'translate each color by its observed vector {sorted(fixed.items())}'[:150],7,translate)
    if sides and all(len(options)==1 for options in sides.values()):
        table = {color:next(iter(opts)) for color,opts in sides.items()}
        def snap(s, *, default=None):
            if not s.colors or default is None and not s.colors.keys() <= table.keys():
                return None
            def moves():
                for x,part in s.colors.items():
                    a,b,y,z = _box(part)
                    yield part,*[(-a,0), (0,-b), (s.h-1-y,0), (0,s.w-1-z)][table.get(x,default)]
            return _place(s,moves())
        engine.offer('move each color to its learned edge',5,snap)
        completion = _remaining_side(pairs, table)
        if completion is not None:
            shape, side = completion
            # Two distinct new inks could not both own the one remaining edge.
            unseen = {x for s in engine.scenes for x in s.colors if x not in table}
            if len(unseen) == 1 and all(len(s.colors) == 1 and _shape(s.ink) == shape for s in engine.scenes):
                engine.offer('complete a one-to-one token palette using the remaining edge', 8,
                             lambda s: snap(s, default=side))


def infer_motion(engine, pairs, *, reoriented=False):
    if not all(Counter(chain.from_iterable(s.g)) == Counter(chain.from_iterable(out)) for s,out in pairs):
        if not reoriented:
            _clipped_motion(engine,pairs)
        return
    if not engine.extra:
        for transposed, axis in ((False,'rows'),(True,'columns')):
            for shift in (-1,1):
                # If the same fit also describes an intact stripe, anchor its phase
                # to the stripe itself before assuming absolute canvas parity.
                engine.offer(f'cyclic shift on odd {axis} by {shift}',4,
                             lambda s:_odd_cycle(s,transposed,shift))
    if not all(s.ink for s,_ in pairs):
        return
    engine.offer('reverse order of foreground values', 3, _reverse_ink)
    for transpose,axis in ((False,'rows'),(True,'columns')):
        if not reoriented:
            _pair_links(engine,pairs,transpose)
        for shift in (-1,1):
            engine.offer(f'stagger occupied {axis} by {shift}',2,
                         lambda s:_stagger(s,transpose,shift))
        engine.offer(f'center foreground in one of the {axis}',4,lambda s:_center_ink(s,transpose))
    # Scan order, the origin of an odd stripe and stable sort ties do
    # change in a new frame. Translations in all four directions, shape
    # symmetries and distances to edges have already been exhausted.
    if reoriented:
        _sort_bars(engine)
        return
    for step in _STEPS[:4]:
        # Prefer moving a connected silhouette intact to breaking diagonal links.
        engine.offer(f'shift diagonal objects by span along {step}',3,
                     lambda s:_extent_move(s,'diagonal',step,'span'))
        engine.offer(f'jump from solid boundary by area along {step}',5,
                     lambda s:_extent_move(s,'mono',step,'area',floor=True))
    _color_motion(engine,pairs)
    for degree in (4,8):
        for name,transform in _GEOMETRY[3:]:
            engine.offer(f'{name} within each {degree}-connected object',4,
                         lambda s:_rotate_objects(s,transform,degree))
    _sort_bars(engine)
    engine.offer('spread quadrants of the ink to opposite corners',4,_corner)
    for mode in ('mono','color','mixed'):
        if mode == 'color' and all(len(s.colors)==len(s.objects(4,True)) for s,_ in pairs):
            continue
        if mode != 'mixed':
            engine.offer(f'slide {mode} objects to the solid edge',4,lambda s:_wall(s,mode))
        for side,edge in enumerate(('top','left','bottom','right')):
            engine.offer(f'align {mode} objects at ink {edge}',4,lambda s:_align(s,mode,side))
        for step in _STEPS[:4]:
            for distance in ('span','area'):
                engine.offer(f'shift {mode} objects by their {distance} along {step}',4,
                             lambda s:_extent_move(s,mode,step,distance))
            if mode != 'mixed':
                engine.offer(f'slide {mode} objects along {step}',3 if mode=='mono' else 4,
                             lambda s:_slide(s,mode,step))
    shared = set.intersection(*(set(s.colors) for s,_ in pairs))
    for key in sorted(shared):
        if all(len(s.colors[key]) == 1 for s,_ in pairs):
            engine.offer(f'rotate around marker {key} by 180 degrees',4,lambda s:_pivot(s,key))
        if all(all(out[r][c] == key for r,c in s.colors[key]) for s,out in pairs):
            engine.offer(f'slide objects until touching color {key}',4,lambda s:_toward(s,key))
        elif all(all(x in (s.bg,key) or x==y for a,b in zip(s.g,out) for x,y in zip(a,b)) for s,out in pairs):
            for step in _STEPS[:4]:
                engine.offer(f'pack {key} along {step}, leave obstacles in place',4,lambda s:_pack_ink(s,key,step))


def _sort_bars(engine):
    for transposed in (True, False):
        for flip in (True, False):
            axis = 'columns' if transposed else 'rows'
            edge = 'start' if flip else 'end'
            engine.offer(f'sort bars by length, align {axis} at {edge}', 4,
                         lambda s: _tidy_bars(s, transposed, flip))
