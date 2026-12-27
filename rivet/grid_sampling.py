"""Extract small grids by registration, spatial cues and detached palettes."""
from collections import Counter
from functools import partial
from itertools import combinations,groupby,permutations
from math import isqrt

from .grid_panels import _pieces
from .grid_search import _GEOMETRY, _STEPS, _Scene, _box, _compress, _crop, _resize, _self_tile, _transpose


def _align_markers(s):
    """Translate disconnected pieces so their unique common ink coincides."""
    parts = s.objects(8,False)
    if not 2 <= len(parts) <= 30 or any(len(p) < 2 for p in parts):
        return None
    possible = {x for x,pts in s.colors.items() if len(pts) == len(parts)}
    for part in parts:
        possible.intersection_update(s.g[i][j] for i,j in part)
    if len(possible) != 1:
        return None
    marker, = possible
    points = {}
    for part in parts:
        r,c = next((i,j) for i,j in part if s.g[i][j] == marker)
        for i,j in part:
            if points.setdefault((i-r,j-c),s.g[i][j]) != s.g[i][j]:
                return None
    t,l,b,r = _box(points)
    if max(b-t,r-l) < 30:
        return [[points.get((i,j),s.bg) for j in range(l,r+1)] for i in range(t,b+1)]


def _elbows(s):
    pieces = s.objects(4,True)
    if len(pieces) != 4:
        return None
    corners = {}
    sizes = set()
    for piece in pieces:
        t,l,b,r = _box(piece)
        if t == b or l == r or len(piece) != b-t+r-l+1:
            return None
        match = [(y,x) for y in (t,b) for x in (l,r) if all(i==y or j==x for i,j in piece)]
        if len(match) != 1:
            return None
        y,x = match[0]
        corners[y==b,x==r] = s.g[y][x]
        sizes.add((b-t+1,r-l+1))
    if len(corners) != 4 or len(sizes) != 1:
        return None
    h,w = sizes.pop()
    if max(h,w) <= 15:
        return [[corners[i>=h,j>=w] if i in (0,2*h-1) or j in (0,2*w-1) else s.bg
                 for j in range(2*w)] for i in range(2*h)]


def _most_in_patch(s,color):
    pieces = s.objects(4,False)
    if len(pieces) < 2 or color not in s.colors:
        return None
    scores = []
    for part in pieces:
        t,l,b,r = _box(part)
        if (b-t+1)*(r-l+1) != len(part):
            return None
        scores.append(sum(s.g[i][j]==color for i,j in part))
    peak = max(scores)
    if scores.count(peak) == 1:
        return _crop(s.g,_box(pieces[scores.index(peak)]))


def _caps(s,transpose):
    """Find two equal parallel shafts whose four endpoints have one other color."""
    g = _transpose(s.g) if transpose else s.g
    boxes = []
    for color,points in s.colors.items():
        t,l,b,r = _box(points)
        if transpose:
            t,l,b,r = l,t,r,b
        if not 0 < t < b < len(g)-1 or r-l < 2 or len(points) != 2*(b-t+1):
            continue
        if any(g[i][j] != color for i in range(t,b+1) for j in (l,r)):
            continue
        caps = {g[i][j] for i in (t-1,b+1) for j in (l,r)}
        if len(caps)==1 and s.bg not in caps:
            boxes.append((t-1,l,b+1,r))
    if len(boxes)==1:
        out = _crop(g,boxes[0])
        return _transpose(out) if transpose else out


def _column_legend(s):
    """A filled rectangle supplies column colors and a uniform backing for a mask."""
    if len(s.colors)<3:
        return None
    options = []
    for key,points in s.colors.items():
        rest = [p for x,pts in s.colors.items() if x != key for p in pts]
        t,l,b,r = _box(rest)
        top,left,bottom,right = _box(points)
        if (b-t+1)*(r-l+1) != len(rest) or t==b or r-l != right-left:
            continue
        mask = _crop(s.g,(top,left,bottom,right))
        if any(v not in (key,s.bg) for row in mask for v in row):
            continue
        legend = _crop(s.g,(t,l,b,r))
        if any(row != legend[0] for row in legend[:-1]) or len(set(legend[-1])) != 1:
            continue
        options.append([[legend[0 if v == key else -1][j] for j,v in enumerate(row)] for row in mask])
    if len(options)==1:
        return options[0]


def _quad_legend(s):
    """A solid cross separates one small palette from its opposite mask."""
    rows,cols = ([i for i,row in enumerate(g) if row[0] != s.bg and len(set(row))==1]
                 for g in (s.g,zip(*s.g)))
    if len(rows)!=1 or len(cols)!=1:
        return None
    y,x = rows[0],cols[0]
    if y in (0,s.h-1) or x in (0,s.w-1):
        return None
    parts = [_Scene(_crop(s.g,(t,l,b,r)),s.bg) for t,b in ((0,y-1),(y+1,s.h-1))
             for l,r in ((0,x-1),(x+1,s.w-1))]
    filled = [i for i,p in enumerate(parts) if p.ink]
    if len(filled)!=2 or sum(filled)!=3:
        return None
    mask,palette = sorted((parts[i] for i in filled),key=lambda p:len(p.colors))
    if len(mask.colors)!=1 or len(palette.colors)<2 or mask.h%palette.h or mask.w%palette.w:
        return None
    h,w = mask.h//palette.h,mask.w//palette.w
    return [[palette.g[i//h][j//w] if v != s.bg else s.bg for j,v in enumerate(row)]
            for i,row in enumerate(mask.g)]


def _edge_palette(s):
    pieces = s.objects(8,False)
    if len(pieces) != 2:
        return None
    tile,frame = sorted((_Scene(_crop(s.g,_box(p)),s.bg) for p in pieces),key=lambda p:len(p.colors))
    h,w = tile.h,tile.w
    if len(tile.colors)!=1 or len(frame.colors)<2 or (frame.h,frame.w) != (h+2,w+2):
        return None
    if len(frame.ink) != 2*(h+w) or min(h,w)<2:
        return None
    out = frame.canvas()
    columns = _transpose(out)
    sides = [out[0][1:-1],out[-1][1:-1],columns[0][1:-1],columns[-1][1:-1]]
    if any(len(set(side)) != 1 or s.bg in side for side in sides):
        return None
    for i,row in enumerate(tile.g,1):
        for j,v in enumerate(row,1):
            if v == s.bg:
                continue
            distances = (i,h+1-i,j,w+1-j)
            nearest = min(distances)
            if distances.count(nearest) == 1:
                v = sides[distances.index(nearest)][0]
            out[i][j] = v
    return out


def _stamp_count(s,color,h,w,align_y,align_x):
    if len(s.colors)!=2 or color not in s.colors:
        return None
    points = s.colors[color]
    n = len(s.ink)-len(points)
    t,l,b,r = _box(points)
    if n*w > 30 or b-t >= h or r-l >= w:
        return None
    dy,dx = align_y*(h-1-b+t),align_x*(w-1-r+l)
    out = [[s.bg]*w for _ in range(h)]
    for i,j in points:
        out[i-t+dy][j-l+dx] = color
    return [row*n for row in out]


def _stripe_summary(s):
    if len(s.colors)<3:
        return None
    bands = []
    rectangle = 0
    for x,points in s.colors.items():
        t,l,b,r = _box(points)
        if len(points) < 2:
            return None
        if t != b and l != r:
            if len(points)!=(b-t+1)*(r-l+1):
                return None
            rectangle += 1
        else:
            bands.append((t==b,t if t==b else l,x))
    if rectangle != 1 or len({a for a,_,_ in bands}) != 1 or len({k for _,k,_ in bands})!=len(bands):
        return None
    colors = [x for _,_,x in sorted(bands)]
    n = len(colors)
    return [[x]*n for x in colors] if bands[0][0] else [colors[:] for _ in range(n)]


def _patch_matrix(s):
    """Group adjacent scanlines by the order of their non-background colors."""
    def bands(lines):
        last = None
        groups = []
        for i,row in enumerate(lines):
            values = _compress([x for x in row if x != s.bg])
            if not values:
                continue
            if values != last:
                groups.append([])
                last = values
            groups[-1].append(i)
        return groups
    rows,cols = bands(s.g),bands(zip(*s.g))
    if min(len(rows),len(cols)) < 2 or len(rows)*len(cols) > 100:
        return None
    out = []
    for band in rows:
        line = []
        for strip in reversed(cols):
            colors = {s.g[i][j] for i in band for j in strip}-{s.bg}
            if len(colors) != 1:
                return None
            line.append(colors.pop())
        out.append(line)
    return out


def _cross_modes(s):
    rows,cols = ([i for i,row in enumerate(g) if len(set(row))==1] for g in (s.g,zip(*s.g)))
    if len(rows)!=1 or len(cols)!=1 or min(rows[0],cols[0],s.h-rows[0]-1,s.w-cols[0]-1)<2:
        return None
    y,x = rows[0],cols[0]
    out = [[s.g[y][x]]*3 for _ in range(3)]
    for i,(t,b) in enumerate(((0,y),(y+1,s.h))):
        for j,(l,r) in enumerate(((0,x),(x+1,s.w))):
            best = Counter(v for row in s.g[t:b] for v in row[l:r]).most_common(2)
            if len(best)==2 and best[0][1]==best[1][1]:
                return None
            out[2*i][2*j] = best[0][0]
    return out


def _grid_counts(s):
    dividers = {row[0] for row in s.g+_transpose(s.g) if row[0] != s.bg and len(set(row)) == 1}
    if len(dividers)!=1:
        return None
    parts = [p for p in s.objects(4,True) if s.g[p[0][0]][p[0][1]] not in dividers]
    if not parts or len({len(p) for p in parts})!=1:
        return None
    counts = Counter(s.g[p[0][0]][p[0][1]] for p in parts)
    n = max(counts.values())
    if len(counts)<2 or len(set(counts.values())) != len(counts) or n > 30:
        return None
    return [[x]*k + [s.bg]*(n-k) for x,k in sorted(counts.items(),key=lambda p:p[1])]


def _vertex_cells(s):
    """Read cells whose four vertices bear the same non-grid color."""
    rows,cols = ([i for i,row in enumerate(g) if s.bg not in row] for g in (s.g,zip(*s.g)))
    if min(len(rows),len(cols))<2 or len(rows)==s.h or len(cols)==s.w:
        return None
    ink = {s.g[i][j] for i,j in s.ink if i not in rows or j not in cols}
    if len(ink)!=1:
        return None
    grid = [[s.g[r][c] for c in cols] for r in rows]
    marked = [(i,j) for i,row in enumerate(grid) for j,x in enumerate(row) if x not in ink]
    if len(marked)<4:
        return None
    top,left,bottom,right = _box(marked)
    if top==bottom or left==right:
        return None
    out = []
    for i in range(top,bottom):
        line = []
        for j in range(left,right):
            values = {grid[y][x] for y in (i,i+1) for x in (j,j+1)}
            line.append(values.pop() if len(values)==1 and values != ink else s.bg)
        out.append(line)
    return out


def _glyph_bands(s,count,width):
    pieces = _pieces(s,1,count)
    if len(s.colors)!=1 or not pieces:
        return None
    out = []
    for grid in pieces:
        if min(len(grid),len(grid[0]))<3:
            return None
        cols = _transpose(grid)
        gaps = (grid[0],grid[-1],cols[0],cols[-1])
        flags = sum(1<<i for i,row in enumerate(gaps) if s.bg in row)
        if any(s.bg in row[1:-1] for row in grid[1:-1]):
            flags |= 16
        out.append([10+flags]*width)
    return out


def _stroke_order(s,size):
    h,w = size
    if not 2 <= len(s.colors) <= h:
        return None
    starts = {}
    for x,pts in s.colors.items():
        i,j = pts[0]
        if len(pts) < 2 or i in starts:
            return None
        if not any(all((r-i)*dx == (c-j)*dy for r,c in pts) for dy,dx in ((1,0),(0,1),(1,1),(1,-1))):
            return None
        starts[i] = x
    return [[s.bg]*w for _ in range(h-len(starts))]+[[starts[i]]*w for i in sorted(starts)]


def _join_paths(s,marker):
    """Pack open paths from left to right, aligning each pair of facing endpoints."""
    parts = sorted(s.objects(4,False),key=lambda p:min(j for i,j in p))
    if not 2 <= len(parts) <= 15:
        return None
    out = [[] for _ in range(s.h)]
    last = None
    prev = -1
    for piece in parts:
        t,l,b,r = _box(piece)
        colors = {s.g[i][j] for i,j in piece}-{marker}
        if len(colors)!=1 or l<=prev or l==r:
            return None
        prev = r
        color, = colors
        path = set(piece)
        ends = sorted((j,i) for i,j in piece if sum((i+dy,j+dx) in path for dy,dx in _STEPS[:4])==1)
        if len(ends)!=2 or ends[0][0]!=l or ends[1][0]!=r:
            return None
        shift = 0 if last is None else last-ends[0][1]
        if t+shift < 0 or b+shift >= s.h:
            return None
        last = ends[1][1]+shift
        for i,row in enumerate(out):
            row.extend(color if (i-shift,j) in path else s.bg for j in range(l,r+1))
    return out


def _restore_layers(s,shape,side):
    """Register visible shapes against a common template, then order by occlusion."""
    above = {}
    stencil = set(shape)
    for color,points in s.colors.items():
        if not len(shape) <= 2*len(points) <= 2*len(shape):
            continue
        i,j = points[0]
        options = []
        for y,x in shape:
            t,l = i-y,j-x
            if not all((r-t,c-l) in stencil for r,c in points):
                continue
            seen = {s.g[r+t][c+l] for r,c in shape if s.inside(r+t,c+l)}
            if s.bg not in seen:
                options.append(seen-{color})
        if len(options)==1:
            above[color] = options[0]
    if len(above)<2 or len(above)*side>30:
        return None
    result = []
    while above:
        visible = [x for x,blockers in above.items() if not blockers]
        if len(visible)!=1:
            return None
        color, = visible
        del above[color]
        for blockers in above.values():
            blockers.discard(color)
        result.extend([[color if (r,c) in stencil else s.bg for c in range(side)] for r in range(side)])
    return result


def _layer_rule(engine,pairs,dims):
    side = dims[0][1]
    if side<2 or any(w!=side or h%w or h<2*w for h,w in dims):
        return
    shapes = set()
    for s,out in pairs:
        for start in range(0,len(out),side):
            tile = _Scene(out[start:start+side],s.bg)
            if len(tile.colors)!=1 or len(tile.ink)<4 or len(tile.ink)>100:
                return
            shapes.add(tuple(tile.ink))
    if len(shapes)==1:
        shape, = shapes
        engine.offer(f'restore overlapping {side}x{side} motifs from front to back', 7,
                     partial(_restore_layers,shape=shape,side=side))


def _segment_layers(s):
    """Read stroke order from intersections inside visible straight segments."""
    if not 2<=len(s.colors)<=9:
        return None
    above = {}
    for color,pts in s.colors.items():
        if len(pts)<2:
            return None
        a,b = min(pts),max(pts)
        dy,dx = b[0]-a[0],b[1]-a[1]
        span = max(abs(dy),abs(dx))
        if dy*dx and abs(dy)!=abs(dx):
            return None
        sy,sx = dy//span,dx//span
        line = [(a[0]+k*sy,a[1]+k*sx) for k in range(span+1)]
        if not set(pts)<=set(line):
            return None
        cover = {s.g[y][x] for y,x in line}
        if s.bg in cover:
            return None
        above[color] = cover-{color}
    order = []
    while above:
        visible = [x for x,cover in above.items() if not cover]
        if len(visible)!=1:
            return None
        top, = visible
        order.append(top)
        del above[top]
        for cover in above.values():
            cover.discard(top)
    return [order[::-1]]


def _panel_changes(s,vertical):
    parts = _pieces(s,2 if vertical else 1,1 if vertical else 2)
    if not parts:
        return None
    result = []
    for a,b in zip(*parts):
        row = []
        for x,y in zip(a,b):
            if x!=y and s.bg not in (x,y):
                return None
            row.append(x if x==y else 10 if x==s.bg else 11)
        result.append(row)
    return result


def _header(s):
    if s.h<3 or not s.ink or not any(c!=s.bg for c in s.g[0]):
        return None
    if any(x!=s.bg for row in s.g[1:] for x in row[1:]):
        return None
    return s.g[:2]+[[10 if x!=s.bg else s.bg for x in s.g[0]]]


def _cropped_product(s):
    if not s.ink:
        return None
    tile = _Scene(_crop(s.g,s.bounds),s.bg)
    h,w = int(tile.h**.5),int(tile.w**.5)
    if h*h!=tile.h or w*w!=tile.w:
        return None
    reduced = _Scene([row[::w] for row in tile.g[::h]],s.bg)
    if _resize(reduced,h,w,'stretch') == tile.g:
        return _self_tile(reduced,False)


def _stack_boxes(s):
    if len(s.colors)<2:
        return None
    layers = []
    for x,pts in s.colors.items():
        t,l,b,r = _box(pts)
        h,w = b-t+1,r-l+1
        if any(s.bg in row for row in _crop(s.g,(t,l,b,r))):
            return None
        layers.append((h*w,h,w,x))
    layers.sort(reverse=True)
    if len({area for area,_,_,_ in layers})!=len(layers):
        return None
    _,h,w,_ = layers[0]
    out = [[s.bg]*w for _ in range(h)]
    for _,ny,nx,x in layers:
        if ny>h or nx>w:
            return None
        for row in out[:ny]:
            row[:nx] = [x]*nx
    return out


def _center_rings(s):
    """Center nested square fragments after completing edge-clipped corners by reflection."""
    if len(s.colors)<2:
        return None
    rings = {}
    for x,pts in s.colors.items():
        t,l,b,r = _box(pts)
        n = max(b-t,r-l)+1
        if n in rings or not n%2:
            return None
        options = set()
        for top in {t,b-n+1}:
            for left in {l,r-n+1}:
                points = set()
                for i,j in pts:
                    y,z = i-top,j-left
                    if y not in (0,n-1) and z not in (0,n-1):
                        break
                    points.update((a,c) for a in (y,n-1-y) for c in (z,n-1-z))
                else:
                    options.add(frozenset(points))
        if len(options)!=1:
            return None
        rings[n] = x,options.pop()
    size = max(rings)
    out = [[s.bg]*size for _ in range(size)]
    for n,(x,points) in rings.items():
        offset = (size-n)//2
        for i,j in points:
            out[i+offset][j+offset] = x
    return out


def _clipped_rings(s):
    """Fit consecutive odd rings, including corners clipped along both axes."""
    if len(s.colors)<2:
        return None
    first = 1 if any(len(p)==1 for p in s.colors.values()) else 3
    size = first+2*(len(s.colors)-1)
    options = []
    for color,pts in s.colors.items():
        t,l,b,r = _box(pts)
        visible = set(pts)
        choices = []
        for n in range(first,size+1,2):
            if n<=max(b-t,r-l) or (n==1)!=(len(pts)==1):
                continue
            for reach in range(1 if n==1 else 2,n//2+2):
                ends = {offset for k in range(reach) for offset in (k,n-1-k)}
                shape = {(i,j) for i in ends for j in (0,n-1)}
                shape |= {(j,i) for i,j in shape}
                if len(shape)<len(pts):
                    continue
                if not any({(a+i,c+j) for i,j in shape if s.inside(a+i,c+j)}==visible
                           for a in {t,b-n+1} for c in {l,r-n+1}):
                    continue
                offset = (size-n)//2
                cells = [((i+offset)*size+j+offset,color) for i,j in shape]
                choices.append((sum(1<<k for k,x in cells),cells))
        if not choices:
            return None
        options.append(choices)
    return _unique_packing(options,size,size,s.bg)


def _crosshairs(s):
    """Find the largest two-color patch with a solid rim, then project interior dots."""
    if min(s.h,s.w)<4 or len({v for row in s.g for v in row})<4:
        return None
    best = 0
    result = None
    # Bit masks keep the search bounded even on nearly uniform 30x30 grids.
    masks = {}
    for i,row in enumerate(s.g):
        for j,x in enumerate(row):
            masks.setdefault(x,[0]*s.h)[i] |= 1<<j
    full = (1<<s.w)-1
    for x,lines in masks.items():
        rims = {i for i,m in enumerate(lines) if m & (m>>1) & (m>>2) & (m>>3)}
        if len(rims)<2:
            continue
        for t in sorted(rims):
            clear = lines[t]
            allowed = {dot:clear for dot in masks if dot!=x}
            for b in range(t+1,s.h):
                clear &= lines[b]
                if clear.bit_count()<2:
                    break
                for dot in allowed:
                    allowed[dot] &= lines[b] | masks[dot][b]
                if b-t<3 or b not in rims or (b-t+1)*s.w<best:
                    continue
                for dot,cols in allowed.items():
                    run = cols & lines[b]
                    if not run & ~clear:
                        continue
                    while run:
                        first = run & -run
                        span = ((run+first)^run) & run & full
                        run ^= span
                        ends = span & clear
                        if not ends or not span & ~clear:
                            continue
                        l,r = (ends & -ends).bit_length()-1,ends.bit_length()-1
                        area = (b-t+1)*(r-l+1)
                        if r-l<3 or area<best:
                            continue
                        patch = _Scene(_crop(s.g,(t,l,b,r)),x)
                        if not patch.ink:
                            continue
                        ys,xs = map(set,zip(*patch.ink))
                        out = [[dot if i in ys or j in xs else x for j in range(patch.w)] for i in range(patch.h)]
                        result = None if area==best and result!=out else out
                        best = area
    return result


def _cross_count(s,color):
    pieces = s.objects(4,False)
    if not 2 <= len(pieces) <= 12 or color not in s.colors:
        return None
    scores = []
    for part in pieces:
        t,l,b,r = _box(part)
        if len(part)!=(b-t+1)*(r-l+1):
            return None
        count = sum(s.g[i][j]==color and all(s.g[i+dy][j+dx]==color for dy,dx in _STEPS[:4])
                    for i in range(t+1,b) for j in range(l+1,r))
        scores.append(count)
    peak = max(scores)
    if peak and scores.count(peak)==1:
        return _crop(s.g,_box(pieces[scores.index(peak)]))


def _orient_by_landmarks(s):
    parts = s.objects(4,False)
    if len(parts)<2 or len(s.colors)<3:
        return None
    largest = max(parts,key=len)
    t,l,b,r = _box(largest)
    if len(largest)!=(b-t+1)*(r-l+1):
        return None
    rest = [p for part in parts if part is not largest for p in part]
    if len(rest)<3 or len(rest)>9:
        return None
    y,x,_,_ = _box(rest)
    markers = {s.g[i][j]:(i-y,j-x) for i,j in rest}
    if len(markers)!=len(rest):
        return None
    matches = []
    tile = _crop(s.g,(t,l,b,r))
    for _,transform in _GEOMETRY:
        g = transform(tile)
        points = [(i,j) for i,row in enumerate(g) for j,v in enumerate(row) if v in markers]
        if len(points)!=len(rest):
            continue
        top,left,_,_ = _box(points)
        if all(markers[g[i][j]]==(i-top,j-left) for i,j in points):
            matches.append(g)
    if len(matches)==1:
        return matches[0]


def _analogy(s):
    """Transfer the pairwise palette correspondence from two equivalent panels."""
    def ranges(lines):
        active = []
        for i,line in enumerate(lines):
            if any(x!=s.bg for x in line):
                if not active or i>active[-1][-1]+1:
                    active.append([])
                active[-1].append(i)
        return active
    rows,cols = ranges(s.g),ranges(zip(*s.g))
    if not rows or len(cols)!=3 or len({len(col) for col in cols})!=1:
        return None
    out = [[s.bg]*len(cols[0]) for _ in s.g]
    for band in rows:
        parts = [[[s.g[i][j] for j in col] for i in band] for col in cols]
        palettes = [{x for row in p for x in row} for p in parts]
        if any(s.bg in colors for colors in palettes):
            return None
        options = []
        for a,b,c in permutations(range(3)):
            if palettes[a]!=palettes[b] or palettes[c]==palettes[b]:
                continue
            table = {}
            if any(table.setdefault(x,y)!=y for line,other in zip(parts[a],parts[c]) for x,y in zip(line,other)):
                continue
            if len(set(table.values()))!=len(table):
                continue
            options.append([[table[x] for x in line] for line in parts[b]])
        if not options or any(g!=options[0] for g in options):
            return None
        out[band[0]:band[-1]+1] = options[0]
    return out


def _bar_region(s):
    rows,cols = ([i for i,row in enumerate(g) if s.bg not in row] for g in (s.g,zip(*s.g)))
    if len(rows)!=2 or len(cols)!=2:
        return None
    t,b = rows
    l,r = cols
    if min(b-t,r-l)<2:
        return None
    out = _crop(s.g,(t,l,b,r))
    for i in range(1,b-t):
        for j in range(1,r-l):
            x = s.g[t+i][l+j]
            if x==s.bg:
                continue
            for dy,dx in _STEPS[:4]:
                if out[0 if dy<0 else b-t if dy else i][0 if dx<0 else r-l if dx else j]!=x:
                    continue
                y,z = i+dy,j+dx
                while 0<y<b-t and 0<z<r-l:
                    if out[y][z] not in (s.bg,x):
                        return None
                    out[y][z] = x
                    y,z = y+dy,z+dx
    return out


def _next_runs(grids,bg=None):
    """Infer the next frame when each run changes length by a constant step."""
    out = []
    for lines in zip(*grids):
        runs = [[(x,len(list(group))) for x,group in groupby(row)] for row in lines]
        if bg is not None:
            # A translation from an edge starts with a zero-width margin.
            for row in runs:
                if row[0][0]!=bg:
                    row.insert(0,(bg,0))
                if row[-1][0]!=bg:
                    row.append((bg,0))
        if any(len(a)!=len(runs[0]) for a in runs):
            return None
        line = []
        for records in zip(*runs):
            colors,lengths = zip(*records)
            if len(set(colors))!=1:
                return None
            step = lengths[1]-lengths[0]
            if any(b-a!=step for a,b in zip(lengths,lengths[1:])) or lengths[-1]+step<0:
                return None
            line.extend([colors[0]]*(lengths[-1]+step))
        out.append(line)
    return out


def _grow_series(frames, base, bg):
    """Complete a periodic strip that lengthens by equal steps in each panel."""
    if len(frames) < 3:
        return None
    origins, lengths, strips = set(), [], []
    for frame in frames:
        cells = [(r, c) for r, row in enumerate(frame) for c, v in enumerate(row) if v != base[r][c]]
        if not cells:
            return None
        top, left, bottom, right = _box(cells)
        height = bottom - top + 1
        if len(cells) != height * (right-left+1):
            return None
        origins.add((top, left, right))
        lengths.append(height)
        strips.append([line[left:right+1] for line in frame[top:bottom+1]])
    step = lengths[1]-lengths[0]
    if len(origins) != 1 or step <= 0 or any(b-a != step for a,b in zip(lengths,lengths[1:])):
        return None
    top, left, right = origins.pop()
    end = top + lengths[-1] + step
    if end > len(base) or any(v != bg for row in base[top:end] for v in row[left:right+1]):
        return None
    # Require two observations of every phase and two full cycles of its
    # growing motif. Matching prefixes alone are insufficient evidence.
    for cycle in range(1, len(strips)//2+1):
        if any(b[:len(a)] != a for a,b in zip(strips,strips[cycle:])):
            continue
        source = strips[-cycle]
        period = next((d for d in range(1, len(source)//2+1) if source[d:] == source[:-d]), None)
        if period is None:
            continue
        out = [row[:] for row in base]
        for r in range(top, end):
            out[r][left:right+1] = source[(r-top) % period]
        return out


def _extrapolate(g, bg):
    """Infer the panel count, retaining only an unambiguous continuation."""
    options = []
    for count in range(3, len(g)+1):
        n, rem = divmod(len(g), count)
        if rem:
            continue
        *frames, base = [g[r:r+n] for r in range(0, len(g), n)]
        if frames[0] == frames[1] or any(z != bg and z != x for frame in frames
                for a,b in zip(frame,base) for x,z in zip(a,b)):
            continue
        for transpose in (False, True):
            rows = list(map(_transpose, frames)) if transpose else frames
            canvas = _transpose(base) if transpose else base
            frame = _next_runs(rows, bg) or _grow_series(rows, canvas, bg)
            if not frame or any(x != bg and x != y for u,v in zip(canvas,frame) for x,y in zip(u,v)):
                continue
            result = _transpose(frame) if transpose else frame
            if result not in options:
                options.append(result)
                if len(options) > 1:
                    return None
    if options:
        return options[0]


def _advance(s,vertical,framed):
    if vertical is None:
        options = []
        for axis in (True,False):
            result = _advance(s,axis,framed)
            if result and result not in options:
                options.append(result)
        if len(options)==1:
            return options[0]
        return None
    g = _transpose(s.g) if vertical else s.g
    if framed:
        edges = [i for i,row in enumerate(zip(*g)) if len(set(row))==1 and row[0]==g[0][0]]
        if len(edges)<3 or edges[0]!=0 or edges[-1]!=len(g[0])-1:
            return None
        if len({b-a for a,b in zip(edges,edges[1:])})!=1:
            return None
        border = g[0][0]
        if len(g)<3 or edges[1]<2 or any(c!=border for row in (g[0],g[-1]) for c in row):
            return None
        frames = [_local_scene([row[a+1:b] for row in g[1:-1]]) for a,b in zip(edges,edges[1:])]
        if not all(frames) or len({q.bg for q in frames})!=1:
            return None
        motif = _crop(frames[0].g,frames[0].bounds)
        if any(_crop(q.g,q.bounds)!=motif for q in frames[1:]):
            return None
        steps = {(b.bounds[0]-a.bounds[0],b.bounds[1]-a.bounds[1]) for a,b in zip(frames,frames[1:])}
        if len(steps)!=1:
            return None
        dy,dx = steps.pop()
        last = frames[-1]
        interior = last.canvas(blank=True)
        for y,x in last.ink:
            if not last.inside(y+dy,x+dx):
                return None
            interior[y+dy][x+dx] = last.g[y][x]
        edge = [border]*(last.w+2)
        out = [edge]+[[border]+row+[border] for row in interior]+[edge[:]]
        return _transpose(out) if vertical else out
    frame = _extrapolate(g, s.bg)
    if frame:
        return _transpose(frame) if vertical else frame


def _local_scene(g):
    modes = Counter(x for row in g for x in row).most_common(2)
    if len(modes)==2 and modes[0][1]!=modes[1][1]:
        return _Scene(g,modes[0][0])


def _match_stamps(s):
    """Try both panel orientations. Keep a match only when the marks determine the layout."""
    options = []
    for ny,nx in ((1,2),(2,1)):
        g = _match_parts(_pieces(s,ny,nx))
        if g and g not in options:
            options.append(g)
    if len(options)==1:
        return options[0]


def _match_parts(parts):
    if not parts:
        return None
    panels = [_local_scene(g) for g in parts]
    if not all(panels):
        return None
    dest,src = sorted(panels,key=lambda q:len(q.ink))
    if len(src.ink)<=len(dest.ink) or len(dest.ink)>50 or not dest.colors.keys()<=src.colors.keys():
        return None
    fills = src.colors.keys()-dest.colors.keys()
    if not fills:
        return None
    weight = max(len(src.colors[c]) for c in fills)
    inks = [c for c in fills if len(src.colors[c])==weight]
    if len(inks)!=1:
        return None
    fill, = inks
    candidates = []
    for piece in src.objects(4,False):
        t,l,b,r = _box(piece)
        if len(piece)!=(b-t+1)*(r-l+1):
            return None
        marks = [(i,j) for i,j in piece if src.g[i][j]!=fill]
        if not marks:
            continue
        i,j = marks[0]
        for y,x in dest.colors.get(src.g[i][j],()):
            dy,dx = y-i,x-j
            if not dest.inside(t+dy,l+dx) or not dest.inside(b+dy,r+dx):
                continue
            if all(dest.g[a+dy][c+dx]==(dest.bg if src.g[a][c]==fill else src.g[a][c]) for a,c in piece):
                cells = frozenset((a+dy,c+dx) for a,c in piece)
                candidates.append((cells,frozenset((a+dy,c+dx) for a,c in marks)))
                if len(candidates)>100:
                    return None
    by_point = {p:set() for p in dest.ink}
    for cells,marks in candidates:
        for p in marks:
            by_point[p].add((cells,marks))
    if not all(by_point.values()):
        return None
    answers = set()
    budget = 1000
    def solve(todo,placed):
        nonlocal budget
        if not todo:
            answers.add(placed)
            return
        p = min(todo,key=lambda p:len(by_point[p]))
        for cells,marks in by_point[p]:
            budget -= 1
            if budget<=0 or len(answers)>1:
                return
            if not placed&cells:
                solve(todo-marks,placed|cells)
    solve(set(dest.ink),frozenset())
    if budget>0 and len(answers)==1:
        out = dest.canvas()
        for i,j in answers.pop():
            if out[i][j]==dest.bg:
                out[i][j] = fill
        return out


def _insert_scaled(s):
    """Use matching landmarks to disambiguate rectangular sets of corner markers."""
    options = []
    for points in s.colors.values():
        if len(points)<4:
            continue
        t,l,b,r = _box(points)
        if min(b-t,r-l)<3 or not {(t,l),(t,r),(b,l),(b,r)}<=set(points):
            continue
        out = _register_tile(s,(t,l,b,r))
        if out and out not in options:
            options.append(out)
    if len(options)==1:
        return options[0]


def _register_tile(s,bounds):
    t,l,b,r = bounds
    patches = [(i,j) for i,j in s.ink if not(t<=i<=b and l<=j<=r)]
    corners = {(0,0),(b-t,0),(0,r-l),(b-t,r-l)}
    marks = [(i-t,j-l,s.g[i][j]) for i,j in s.ink
             if t<=i<=b and l<=j<=r and (i-t,j-l) not in corners]
    if not patches or not marks:
        return None
    tile = _Scene(_crop(s.g,_box(patches)),s.bg)
    if len(tile.ink)!=len(patches):
        return None
    result = None
    # A visible landmark is a complete enlarged source pixel. Its area must be a multiple of k².
    counts = Counter(v for _,_,v in marks)
    for k in range(min((b-t+1)//tile.h,(r-l+1)//tile.w),0,-1):
        if any(n%(k*k) for n in counts.values()):
            continue
        scaled = _resize(tile,k,k,'stretch')
        for y in range(b-t-k*tile.h+2):
            for x in range(r-l-k*tile.w+2):
                if not all(0<=i-y<k*tile.h and 0<=j-x<k*tile.w and scaled[i-y][j-x]==v for i,j,v in marks):
                    continue
                if len({((i-y)//k,(j-x)//k) for i,j,v in marks})*k*k!=len(marks):
                    continue
                if any(0<=i-y<k*tile.h and 0<=j-x<k*tile.w and scaled[i-y][j-x]!=s.bg
                       for i,j in corners):
                    continue
                out = _crop(s.g,bounds)
                for i,row in enumerate(scaled,y):
                    for j,c in enumerate(row,x):
                        if c!=s.bg:
                            out[i][j] = c
                if result and out!=result:
                    return None
                result = out
        if result:
            return result
    return result


def _legend_above(s):
    dividers = [i for i,row in enumerate(s.g) if len(set(row))==1 and row[0]!=s.bg]
    if len(dividers)!=1 or not 0<dividers[0]<s.h-1:
        return None
    i = dividers[0]
    return _Scene(s.g[:i],s.bg),_Scene(s.g[i+1:],s.bg)


def _direction_legend(s):
    pieces = _legend_above(s)
    if not pieces:
        return None
    key,base = pieces
    if len(key.colors)!=3 or len(base.colors)!=1:
        return None
    boxes = sorted((_box(pts) for pts in key.colors.values()),key=lambda box:box[1])
    if any(a[3]>=b[1] for a,b in zip(boxes,boxes[1:])):
        return None
    first,arrow,last = [_crop(key.g,box) for box in boxes]
    if _crop(base.g,base.bounds)!=first or len(arrow)<2:
        return None
    top,bot = [sum(x!=s.bg for x in line) for line in (arrow[0],arrow[-1])]
    if top==bot:
        return None
    t,l,b,r = base.bounds
    start = b+1 if top>bot else t-len(last)
    if start<0 or start+len(last)>base.h or r-l+1!=len(last[0]):
        return None
    out = base.canvas()
    for i,row in enumerate(last,start):
        out[i][l:r+1] = row
    return out


def _block_legend(s):
    pieces = _legend_above(s)
    if not pieces:
        return None
    key,base = pieces
    stamps = {}
    for part in key.objects(4,True):
        if len(part)==1:
            continue
        t,l,b,r = _box(part)
        if (b-t+1)*(r-l+1)!=len(part) or (b-t)%2 or (r-l)%2:
            return None
        labels = [key.g[i][(l+r)//2] for i in range(b+1,key.h) if key.g[i][(l+r)//2]!=s.bg]
        if len(labels)!=1 or labels[0] in stamps:
            return None
        stamps[labels[0]] = (b-t)//2,(r-l)//2,key.g[t][l]
    if not base.ink or not base.colors.keys()<=stamps.keys():
        return None
    out = base.canvas(blank=True)
    for i,j in base.ink:
        dy,dx,x = stamps[base.g[i][j]]
        for y in range(max(0,i-dy),min(base.h,i+dy+1)):
            for z in range(max(0,j-dx),min(base.w,j+dx+1)):
                if out[y][z] not in (s.bg,x):
                    return None
                out[y][z] = x
    return out


def _compass_tiles(s):
    """Place nine intact tiles according to which edges their accents touch."""
    n = isqrt(len(s.ink)//9)
    if not 2<=n<=10 or len(s.ink)!=9*n*n:
        return None
    pending = set(s.ink)
    tiles = []
    for _ in range(9):
        y,x = min(pending)
        cells = {(i,j) for i in range(y,y+n) for j in range(x,x+n)}
        if not cells<=pending:
            return None
        pending.difference_update(cells)
        tiles.append(_crop(s.g,(y,x,y+n-1,x+n-1)))
    centers = {g[0][0] for g in tiles if all(c==g[0][0] for row in g for c in row)}
    if len(centers)!=1:
        return None
    center, = centers
    slots = {}
    for tile in tiles:
        def axis(lines):
            ends = [any(c!=center for c in lines[i]) for i in (0,-1)]
            return 1+ends[1]-ends[0]
        key = axis(tile),axis(_transpose(tile))
        if key in slots:
            return None
        slots[key] = tile
    return [[slots[i//n,j//n][i%n][j%n] for j in range(3*n)] for i in range(3*n)]


def _unique_packing(options,h,w,fill):
    """Accept one minimum-cost grid. Interchanging identical pieces is immaterial."""
    if not options or not all(options) or len(options)>16:
        return None
    rows = [fill]*(h*w)
    ordered = sorted(options,key=len)
    budget = 6000
    solutions = set()
    best = None
    def place(k,occupied,cost):
        nonlocal budget,best
        if best is not None and (cost>best or cost==best and len(solutions)>1):
            return
        if k==len(ordered):
            if best is None or cost<best:
                best = cost
                solutions.clear()
            solutions.add(bytes(rows))
            return
        for choice in ordered[k]:
            budget -= 1
            if budget<=0 or best==0 and len(solutions)>1:
                return
            mask,cells = choice[:2]
            if occupied&mask:
                continue
            for idx,color in cells:
                rows[idx] = color
            place(k+1,occupied|mask,cost+(choice[2] if len(choice)>2 else 0))
            for idx,_ in cells:
                rows[idx] = fill
    place(0,0,0)
    if budget>0 and len(solutions)==1:
        grid = solutions.pop()
        return [list(grid[i:i+w]) for i in range(0,len(grid),w)]


def _rotations(tile):
    seen = set()
    for _ in range(4):
        key = tuple(map(bytes,tile))
        if key not in seen:
            seen.add(key)
            yield tile
        tile = _transpose(tile[::-1])


def _pack_fragments(s,size,fill,rotate):
    h,w = size
    area = len(s.ink)
    if fill not in s.colors or area>64:
        return None
    if h*w!=area:
        # Only extrapolate a compact rectangle when the fitted size was itself compact.
        def compact(n):
            a = next(d for d in range(isqrt(n),0,-1) if n%d==0)
            return a,n//a
        if tuple(sorted(size))!=compact(h*w):
            return None
        a,b = compact(area)
        if a<2 or b>30 or h==w and a!=b:
            return None
        h,w = (a,b) if h<=w else (b,a)
    pieces = [p for p in s.objects(4,True) if s.g[p[0][0]][p[0][1]]!=fill]
    if not 2<=len(pieces)<=10:
        return None
    options = []
    for p in pieces:
        t,l,b,r = _box(p)
        tile = [[s.bg]*(r-l+1) for _ in range(b-t+1)]
        for i,j in p:
            tile[i-t][j-l] = s.g[i][j]
        choices = []
        for g in _rotations(tile) if rotate and (t==b or l==r) else (tile,):
            marks = [(i*w+j,c) for i,row in enumerate(g) for j,c in enumerate(row) if c!=s.bg]
            for i in range(h-len(g)+1):
                for j in range(w-len(g[0])+1):
                    cells = [(i*w+j+k,c) for k,c in marks]
                    choices.append((sum(1<<k for k,c in cells),cells,int(g!=tile)))
        if not choices:
            return None
        options.append(choices)
    return _unique_packing(options,h,w,fill)


def _hole_tiles(s):
    """Rotate loose tiles to cover precisely the negative space in a panel."""
    pieces = sorted(s.objects(4,False),key=len,reverse=True)
    if not 2<=len(pieces)<=32:
        return None
    top,left,bottom,right = _box(pieces[0])
    board = _Scene(_crop(s.g,(top,left,bottom,right)),s.bg)
    if len(board.colors)!=1:
        return None
    ink, = board.colors
    holes = {(i,j) for i,row in enumerate(board.g) for j,x in enumerate(row) if x==s.bg}
    if not holes or len(s.colors[ink])!=board.h*board.w:
        return None
    options = []
    for piece in pieces[1:]:
        t,l,b,r = _box(piece)
        if top<=t<=b<=bottom and left<=l<=r<=right:
            continue
        if len(piece)!=(b-t+1)*(r-l+1) or len(piece)>100:
            return None
        original = _crop(s.g,(t,l,b,r))
        choices = []
        for g in _rotations(original):
            mask = [(i,j) for i,row in enumerate(g) for j,x in enumerate(row) if x==ink]
            if not mask or len(mask)==len(piece):
                return None
            a,c = mask[0]
            for y,x in holes:
                y,x = y-a,x-c
                if y<0 or x<0 or y+len(g)>board.h or x+len(g[0])>board.w:
                    continue
                if all(((y+i,x+j) in holes)==(v==ink) for i,row in enumerate(g) for j,v in enumerate(row)):
                    cells = [((y+i)*board.w+x+j,v) for i,row in enumerate(g) for j,v in enumerate(row)]
                    choices.append((sum(1<<i for i,_ in cells),cells))
                    if len(choices)>64:
                        return None
        if not choices:
            return None
        options.append(choices)
    return _unique_packing(options,board.h,board.w,ink)


def _odd_frame(s):
    """Find an exceptional framed motif amid sparse noise and repeated distractors."""
    if len(s.colors)!=2:
        return None
    for n in range(min(10,isqrt(len(s.ink)//3)),3,-1):
        motifs = Counter()
        for i,j in s.ink:
            if i+n>s.h or j+n>s.w:
                continue
            c = s.g[i][j]
            if s.g[i][j+n-1]!=c or s.g[i+n-1][j]!=c or s.g[i+n-1][j+n-1]!=c:
                continue
            g = _crop(s.g,(i,j,i+n-1,j+n-1))
            if any(row[0]!=c or row[-1]!=c or s.bg in row for row in g):
                continue
            if any(x!=c for row in (g[0],g[-1]) for x in row) or all(x==c for row in g for x in row):
                continue
            motifs[tuple(map(bytes,g))] += 1
        if len(motifs)==2 and sorted(motifs.values())[0]==1 and sum(motifs.values())>2:
            return [list(row) for row in next(k for k,v in motifs.items() if v==1)]


def _border_key(s):
    """A small grid describes the intersections of marker rows and columns on a larger board."""
    bars = [(j,c[0]) for j,c in enumerate(zip(*s.g)) if len(set(c))==1 and c[0]!=s.bg]
    if len(bars)!=1:
        return None
    j,divider = bars[0]
    halves = [[row[:j] for row in s.g],[row[j+1:] for row in s.g]]
    if min(len(g[0]) for g in halves)<3:
        return None
    keys = [g for g in halves if all(c==divider for c in g[-1])]
    if len(keys)!=1:
        return None
    key = keys[0]
    board = halves[1] if key is halves[0] else halves[0]
    n = next(i for i,row in enumerate(key) if all(c==divider for c in row))
    if n<3 or any(c!=divider for row in key[n:] for c in row):
        return None
    if len({c for row in board for c in row if c!=s.bg})!=1:
        return None
    def indices(lines):
        result = []
        idx = 0
        for line in lines:
            if line[0]!=line[-1]:
                return []
            marked = line[0]!=s.bg
            result.append(idx+marked)
            idx += 2*marked
        return result
    ys,xs = indices(board),indices(zip(*board))
    if not ys or not xs or max(ys)!=n-1 or max(xs)!=len(key[0])-1:
        return None
    if any((c!=s.bg)!=bool(ys[y]%2 or xs[x]%2) for y in (0,len(board)-1)
           for x,c in enumerate(board[y])):
        return None
    return [[key[i][j] for j in xs] for i in ys]


def _period_crop(s):
    """Infer a repeating tile through solid rectangular occluders and return the largest hidden patch."""
    patches = []
    # Any pigment, including the provisional background, may cover the field.
    for x,cells in _Scene(s.g, None).colors.items():
        t,l,b,r = _box(cells)
        if t<b and l<r and len(cells)==(b-t+1)*(r-l+1):
            patches.append((len(cells),x,t,l,b,r))
    if not patches:
        return None
    patches.sort(reverse=True)
    if len(patches)>1 and patches[0][0]==patches[1][0]:
        return None
    hidden = {item[1] for item in patches}
    def period(lines):
        for n in range(1,len(lines)//2+1):
            known = {}
            if all(known.setdefault((i%n,j),x)==x for i,row in enumerate(lines)
                   for j,x in enumerate(row) if x not in hidden):
                return n
    h,w = period(s.g),period(_transpose(s.g))
    if not h or not w:
        return None
    tile = {}
    for i,row in enumerate(s.g):
        for j,x in enumerate(row):
            if x not in hidden and tile.setdefault((i%h,j%w),x)!=x:
                return None
    if len(tile)!=h*w or len(set(tile.values()))<2:
        return None
    _,_,t,l,b,r = patches[0]
    return [[tile[i%h,j%w] for j in range(l,r+1)] for i in range(t,b+1)]


def _cycle_glyphs(s,n):
    """Shift the final row's glyphs one column to the left, preserving the column colors."""
    if (s.h-1)%(n+1) or (s.w+1)%(n+1) or s.w<2*n+1 or s.h<n+2:
        return None
    if any(c!=s.bg for i,row in enumerate(s.g) for j,c in enumerate(row) if i%(n+1)==0 or j%(n+1)==n):
        return None
    glyphs = []
    colors = []
    for j in range(0,s.w,n+1):
        palette = {c for row in s.g for c in row[j:j+n] if c!=s.bg}
        if len(palette)!=1:
            return None
        colors.append(palette.pop())
        glyphs.append([row[j:j+n] for row in s.g[-n-1:-1]])
    out = [[s.bg]*s.w for _ in range(n)]
    for k,ink in enumerate(colors):
        j = k*(n+1)
        for i,row in enumerate(glyphs[(k+1)%len(glyphs)]):
            out[i][j:j+n] = [ink if x!=s.bg else s.bg for x in row]
    return out


def _shape_table(s):
    """Tabulate shape congruence in the order of the vertical color key."""
    key = [row[-1] for row in s.g if row[-1]!=s.bg]
    if not 2<=len(key)<=9 or len(key)!=len(set(key)) or set(key)!=set(s.colors):
        return None
    shapes = []
    for color in key:
        cells = [(i,j) for i,j in s.colors[color] if j<s.w-1]
        if not cells:
            return None
        t,l,b,r = _box(cells)
        g = [[int(v==color) for v in row[l:r+1]] for row in s.g[t:b+1]]
        shapes.append(min(tuple(map(bytes,fn(g))) for _,fn in _GEOMETRY))
    side = 3*len(key)+2
    out = [[s.bg]*side for _ in range(side)]
    for i,x in enumerate(key,1):
        for j in range(len(key)+1):
            if i==j:
                continue
            label = x if j==0 else 10+int(shapes[i-1]==shapes[j-1])
            for a in (0,1):
                for b in (0,1):
                    out[3*i+a][3*j+b] = out[3*j+b][3*i+a] = label
    return out


def _ladder_chart(s,width):
    """Chart rung counts per platform and the highest platform reachable from the bottom."""
    bars = [(i,row[0]) for i,row in enumerate(s.g) if len(set(row))==1 and row[0]!=s.bg]
    if len(bars)<3 or len(set(c for i,c in bars))!=len(bars):
        return None
    extra = set(s.colors)-{c for i,c in bars}
    if len(extra)!=1 or len(s.colors[next(iter(extra))])!=1:
        return None
    marker, = extra
    out = []
    first = 0
    for k,((i,c),(j,_)) in enumerate(zip(bars,bars[1:])):
        rails = [[x for x,pixel in enumerate(row) if pixel==c] for row in s.g[i+1:j]]
        rungs = sum(len(xs)==3 for xs in rails)
        if rungs>width-2 or any(len(xs) not in (0,2,3) for xs in rails):
            return None
        if not rails or not all(rails):
            first = k+1
        out.append([c]*rungs+[s.bg]*(width-2-rungs)+[bars[-1][1],s.bg])
    if first<len(out):
        out[first][-1] = marker
    return out


def _tee_counts(s):
    """Encode the two orientations of a T tetromino as pips in two adjacent panels."""
    if len(s.colors)!=1:
        return None
    counts = [0,0]
    for piece in s.objects(4,False):
        t,l,b,r = _box(piece)
        if len(piece)!=4 or b!=t+1 or r!=l+2:
            return None
        if (t,l+1) not in piece or (b,l+1) not in piece or ((t,l) in piece)!=((t,r) in piece):
            return None
        counts[int((t,l) in piece)] += 1
    if max(counts)>4:
        return None
    out = [[s.bg]*6 for _ in range(3)]
    for k,n in enumerate(counts):
        for index in range(n):
            out[2*(index%2)][3*k+2*(index//2)] = 10+k
    return out


def _object_histogram(s,palette):
    if s.bg in palette or not s.colors.keys()<=set(palette) or not s.ink:
        return None
    counts = Counter(s.g[p[0][0]][p[0][1]] for p in s.objects(8,True))
    h = max(counts.values())
    if h<=30:
        return [[c if counts[c]>=i else s.bg for c in palette] for i in range(h,0,-1)]


def _infer_histogram(engine,pairs,dims):
    widths = {w for _,w in dims}
    if len(widths)!=1 or not 2<=dims[0][1]<=9:
        return
    palette = [None]*dims[0][1]
    for s,g in pairs:
        if len(s.colors)<2:
            return
        for j,col in enumerate(zip(*g)):
            colors = set(col)-{s.bg}
            if not colors:
                continue
            if len(colors)!=1:
                return
            color, = colors
            if color not in s.colors or palette[j] not in (None,color):
                return
            palette[j] = color
    if None not in palette and len(set(palette))==len(palette):
        engine.offer(f'chart eight-connected object counts by color in order {palette}', 6,
                     partial(_object_histogram,palette=tuple(palette)))


def _corner_quartet(s,n):
    """Divide the foreground equally between four compact bottom-aligned copies."""
    if len(s.colors)!=1 or len(s.ink)%4 or len(s.ink)>4*n*n:
        return None
    ink, = s.colors
    out = [[s.bg]*(2*n+1) for _ in range(2*n+1)]
    for y in (0,n+1):
        for x in (0,n+1):
            for k in range(len(s.ink)//4):
                out[y+n-1-k//n][x+n-1-k%n] = ink
    return out


def _missing_junctions(s):
    """Crop the rectangle whose four corners interrupt an otherwise complete grid."""
    targets = set()
    cols = _transpose(s.g)
    for c in {x for row in s.g for x in row}:
        rows = [i for i,row in enumerate(s.g) if row.count(c)>=s.w-2]
        lines = [j for j,col in enumerate(cols) if col.count(c)>=s.h-2]
        if len(rows)<2 or len(lines)<2:
            continue
        holes = [(i,j) for i in rows for j in lines if s.g[i][j]!=c]
        if len(holes)!=4:
            continue
        t,l,b,r = _box(holes)
        if not all(i in (t,b) and j in (l,r) for i,j in holes):
            continue
        if sum(s.w-s.g[i].count(c) for i in rows)==4 and sum(s.h-cols[j].count(c) for j in lines)==4:
            targets.add((t,l,b,r))
    if len(targets)==1:
        return _crop(s.g,targets.pop())


def _compact_panels(s):
    """Remove all gutters and surrounding noise from a rectangular array of two-color tiles."""
    locations = {}
    for i,row in enumerate(s.g):
        for j,v in enumerate(row):
            locations.setdefault(v,[]).append((i,j))
    def unit(indices):
        runs = [len(list(g)) for _,g in groupby(enumerate(indices),key=lambda x:x[1]-x[0])]
        return runs[0] if len(runs)>=2 and len(set(runs))==1 else 0
    result = None
    for a,b in combinations(locations.values(),2):
        points = a+b
        ys = sorted({i for i,j in points})
        xs = sorted({j for i,j in points})
        if len(ys)*len(xs)!=len(points) or not 2<=unit(ys)==unit(xs):
            continue
        if result:
            return None
        result = [[s.g[i][j] for j in xs] for i in ys]
    return result


def _frame_lookup(s):
    """Combine the solid swatch, row label and repeated mask in each column of framed cells."""
    line = s.g[0][0]
    bars = [i for i,row in enumerate(s.g) if all(c==line for c in row)]
    if len(bars)<3 or bars[0]!=0 or bars[-1]!=s.h-1:
        return None
    stride = bars[1]
    if stride<4 or bars!=list(range(0,s.h,stride)) or (s.w-1)%stride:
        return None
    headers = []
    for i in bars[:-1]:
        col = {s.g[y][0] for y in range(i+1,i+stride)}
        if len(col)!=1:
            return None
        headers.append(col.pop())
    if len(headers)!=len(set(headers)):
        return None
    n = stride-1
    out = [[line]*(s.w-2) for _ in range(n)]
    for j in range(1,s.w,stride):
        masks = []
        fills = []
        if any(row[j+n]!=line for row in s.g):
            return None
        for i,header in zip(bars,headers):
            g = _crop(s.g,(i+1,j,i+n,j+n-1))
            if any(x!=g[0][0] for row in (g[0],g[-1]) for x in row):
                return None
            if any(row[0]!=g[0][0] or row[-1]!=g[0][0] for row in g):
                return None
            inner = [row[1:-1] for row in g[1:-1]]
            colors = {x for row in inner for x in row}
            if len(colors)==1 and line not in colors:
                fills.append((header,colors.pop()))
            elif len(colors)==2 and line in colors:
                masks.append([[x!=line for x in row] for row in inner])
            else:
                return None
        if len(fills)!=1 or not masks or any(g!=masks[0] for g in masks):
            return None
        edge,ink = fills[0]
        for i,row in enumerate(out):
            row[j-1:j+n-1] = [edge]*n
            if 0<i<n-1:
                row[j:j+n-2] = [ink if x else line for x in masks[0][i-1]]
    return out


def _coded_tiles(s):
    """Decode rectangular cells using a detached dictionary with northwest color tags."""
    if not s.ink:
        return None
    top = s.bounds[0]
    tags = [(j,c) for j,c in enumerate(s.g[top]) if c!=s.bg]
    if len(tags)<2 or len({c for j,c in tags})!=len(tags):
        return None
    # Infer the dictionary's cell size from the bottom row of solid panels.
    # A key's mask can have a blank corner or disconnected components.
    boxes = [_box(p) for p in s.objects(4,False)]
    y,x,i,j = max(boxes,key=lambda p:p[2])
    h,w = i-y+1,j-x+1
    if min(h,w)<2 or y<=top+h+1 or tags[-1][0]+w>=s.w:
        return None
    if any(b-a<w for (a,_),(b,_) in zip(tags,tags[1:])):
        return None
    keys = {tag:[(dy,dx) for dy in range(h) for dx in range(w)
                 if s.g[top+1+dy][col+1+dx]!=s.bg] for col,tag in tags}
    if not all(keys.values()):
        return None
    if sum(map(len,keys.values()))!=sum(top<i<=top+h for i,j in s.ink):
        return None
    panels = [(t,l,b,r) for t,l,b,r in boxes if b>top+h]
    if len(panels)<2 or any(t<=top+h+1 or b-t+1!=h or r-l+1!=w for t,l,b,r in panels):
        return None
    t = min(i for i,j,b,r in panels)
    l = min(j for i,j,b,r in panels)
    b = max(b for i,j,b,r in panels)
    r = max(r for i,j,b,r in panels)
    out = [[s.bg]*(r-l+1) for _ in range(b-t+1)]
    fills = set()
    for y,x,i,j in panels:
        colors = [c for row in s.g[y:i+1] for c in row[x:j+1]]
        labels = [c for c in colors if c in keys]
        fills.update(set(colors)-keys.keys())
        if len(labels)>1 or len(fills)!=1 or s.bg in fills:
            return None
        if labels:
            for dy,dx in keys[labels[0]]:
                out[y-t+dy][x-l+dx] = labels[0]
    return out


def _settle_rings(s):
    """Compress a lattice of outlined boxes and slide each line clockwise from the indicated side."""
    cols = _transpose(s.g)
    edges = [i for i,line in enumerate((s.g[0],cols[-1],s.g[-1],cols[0]))
             if line[0]!=s.bg and len(set(line))==1]
    if len(edges)!=1:
        return None
    side, = edges
    g = s.canvas()
    if side%2:
        for row in g:
            row[-1 if side==1 else 0] = s.bg
    else:
        g[0 if side==0 else -1] = [s.bg]*s.w
    marks = {}
    sizes = set()
    for p in _Scene(g,s.bg).objects(4,True):
        t,l,b,r = _box(p)
        if min(b-t,r-l)<2 or len(p)!=2*(b-t+r-l) or any(t<i<b and l<j<r for i,j in p):
            return None
        sizes.add((b-t,r-l))
        marks[t,l] = g[t][l]
    if len(sizes)!=1 or len(marks)<2:
        return None
    ys,xs = sorted({i for i,j in marks}),sorted({j for i,j in marks})
    tiles = [[marks.get((i,j),s.bg) for j in xs] for i in ys]
    if side%2:
        tiles = _transpose(tiles)
    out = []
    for line in tiles:
        parts = [x for x in line if x!=s.bg]
        blanks = [s.bg]*(len(line)-len(parts))
        out.append(blanks+parts if side<2 else parts+blanks)
    return _transpose(out) if side%2 else out


def _matching_corners(s):
    """Select the motif whose ink matches all four detached corner brackets."""
    brackets = {}
    for p in s.objects(4,True):
        t,l,b,r = _box(p)
        if min(b-t,r-l)<1 or len(p)!=(b-t+r-l+1):
            continue
        for y in (t,b):
            for x in (l,r):
                if all(i==y or j==x for i,j in p):
                    key = s.g[y][x],b-t,r-l,y==b,x==r
                    brackets.setdefault(key,set()).add((y,x))
    matches = []
    for (ink,dy,dx,bottom,right),origin in brackets.items():
        if bottom or right:
            continue
        opposite = brackets.get((ink,dy,dx,True,True),())
        for t,l in origin:
            for b,r in opposite:
                if b-t<=2*dy or r-l<=2*dx:
                    continue
                if (t,r) not in brackets.get((ink,dy,dx,False,True),()):
                    continue
                if (b,l) not in brackets.get((ink,dy,dx,True,False),()):
                    continue
                middle = [(i,j) for i,j in s.ink if t<i<b and l<j<r]
                if middle and all(s.g[i][j]==ink for i,j in middle):
                    matches.append(_crop(s.g,_box(middle)))
    if len(matches)==1:
        return matches[0]


def _dotted_path(s):
    """From a checker beacon follow its single-color dotted line to a terminal block."""
    start = []
    ends = set()
    used = set()
    for i,j in s.ink:
        if not 0<i<s.h-1 or not 0<j<s.w-1:
            continue
        corners = {s.g[i+y][j+x] for y,x in _STEPS[4:]}
        edges = {s.g[i+y][j+x] for y,x in _STEPS[:4]}
        if len(corners)!=1 or len(edges)!=1 or s.bg in corners|edges:
            continue
        if s.g[i][j] in corners and edges!=corners:
            start.append((i,j))
        elif corners==edges and s.g[i][j] not in corners:
            ends.add((i,j))
        else:
            continue
        used.update((i+y,j+x) for y in (-1,0,1) for x in (-1,0,1))
    if len(start)!=1 or not ends:
        return None
    dots = set(s.ink)-used
    def neighbors(i,j):
        return {(i+2*y,j+2*x) for y,x in _STEPS[:4]}
    todo = list(neighbors(*start[0])&dots)
    if len(todo)!=1:
        return None
    y,x = todo[0]
    color = s.g[y][x]
    hits = set()
    while todo:
        p = todo.pop()
        if p not in dots:
            continue
        dots.remove(p)
        adjacent = neighbors(*p)
        hits.update(adjacent&ends)
        todo.extend((i,j) for i,j in dots&adjacent if s.g[i][j]==color)
    if len(hits)==1:
        y,x = hits.pop()
        return _crop(s.g,(y-1,x-1,y+1,x+1))


def infer_samples(engine,pairs,dims):
    _layer_rule(engine,pairs,dims)
    if all(h==1 and w==len(s.colors) for (s,_),(h,w) in zip(pairs,dims)):
        engine.offer('order clipped straight strokes from back to front', 5, _segment_layers)
    if set(dims)=={(3,6)}:
        engine.offer('summarize opposing T shapes in corner pips', 6, _tee_counts,
                     recolor='marks',mask='occupancy')
    if all(h <= s.h and w <= s.w for (s,_),(h,w) in zip(pairs,dims)):
        _infer_histogram(engine,pairs,dims)
        if all(h==w==3*len(s.colors)+2 for (s,_),(h,w) in zip(pairs,dims)):
            engine.offer('tabulate shape equality under rotations and reflections', 7, _shape_table,
                         recolor='marks',mask='binary')
        if all(h==s.h and w<s.w for (s,_),(h,w) in zip(pairs,dims)):
            engine.offer('transfer panel analogy to another palette', 6, _analogy)
        if all(w==s.w and h<s.h for (s,_),(h,w) in zip(pairs,dims)):
            if len({h for h,w in dims})==1 and dims[0][0]>=2:
                engine.offer('shift final glyph row into preceding columns', 6,
                             partial(_cycle_glyphs,n=dims[0][0]))
            engine.offer('place adjacent motif according to direction key', 6, _direction_legend)
            engine.offer('stamp blocks centered on the marks below their legend', 6, _block_legend)
        if not engine.extra and all((h,w) in ((s.h,s.w//2),(s.h//2,s.w)) for (s,_),(h,w) in zip(pairs,dims)):
            engine.offer('translate stamps by matching marker clusters across panels', 6, _match_stamps)
        if all((h == s.h and s.w % w == 0 and s.w >= 3*w) or (w == s.w and s.h % h == 0 and s.h >= 3*h)
               for (s,_),(h,w) in zip(pairs,dims)):
            engine.offer('infer panel count and direction of a progression', 7,
                         partial(_advance,vertical=None,framed=False))
        for vertical in (False,True):
            if all((w==s.w and h<s.h if vertical else h==s.h and w<s.w)
                   for (s,_),(h,w) in zip(pairs,dims)) and not engine.extra:
                engine.offer(f'extrapolate motion between bordered panels, vertical={vertical}', 6,
                             partial(_advance,vertical=vertical,framed=True))
            if all((h,w)==(s.h//(1 if vertical else 3),s.w//(3 if vertical else 1))
                   for (s,_),(h,w) in zip(pairs,dims)):
                engine.offer(f'extrapolate runs into blank panel, vertical={vertical}', 6,
                             partial(_advance,vertical=vertical,framed=False))
            if all((h,w)==(s.h//(1+vertical),s.w//(2-vertical)) for (s,_),(h,w) in zip(pairs,dims)):
                engine.offer(f'mark changes between panels, vertical={vertical}', 5,
                             partial(_panel_changes,vertical=vertical),recolor='marks',mask='occupancy')
        if all(h==3 and w==s.w for (s,_),(h,w) in zip(pairs,dims)):
            engine.offer('repeat recolored header after a row marker', 5, _header,recolor='marks')
        if all(min(h,w)>=3 for h,w in dims):
            if not engine.extra:
                engine.offer('crop between four interrupted grid crossings', 6, _missing_junctions)
                if all(len({v for row in g for v in row})==2 for s,g in pairs):
                    engine.offer('compact two-color panels after discarding gutters', 6, _compact_panels)
                if all(w==s.w-2 for (s,_),(h,w) in zip(pairs,dims)):
                    engine.offer('combine column mask with solid cell and row tag', 7, _frame_lookup)
            if all(len(s.colors)>=3 for s,_ in pairs):
                engine.offer('paint labeled cells with the shapes of their keys', 7, _coded_tiles)
                engine.offer('compress outlined tiles, slide clockwise from the border', 7, _settle_rings)
            if all(h==w and h%3==0 for h,w in dims):
                engine.offer('sort nine tiles by the position of each accent', 6, _compass_tiles)
            if all(h*w==len(s.colors.get(s.color_roles.get('common'),())) for (s,_),(h,w) in zip(pairs,dims)):
                engine.offer('register loose tiles against holes in a panel', 6, _hole_tiles)
            if all(h==s.h for (s,_),(h,w) in zip(pairs,dims)):
                engine.offer('expand a side legend across marked rows and columns', 6, _border_key)
            if not engine.extra and all(len(s.colors)>=2 for s,_ in pairs):
                engine.offer('recover the largest blocked patch of a periodic field', 6, _period_crop)
            engine.offer('project marks to like-colored bars within their crop', 6, _bar_region)
            engine.offer('insert magnified tile at matching corner-box landmarks', 6, _insert_scaled)
            engine.offer('tile reduced foreground at its own occupied positions', 5, _cropped_product)
            engine.offer('center square fragments after reflecting missing corners', 5, _center_rings)
            if all(h==w and h in (2*len(s.colors)-1,2*len(s.colors)+1)
                   for (s,_),(h,w) in zip(pairs,dims)):
                engine.offer('complete consecutive rings clipped at the image boundary', 6, _clipped_rings)
            engine.offer('orient a panel by its detached landmarks', 5, _orient_by_landmarks)
            if not engine.extra and all(len(s.colors)>=5 for s,_ in pairs):
                engine.offer('extract two-color patch and project interior dots', 6, _crosshairs)
        engine.offer('stack rectangles by decreasing area at upper left', 5, _stack_boxes)
        engine.offer('align components by unique common marker and crop', 5, _align_markers)
        engine.offer('assemble four corners in their observed orientations', 5, _elbows)
        engine.offer('paint a mask using the associated column legend', 5, _column_legend)
        engine.offer('color a mask in blocks by its opposite panel', 5, _quad_legend)
        engine.offer('color inset motif by unique nearest side of the frame', 6, _edge_palette)
        for transpose in (False,True):
            engine.offer(f'crop between two capped lines, transpose={transpose}', 5,
                         partial(_caps,transpose=transpose))
        if all(h==w for h,w in dims):
            if all(4<=h<=10 and len(s.colors)==2 for (s,_),(h,w) in zip(pairs,dims)):
                engine.offer('select the exceptional framed motif in noise', 6, _odd_frame)
            engine.offer('summarize interrupted stripes as a square', 5, _stripe_summary)
        common = set.intersection(*(set(s.colors) for s,_ in pairs))
        if all(h==s.h and w<s.w for (s,_),(h,w) in zip(pairs,dims)):
            engine.offer('join paths by facing endpoints', 5, partial(_join_paths,marker=None))
            for marker in sorted(common):
                engine.offer(f'join paths after replacing {marker} endpoints', 6, partial(_join_paths,marker=marker))
        if all(h*w<=100 for h,w in dims):
            if all(len(s.colors)>=3 and len(s.ink)<s.h*s.w//2 for s,_ in pairs):
                engine.offer('extract shape matching all four corner brackets', 6, _matching_corners)
                if set(dims)=={(3,3)}:
                    engine.offer('follow dotted path from checker beacon', 7, _dotted_path)
            engine.offer('mirror color matrix from irregular blocks with holes', 5, _patch_matrix)
            engine.offer('plot counts of identical tiles excluding grid color', 5, _grid_counts)
            engine.offer('find cells with four equally colored vertices', 5, _vertex_cells)
        if len(set(dims))==1:
            h,w = dims[0]
            if h>=2 and w>=3 and all(len(s.colors)==h+2 for s,_ in pairs):
                engine.offer('count rungs and show the highest accessible platform', 6,
                             partial(_ladder_chart,width=w))
            if h==w and h>=3 and h%2 and all(len(s.colors)==1 for s,_ in pairs):
                engine.offer('redistribute foreground equally into four corners', 6,
                             partial(_corner_quartet,n=h//2))
            if h*w<=64 and all(len(s.ink)==h*w and len(s.colors)>=3 for s,_ in pairs):
                for fill in sorted(common):
                    for rotate in (False,True):
                        engine.offer(f'pack fragments with filler {fill}, rotate bars={rotate}', 7,
                                     partial(_pack_fragments,size=(h,w),fill=fill,rotate=rotate))
            if (h,w)==(3,3) and not engine.extra:
                engine.offer('retain cross and take mode of each quadrant', 5, _cross_modes)
            if h>=2 and w>=2:
                engine.offer('plot strokes by their topmost row', 5, partial(_stroke_order,size=(h,w)))
                if all(s.w//h>=3 and all(len(set(row))==1 for row in out) for s,out in pairs):
                    engine.offer('classify panel openings as horizontal bands', 6,
                                 partial(_glyph_bands,count=h,width=w),recolor='marks',mask='occupancy')
        for color in sorted(common):
            if all(len(s.colors)==2 for s,_ in pairs):
                engine.offer(f'extract rectangular patch with most crosses of {color}', 6,
                             partial(_cross_count,color=color))
            engine.offer(f'extract rectangular patch with most {color}', 3,
                         partial(_most_in_patch,color=color))
    if not all(len(s.colors)==2 for s,_ in pairs):
        return
    inks = {v for s,out in pairs for row in out for v in row if v != s.bg}
    if len(inks) != 1:
        return
    color, = inks
    sizes = set()
    for (s,_),(h,w) in zip(pairs,dims):
        n = len(s.ink)-len(s.colors.get(color,()))
        if color not in s.colors or w%n:
            return
        sizes.add((h,w//n))
    if len(sizes)==1:
        h,w = sizes.pop()
        for y in (0,1):
            for x in (0,1):
                engine.offer(f'repeat {color} stamp of size {h}x{w} per marker, align={y},{x}', 6,
                             partial(_stamp_count,color=color,h=h,w=w,align_y=y,align_x=x))
