"""Compose dimension-changing grid programs. Fit only on complete labeled pairs."""
from collections import Counter
from functools import partial
from math import isqrt

from .grid_layouts import _dims
from .grid_panels import _pieces
from .grid_sampling import infer_samples
from .grid_ranking import simple_fit
from .grid_search import _GEOMETRY, _STEPS, _Scene, _box, _crop, _mirror, _resize, _transpose


def _extend_edges(s):
    if max(s.h, s.w) <= 28:
        return ([[s.bg, *s.g[0], s.bg]] + [[row[0], *row, row[-1]] for row in s.g]
                + [[s.bg, *s.g[-1], s.bg]])


def _offset_halves(s, transpose, reverse):
    g = _transpose(s.g) if transpose else s.g
    if len(g) % 2 or max(s.h, s.w) == 30:
        return None
    middle = len(g)//2
    out = [[10]+row if (r >= middle) != reverse else row+[10] for r, row in enumerate(g)]
    out.insert(middle, [10]*(len(g[0])+1))
    return _transpose(out) if transpose else out


def _frames(s, transform, count, transpose, corner=None):
    if count is None:
        count = len(s.objects(4,False))
        if not count:
            return None
    g = transform(s.g)
    if transpose:
        g = _transpose(g)
    if count*(len(g)+1)+1 > 30 or len(g[0]) > 28:
        return None
    corner = s.bg if corner is None else corner
    edge = [corner] + [10]*len(g[0]) + [corner]
    out = [[10, *line, 10] for line in g]
    out = ([edge]+out)*count + [edge]
    return _transpose(out) if transpose else out


def _borders(engine, pairs):
    if all(_dims(g) == (s.h+2, s.w+2) for s,g in pairs):
        engine.offer('extend each edge one cell, leaving corners blank', 4, _extend_edges)
    if all(_dims(g) == (s.h+1, s.w+1) for s,g in pairs):
        for transpose in (False, True):
            for reverse in (False, True):
                engine.offer(f'split and stagger halves, transpose={transpose}, reverse={reverse}', 5,
                             partial(_offset_halves, transpose=transpose, reverse=reverse), recolor='marks')
    for transpose in (False, True):
        for name, transform in _GEOMETRY:
            counts = set()
            for s, out in pairs:
                h, w = _dims(transform(s.g))
                height, width = _dims(out)
                if transpose:
                    h, w, height, width = w, h, width, height
                n, rem = divmod(height-1, h+1)
                if rem or not n or width != w+2 or (n == 1 and transpose):
                    break
                counts.add(n)
            else:
                if len(counts) == 1:
                    count, = counts
                    label = f'{count} copies'
                elif len(counts) > 1 and all(len(s.objects(4,False)) in counts for s,_ in pairs):
                    count, label = None, 'one copy per object'
                else:
                    continue
                corners = {g[0][0] for _,g in pairs}
                if not engine.extra and len(corners) == 1 and corners != {0}:
                    # A fixed corner pigment need not be the dominant query color.
                    corner, = corners
                    engine.offer(f'{name}, frame {label}, corners={corner}, transpose={transpose}', 6,
                                 partial(_frames, transform=transform, count=count, transpose=transpose,
                                         corner=corner), recolor='marks')
                engine.offer(f'{name}, frame {label}, transpose={transpose}', 6,
                             partial(_frames, transform=transform, count=count, transpose=transpose),
                             recolor='marks')


def _rotor(s):
    """A cropped tile points toward the center. Turn it by 90 degrees on each side."""
    g = _crop(s.g, s.bounds)
    if not g:
        return None
    h, w = _dims(g)
    side = h + 2*w
    if side > 30:
        return None
    out = [[s.bg]*side for _ in range(side)]
    for y, x in ((w, 0), (0, w), (w, w+h), (w+h, w)):
        for i, row in enumerate(g, y):
            out[i][x:x+len(row)] = row
        g = _transpose(g[::-1])
    return out


def _extend(s, transpose, mirror, extent):
    grid = _transpose(s.g) if transpose else s.g
    n = extent(len(grid))
    if not len(grid) < n <= 30:
        return None
    if mirror:
        period = grid + grid[-2:0:-1]
    else:
        p = next((p for p in range(1, len(grid)) if grid[p:] == grid[:-p]), None)
        if not p:
            return None
        period = grid[:p]
    result = [period[i % len(period)] for i in range(n)]
    return _transpose(result) if transpose else result


def _wave_rules(engine, pairs):
    if engine.extra:
        return  # These operations do not use a background.
    for transpose in (False, True):
        src = [(s.h, s.w) for s,_ in pairs]
        dst = [_dims(g) for _,g in pairs]
        if any(a[1-transpose] != b[1-transpose] or a[transpose] >= b[transpose] for a,b in zip(src,dst)):
            continue
        lengths = [a[transpose] for a in src]
        heights = [b[transpose] for b in dst]
        fixed = len(set(heights)) == 1
        if fixed:
            engine.offer(f'extend partial period to {heights[0]}, transpose={transpose}', 4,
                         partial(_extend, transpose=transpose, mirror=False, extent=lambda _: heights[0]),
                         recolor=True)
        # Endpoints are shared between traversals of a reflected sequence.
        if min(lengths) < 2:
            continue
        k = (heights[0]-1)//(lengths[0]-1)
        if all(k*(n-1)+1 == h for n,h in zip(lengths,heights)):
            engine.offer(f'reflect at endpoints, {k} passes, transpose={transpose}', 4,
                         partial(_extend, transpose=transpose, mirror=True, extent=lambda n: k*(n-1)+1),
                         recolor=True)


def _invert_tiles(s, ny, nx):
    if len(s.colors) != 1 or len(s.ink) == s.w*s.h:
        return None
    x, = s.colors
    tile = [[x if v == s.bg else s.bg for v in row] for row in s.g]
    return _resize(_Scene(tile, s.bg), ny, nx, 'tile')


def _inverse_reflection(s, transpose):
    g = _transpose(s.g) if transpose else s.g
    if len(g[0]) > 15:
        return None
    left, right = (any(row[i] != s.bg for row in g) for i in (0, -1))
    if left == right:
        return None
    out = []
    for row in g:
        other = [10 if v == s.bg else s.bg for v in row[::-1]]
        out.append(other+row if left else row+other)
    return _transpose(out) if transpose else out


def _uniform_mask(s):
    if max(s.h,s.w) > 5:
        return None
    rows, cols = ([len(set(row)) == 1 and row[0] != s.bg for row in g] for g in (s.g, zip(*s.g)))
    if any(rows) or any(cols):
        return [[v if a or b else s.bg for b in cols for v in row] for a in rows for row in s.g]


def _stamp_tiles(s, ny, nx, offsets, wrap):
    tiled = _resize(s,ny,nx,'tile')
    if tiled is None:
        return None
    h, w = _dims(tiled)
    out = [row[:] for row in tiled]
    for i,row in enumerate(tiled):
        for j,x in enumerate(row):
            if x == s.bg:
                continue
            for dr, dc in offsets:
                r,c = i+dr,j+dc
                if wrap:
                    r,c = r%h,c%w
                if 0 <= r < h and 0 <= c < w and tiled[r][c] == s.bg:
                    out[r][c] = 10
    return out


def _tiles(engine, pairs, dims):
    if any(h % s.h or w % s.w for (s,_),(h,w) in zip(pairs,dims)):
        return
    factors = {(h//s.h, w//s.w) for (s,_),(h,w) in zip(pairs,dims)}
    if all((s.h*s.h,s.w*s.w) == shape for (s,_),shape in zip(pairs,dims)):
        engine.offer('tile with one copy for each input position', 4, lambda s: _resize(s,s.h,s.w,'tile'))
        engine.offer('tile along solid rows and columns', 5, _uniform_mask)
    if len(factors) != 1:
        return
    ny,nx = factors.pop()
    engine.offer(f'tile inverse of two-color pattern {ny}x{nx}', 4, partial(_invert_tiles,ny=ny,nx=nx))
    if (ny,nx) in ((1,2),(2,1)):
        engine.offer('append inverted reflection to occupied edge', 5,
                     partial(_inverse_reflection,transpose=ny==2),recolor='marks')
    # Only a background change is legal for a stencil laid over a repeated tile.
    if any(not s.ink or any(s.g[i%s.h][j%s.w] not in (v, s.bg)
           for i,row in enumerate(out) for j,v in enumerate(row)) for s,out in pairs):
        return
    if all(_resize(s,ny,nx,'tile') == out for s,out in pairs):
        return
    stencils = [_STEPS[:4], _STEPS[4:], _STEPS, *((d,) for d in _STEPS)]
    for offsets in stencils:
        for wrap in (False, True):
            name = str(offsets[0]) if len(offsets)==1 else ('all' if len(offsets)==8 else
                   'axial' if offsets[0]==_STEPS[0] else 'diagonal')
            engine.offer(f'tile {ny}x{nx}, mark {name} neighbors, wrap={wrap}', 5+wrap,
                         partial(_stamp_tiles, ny=ny, nx=nx, offsets=offsets, wrap=wrap), recolor='marks')


def _product(mask, tile, bg, colorize):
    if len(mask)*len(tile) > 30 or len(mask[0])*len(tile[0]) > 30:
        return None
    return [[(x if colorize else y) if x != bg and y != bg else bg for x in line for y in row]
            for line in mask for row in tile]


def _substitute(s, vertical, scale, key=None):
    if vertical is None:
        if max(s.h,s.w)//2 != min(s.h,s.w):
            return None
        vertical = s.h > s.w
    pieces = _pieces(s, 2 if vertical else 1, 1 if vertical else 2)
    if not pieces:
        return None
    first, second = sorted((_Scene(g,s.bg) for g in pieces), key=lambda q: len(q.colors))
    if len(first.colors) == len(second.colors) == 1 and key is not None:
        if (key in first.colors) == (key in second.colors):
            return None
        if key in second.colors:
            first,second = second,first
    elif len(first.colors) != 1 or len(second.colors) < 2:
        return None
    if scale == 1:
        return _product(second.g, first.g, s.bg, True)
    tile = [row[::scale] for row in second.g[::scale]]
    if _resize(_Scene(tile,s.bg),scale,scale,'stretch') == second.g:
        return _product(first.g, tile, s.bg, False)


def _swatches(s, vertical):
    layouts = [(4,1),(1,4),(2,2)] if vertical is None else [(4,1) if vertical else (1,4)]
    options = []
    for ny,nx in layouts:
        result = _compose_swatches(_pieces(s,ny,nx),s.bg)
        if not result and 4 in (ny, nx):
            result = _separated_swatches(s, ny == 4)
        if result and result not in options:
            options.append(result)
    if len(options)==1:
        return options[0]


def _separated_swatches(s, vertical):
    """Recover four padded panels from their actual full-length dividers."""
    g = _transpose(s.g) if vertical else s.g
    if len(g[0]) < 7:
        return None
    separators = {}
    for j, col in enumerate(zip(*g)):
        if col[0] != s.bg and len(set(col)) == 1:
            separators.setdefault(col[0], []).append(j)
    options = []
    for positions in separators.values():
        if len(positions) != 3:
            continue
        ends = [-1, *positions, len(g[0])]
        if any(b-a < 2 for a, b in zip(ends, ends[1:])):
            continue
        parts = [[line[a+1:b] for line in g] for a,b in zip(ends,ends[1:])]
        # The equal-size parser can align an empty panel with another one.
        # With unequal padding an empty panel has no such registration.
        if any(all(v == s.bg for line in part for v in line) for part in parts):
            continue
        result = _compose_swatches(parts, s.bg)
        if result and result not in options:
            options.append(result)
    if len(options) == 1:
        return _transpose(options[0]) if vertical else options[0]


def _compose_swatches(parts,bg):
    if not parts:
        return None
    panels = [_Scene(p, bg) for p in parts]
    if any(len(p.colors)>1 for p in panels) or not any(p.ink for p in panels[2:]):
        return None
    reference = panels[2].bounds or panels[3].bounds
    base, accent = [_crop(p.g,p.bounds or reference) for p in panels[2:]]
    if any(len({v for row in g for v in row}) != 1 for g in (base, accent)):
        return None
    if _dims(base) != _dims(accent):
        return None
    masks = []
    for p in panels[:2]:
        crop = _crop(p.g,p.bounds or reference)
        if _dims(crop)!=_dims(base):
            if any(q.ink and q.bounds!=reference for q in panels[2:]):
                return None
            if reference[2] >= p.h or reference[3] >= p.w:
                return None
            crop = _crop(p.g,reference)
            if sum(x!=bg for row in crop for x in row)!=len(p.ink):
                return None
        masks.append(crop)
    tile,mask = masks
    out = _product(mask,tile,bg,False)
    if out:
        return [[base[0][0] if x != bg else accent[0][0] for x in row] for row in out]


def _rulings(s, size):
    if len(s.colors) != 1 or len(s.ink) != s.h*s.w:
        return None
    h,w = size
    return [[s.g[0][0] if (r+1)%(s.h+1) == 0 or (c+1)%(s.w+1) == 0 else s.bg
             for c in range(w)] for r in range(h)]


def _lattice(s, size, gap):
    """Magnify a sparse, regularly spaced diagram, joining adjacent identical cells."""
    if s.h%2 == 0 or s.w%2 == 0 or not s.ink or any(r%2 == 0 or c%2 == 0 for r,c in s.ink):
        return None
    h,w = size
    dy,ry = divmod(h-gap, s.h//2)
    dx,rx = divmod(w-gap, s.w//2)
    if ry or rx or min(dy,dx) <= gap:
        return None
    out = [[s.bg]*w for _ in range(h)]
    previous = set()
    for r,line in enumerate(s.g[1::2]):
        cells = line[1::2]
        current = set()
        start = 0
        while start < len(cells):
            color = cells[start]
            end = start+1
            while end < len(cells) and cells[end] == color:
                end += 1
            if color != s.bg:
                run = start,end,color
                current.add(run)
                top = r*dy + (0 if run in previous else gap)
                left,right = start*dx+gap,end*dx
                for y in range(top,(r+1)*dy):
                    out[y][left:right] = [color]*(right-left)
            start = end
        previous = current
    return out


def _corner_triangle(s, size, scale):
    if len(s.colors) != 1 or s.h != s.w:
        return None
    top,left,bottom,right = s.bounds
    if not (bottom-top == right-left > 0 and len(s.ink) == 2*(right-left)+1):
        return None
    h,w = size
    side = (right-left+1)*scale
    if side > min(h,w):
        return None
    corners = [(r,c) for r in (0,s.h-1) for c in (0,s.w-1) if all(i==r or j==c for i,j in s.ink)]
    if len(corners) != 1:
        return None
    (r,c), = corners
    color, = s.colors
    out = [[color if i+j == side-1 or (i*j == 0 and i+j < side) else s.bg
            for j in range(w)] for i in range(h)]
    if r:
        out.reverse()
    return _mirror(out) if c else out


def _diagonal_fan(s, transpose):
    if (s.w if transpose else s.h) != 1 or not s.ink:
        return None
    n = len(s.ink)*max(s.h,s.w)
    if n > 30:
        return None
    out = [[s.bg]*n for _ in range(n)]
    for r,c in s.ink:
        for i in range(n-r-c):
            out[n-1-i][r+c+i] = s.g[r][c]
    return _transpose(out) if transpose else out


def _traces(s, flip, limited):
    if max(s.h,s.w) > 15:
        return None
    out = [[s.bg]*(2*s.w) for _ in range(2*s.h)]
    for r,c in s.ink:
        x = s.g[r][c]
        c = s.w-1-c if flip else c
        length = min(2*s.h-r,2*s.w-c)
        if limited:
            length = min(length,min(s.h,s.w)+1)
        for t in range(length):
            if out[r+t][c+t] not in (s.bg,x):
                return None
            out[r+t][c+t] = x
    return _mirror(out) if flip else out


def _continue_diagonal(s, factor, flip):
    """Extend a repeated slanted motif, retaining the phase of clipped boundary cells."""
    if flip is None:
        a,b = (_continue_diagonal(s, factor, reflect) for reflect in (False,True))
        return None if a and b and a != b else a or b
    h,w = s.h*factor,s.w*factor
    if max(h,w)>30 or not s.ink:
        return None
    g = _mirror(s.g) if flip else s.g
    for period in range(1,min(s.h,s.w)//2+1):
        if any(row[period:] != prev[:-period] for row,prev in zip(g[period:],g)):
            continue
        if not any(v != s.bg for row in g[period:] for v in row[period:]):
            continue
        # All members of an orbit agree in the visible region. Uncovered
        # diagonals remain background rather than repeating across the width.
        marks = {(r%period, c-r):v for r,row in enumerate(g) for c,v in enumerate(row) if v != s.bg}
        out = [[marks.get((r%period,c-r),s.bg) for c in range(w)] for r in range(h)]
        return _mirror(out) if flip else out


def _guides(s, transpose):
    if max(s.h,s.w) > 15 or not s.ink:
        return None
    g = _transpose(s.g) if transpose else s.g
    guides = {i for i in range(1,len(g)-1) if all(x == s.bg for x in g[i]) and
              any(x==y!=s.bg for x,y in zip(g[i-1],g[i+1]))}
    if not guides:
        return None
    empty = [s.bg]*len(g[0])
    out = [[10]*(2*len(empty)) if i in guides else empty+row if offset else row+empty
           for offset in (False,True) for i,row in enumerate(g)]
    return _transpose(out) if transpose else out


def _shelves(s, factor):
    if s.h != s.w or s.h*factor > 30:
        return None
    palette = [x for x in s.g[0] if x != s.bg]
    if not palette or any(v != s.g[0][max(r,c)] for r,row in enumerate(s.g) for c,v in enumerate(row)):
        return None
    n = s.h*factor
    return [[palette[max(i,j)%len(palette)] for j in range(n)] for i in range(n)]


def _resample(s, factor, stride):
    if s.h%stride or s.w%stride or not s.ink:
        return None
    residues = {(i%stride,j%stride) for i,j in s.ink}
    if len(residues) != 1:
        return None
    (dy,dx), = residues
    reduced = [row[dx::stride] for row in s.g[dy::stride]]
    scale = stride*factor
    return _resize(_Scene(reduced,s.bg), scale, scale, 'stretch')


def _expand_rays(s):
    n = len(s.colors)
    if n < 2:
        return None
    out = _resize(s,n,n,'stretch')
    if not out:
        return None
    # A frame that fills the bottom or right edge supplies the scale by its
    # color count. Only foreground rectangles inside it emit diagonal rays.
    if s.bg in s.g[-1] or any(row[-1]==s.bg for row in s.g):
        return None
    inner = {x for row in s.g[:-1] for x in row[:-1] if x!=s.bg}
    if len(inner) != 1:
        return None
    color, = inner
    points = s.colors[color]
    t,l,b,r = _box(points)
    if len(points)!=(b-t+1)*(r-l+1) or b >= s.h-1 or r >= s.w-1:
        return None
    for y,dy in ((t*n,-1),((b+1)*n-1,1)):
        for x,dx in ((l*n,-1),((r+1)*n-1,1)):
            i,j = y+dy,x+dx
            while 0 <= i < s.h*n and 0 <= j < s.w*n and out[i][j] == s.bg:
                out[i][j] = 10
                i,j = i+dy,j+dx
    return out


def _rings(s):
    """Read 2x2 swatches in row-major order and expand outwards from the center."""
    side = s.h*s.w//2
    if s.h%2 or s.w%2 or side > 30:
        return None
    centers = [(r,c) for r in range(0,s.h,2) for c in range(0,s.w,2)]
    half = len(centers)
    out = []
    for i in range(side):
        row = []
        for j in range(side):
            ring = half-1-min(i,j,side-1-i,side-1-j)
            r,c = centers[ring]
            row.append(s.g[r+(i >= half)][c+(j >= half)])
        out.append(row)
    return out


def _spiral(s,n):
    """Project a point onto the output, then trace a two-cell-pitch square spiral."""
    if len(s.ink) != 1 or min(s.h,s.w) < 2:
        return None
    r,c = s.ink[0]
    ink = s.g[r][c]
    y,dy = divmod(r*(n-1),s.h-1)
    x,dx = divmod(c*(n-1),s.w-1)
    if dy or dx:
        return None
    out = [[s.bg]*n for _ in range(n)]
    out[y][x] = ink
    for i in range(2*n+4):
        dy,dx = ((-1,0),(0,1),(1,0),(0,-1))[i%4]
        for _ in range(2*(i//2+1)):
            y,x = y+dy,x+dx
            if 0<=y<n and 0<=x<n:
                out[y][x] = ink
    return out


def _interlaced_rays(s):
    if s.h != 1 or len(s.ink) != 1 or s.w < 3:
        return None
    n = s.w
    _,origin = s.ink[0]
    if n!=2*origin+1:
        return None
    color = s.g[0][origin]
    return [[color if abs(j-origin)==i else 10 if j+i>origin and j-i<origin and (j-i-origin)%4==0
             else s.bg for j in range(n)] for i in range(n)]


def _corner_blocks(s,n):
    if len(s.colors)!=2 or len(s.ink)!=4 or n%2!=1:
        return None
    t,l,b,r = s.bounds
    if b-t!=1 or r-l!=1 or t not in (0,s.h-2) or l not in (0,s.w-2):
        return None
    mark,fill = sorted(s.colors,key=lambda x:len(s.colors[x]))
    if len(s.colors[mark])!=1:
        return None
    y,x = s.colors[mark][0]
    m = n//2
    top,left = int(t>0),int(l>0)
    out = [[s.bg]*n for _ in range(n)]
    for i in range(2*m):
        start = left+m*((i//m)^(y-t)^(x-l))
        out[i+top][start:start+m] = [fill]*m
    return out


def _interleaved_bands(s):
    if s.h!=s.w or s.h>15:
        return None
    counts = Counter(x for row in s.g for x in row)
    if len(counts)<2 or len(set(counts.values()))!=len(counts):
        return None
    palette = sorted(counts,key=counts.get)
    n = s.h
    return [[s.g[i][j] if max(i,j)<n else palette[(max(i,j)-n+(i==j))%len(palette)]
             for j in range(2*n)] for i in range(2*n)]


def _expansions(engine,pairs,dims):
    if all(s.h==1 and h==w==s.w for (s,_),(h,w) in zip(pairs,dims)):
        engine.offer('draw paired rays with parallel reflected traces', 6, _interlaced_rays,recolor='marks')
    if not engine.extra and all(h == w == s.h*s.w//2 for (s,_),(h,w) in zip(pairs,dims)):
        engine.offer('expand 2x2 swatches into concentric quadrant rings', 5, _rings)
    if len(set(dims)) == 1:
        size = dims[0]
        if size[0]==size[1]:
            engine.offer('trace a square spiral from a projected point', 6, partial(_spiral,n=size[0]))
            engine.offer('magnify the marked diagonal of a corner block', 6, partial(_corner_blocks,n=size[0]))
        engine.offer(f'draw rulings at input-sized gaps in {size}', 5, partial(_rulings,size=size))
        if all(s.ink and s.h%2 and s.w%2 for s,_ in pairs):
            for gap in (1,2,3):
                engine.offer(f'enlarge sparse lattice into {size} with gap {gap}', 6,
                             partial(_lattice,size=size,gap=gap))
        if all(s.h == s.w and len(s.colors)==1 for s,_ in pairs):
            for scale in (1,2,3):
                engine.offer(f'dilate and close corner triangle {scale}x into {size}', 6,
                             partial(_corner_triangle,size=size,scale=scale))
    for transpose in (False,True):
        if all((s.w if transpose else s.h) == 1 and h == w for (s,_),(h,w) in zip(pairs,dims)):
            engine.offer(f'diagonal fan, one width per mark, transpose={transpose}', 5,
                         partial(_diagonal_fan,transpose=transpose))
    if all((s.h*len(s.colors),s.w*len(s.colors)) == size for (s,_),size in zip(pairs,dims)):
        engine.offer('stretch by foreground palette and extend rectangle diagonals', 6, _expand_rays,
                     recolor='marks')
    n = dims[0][0]//pairs[0][0].h
    if not all((s.h*n,s.w*n) == size for (s,_),size in zip(pairs,dims)):
        return
    if n==2 and not engine.extra:
        engine.offer('extend ordered bands, advance color at diagonal crossings', 6, _interleaved_bands)
    engine.offer(f'extend nested right angles {n}x', 5, partial(_shelves,factor=n))
    for stride in (2,3,4):
        engine.offer(f'resample sparse cells at stride {stride}, magnify {n*stride}x', 5,
                     partial(_resample,factor=n,stride=stride))
    engine.offer(f'continue visible diagonal period {n}x', 5,
                 partial(_continue_diagonal,factor=n,flip=None))
    for flip in (False,True):
        engine.offer(f'continue repeating diagonal {n}x, reflected={flip}', 5,
                     partial(_continue_diagonal,factor=n,flip=flip))
        if n == 2:
            engine.offer(f'two diagonal copies with guides, transpose={flip}', 5,
                         partial(_guides,transpose=flip),recolor='marks')
            for limited in (True,False):
                engine.offer(f'trace diagonal strokes, reflected={flip}, limited={limited}', 5,
                             partial(_traces,flip=flip,limited=limited))


def _products(engine,pairs,dims):
    for vertical in (None, False, True):
        axes = [s.h > s.w if vertical is None else vertical for s,_ in pairs]
        if vertical is None and any(max(s.h,s.w)//2 != min(s.h,s.w) for s,_ in pairs):
            continue
        for scale in (1,2,3,4):
            if all((s.h//(1+axis))**2 == h*scale and (s.w//(2-axis))**2 == w*scale
                   for (s,_),(h,w),axis in zip(pairs,dims,axes)):
                masks = []
                for (s,_),axis in zip(pairs,axes):
                    panels = _pieces(s,2 if axis else 1,1 if axis else 2)
                    keys = [next(iter(p.colors)) for p in (_Scene(g,s.bg) for g in panels)
                            if len(p.colors)==1]
                    if len(keys)==1:
                        masks.extend(keys)
                key = masks[0] if len(set(masks)) == 1 else None
                label = 'square halves' if vertical is None else 'rows' if vertical else 'columns'
                engine.offer(f'color-mask product of two panels, {label}, reduction={scale}', 5,
                             partial(_substitute, vertical=vertical, scale=scale, key=key))
        if vertical is not None and all((s.h if vertical else s.w) >= 8 for s,_ in pairs):
            engine.offer(f'compose two panel masks using two color swatches, vertical={vertical}', 6,
                         partial(_swatches, vertical=vertical))
    if all(isqrt(h)**2==h and isqrt(w)**2==w for h,w in dims):
        engine.offer('compose masks with swatches in rows, columns or quadrants', 6,
                     partial(_swatches,vertical=None))


def _square_bars(s):
    """Repack each color into a square of the same area, shortest first."""
    bars = sorted((isqrt(len(cells)),ink) for ink,cells in s.colors.items())
    if len(bars)<2 or len({n for n,_ in bars})!=len(bars):
        return None
    if any(n*n!=len(s.colors[ink]) for n,ink in bars):
        return None
    h,w = bars[-1][0],sum(n+1 for n,_ in bars)-1
    if w>30:
        return None
    out = [[s.bg]*w for _ in range(h)]
    x = 0
    for n,ink in bars:
        for row in out[-n:]:
            row[x:x+n] = [ink]*n
        x += n+1
    return out


def _double_bars(s,height):
    """Lay out the same sequence of rectangles along the top and bottom in opposite orientations."""
    parts = s.objects(4,True)
    if len(s.colors)!=1 or not 2<=len(parts)<=15:
        return None
    ink, = s.colors
    bars = []
    for p in parts:
        t,l,b,r = _box(p)
        if t or len(p)!=(b+1)*(r-l+1):
            return None
        short,long = sorted((b+1,r-l+1))
        bars.append((l,short,long))
    width = sum(long+1 for _,_,long in bars)-1
    if width>30 or any(long>height for _,_,long in bars):
        return None
    out = [[s.bg]*width for _ in range(height)]
    top = bottom = 0
    for _,short,long in sorted(bars):
        for i in range(short):
            out[i][top:top+long] = [ink]*long
        for i in range(height-long,height):
            if any(c!=s.bg for c in out[i][bottom:bottom+short]):
                return None
            out[i][bottom:bottom+short] = [ink]*short
        top += long+1
        bottom += short+1
    return out


def _step_sequence(s,size):
    """Chain elbow symbols on their joints. A straight symbol spans both rows."""
    if s.h!=2 or len(s.colors)!=1:
        return None
    h,w = size
    if w%2!=1:
        return None
    ink, = s.colors
    groups = []
    for j,x in enumerate(s.g[1]):
        if x==s.bg:
            if s.g[0][j]!=s.bg:
                return None
            continue
        if not j or s.g[1][j-1]==s.bg:
            groups.append([])
        groups[-1].append(j)
    if not 1<=len(groups)<h:
        return None
    out = [[s.bg]*w for _ in range(h)]
    pos = w//2
    out[0][pos] = 10
    i = 1
    for band in groups:
        points = [j for j in band if s.g[0][j]==ink]
        if len(points)!=1 or points[0] not in (band[0],band[-1]):
            return None
        delta = (len(band)-1)*(1 if points[0]==band[0] else -1)
        if i>=h or not 0<=pos+delta<w:
            return None
        for j in range(min(pos,pos+delta),max(pos,pos+delta)+1):
            out[i][j] = ink
        pos += delta
        i += 1
        if not delta and i<h:
            out[i][pos] = ink
            i += 1
    for y in range(i,h):
        out[y][pos] = ink
    return out


def infer_compositions(engine):
    if simple_fit(engine.groups):
        return
    pairs = list(zip(engine.scenes,engine.answers))
    dims = [_dims(g) for _,g in pairs]
    _products(engine,pairs,dims)
    if len({h for h,_ in dims})==1 and all(h>s.h and w>=s.w and len(s.colors)==1
                                           for (s,_),(h,w) in zip(pairs,dims)):
        engine.offer('lay rectangles horizontally above and vertically below', 6,
                     partial(_double_bars,height=dims[0][0]))
    if all(h<w and len(s.ink)==sum(x!=s.bg for row in g for x in row)
           for (s,g),(h,w) in zip(pairs,dims)):
        engine.offer('pack equal-area colored squares along a baseline', 5, _square_bars)
    if len(set(dims))==1 and all(s.h==2 for s,_ in pairs):
        engine.offer('follow separated step symbols and extend final path', 6,
                     partial(_step_sequence,size=dims[0]),recolor='marks')
    if not simple_fit(engine.groups):
        infer_samples(engine,pairs,dims)
    if any(h*w <= s.h*s.w for (s,_),(h,w) in zip(pairs,dims)):
        return
    _borders(engine,pairs)
    _wave_rules(engine,pairs)
    _tiles(engine,pairs,dims)
    _expansions(engine,pairs,dims)
    if all(h == w for h,w in dims):
        engine.offer('arrange four successive quarter turns around an empty square', 5, _rotor)
