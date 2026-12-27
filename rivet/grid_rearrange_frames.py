"""Recover and resize rectangular structure from explicit markings."""
from collections import defaultdict
from functools import partial
from itertools import permutations

from .grid_search import _Scene, _STEPS, _box, _crop, _groups


def _repair_occlusion(s,key):
    """Reconstruct '+' occlusions using the partial order of overlapping rectangles."""
    if len(s.colors)<2 or key not in s.colors:
        return None
    for part in _groups(s.g,s.colors[key],4,False):
        t,l,b,r = _box(part)
        if t==b or b-t!=r-l or (b-t)%2:
            return None
        y,x = (t+b)//2,(l+r)//2
        if set(part)!={(y,j) for j in range(l,r+1)}|{(i,x) for i in range(t,b+1)}:
            return None
    above = {}
    covers = defaultdict(set)
    for c,p in s.colors.items():
        if c==key:
            continue
        t,l,b,r = _box(p)
        above[c] = set()
        for i in range(t,b+1):
            for j in range(l,r+1):
                v = s.g[i][j]
                if v==s.bg:
                    return None
                if v==key:
                    covers[i,j].add(c)
                elif v!=c:
                    above[c].add(v)
    for c in above:
        for values in above.values():
            if c in values:
                values.update(above[c])
    if any(c in v for c,v in above.items()):
        return None
    out = s.canvas()
    for i,j in s.colors[key]:
        layers = covers[i,j]
        exposed = [c for c in layers if not above[c]&layers]
        if len(exposed)>1:
            return None
        out[i][j] = exposed[0] if exposed else s.bg
    return out


def _stretch_frame(s,ink):
    """Extend a partitioned frame to exterior pins, including pins beyond two old sides."""
    if len(s.colors)!=2 or ink not in s.colors:
        return None
    t,l,b,r = _box(s.colors[ink])
    if b-t<2 or r-l<2:
        return None
    if (any(s.g[i][l]!=ink or s.g[i][r]!=ink for i in range(t,b+1)) or
            any(s.g[t][j]!=ink or s.g[b][j]!=ink for j in range(l,r+1))):
        return None
    marker, = s.colors.keys()-{ink}
    pins = s.colors[marker]
    if len(pins)>4:
        return None
    options = set()
    for sides in permutations(range(4),len(pins)):
        edges = [t,l,b,r]
        if not all((i<t,j<l,i>b,j>r)[side] for side,(i,j) in zip(sides,pins)):
            continue
        for side,(i,j) in zip(sides,pins):
            edges[side] = (i+1,j+1,i-1,j-1)[side]
        y,x,a,d = edges
        if all((x<=j<=d if side%2==0 else y<=i<=a) for side,(i,j) in zip(sides,pins)):
            options.add(tuple(edges))
    if len(options)!=1:
        return None
    y,x,a,d = options.pop()
    out = s.canvas(blank=True)
    for i,j in pins:
        out[i][j] = marker
    for i in range(y,a+1):
        for j in range(x,d+1):
            if i in (y,a) or j in (x,d):
                out[i][j] = ink
            else:
                out[i][j] = s.g[min(b-1,max(t+1,i))][min(r-1,max(l+1,j))]
    return out


def _self_tiling(s):
    """Recover the missing row/column in a tiled self-product and mark coincidences."""
    if len(s.colors)!=2:
        return None
    dims = {n*(n+1)-1:n for n in range(2,max(s.h,s.w))}
    if s.h not in dims or s.w not in dims:
        return None
    h,w = dims[s.h],dims[s.w]
    masks = []
    for c,pts in s.colors.items():
        t,l,b,r = _box(pts)
        if (b-t+1)*(r-l+1)!=len(pts):
            continue
        if (l==0 and r==s.w-1 and b-t+1==h and t%(h+1)==0 or
                t==0 and b==s.h-1 and r-l+1==w and l%(w+1)==0):
            masks.append(c)
    if len(masks)!=1:
        return None
    ink, = s.colors.keys()-set(masks)
    motif = {(i%(h+1),j%(w+1)) for i,j in s.colors[ink]}
    if any(i>=h or j>=w for i,j in motif):
        return None
    out = s.canvas(blank=True)
    for y,x in motif:
        for dy,dx in motif:
            out[y*(h+1)+dy][x*(w+1)+dx] = 10 if (dy,dx)==(y,x) else ink
    for row,want in zip(s.g,out):
        if any(c!=masks[0] and c!=(ink if v==10 else v) for c,v in zip(row,want)):
            return None
    return out


def _matching_patch(s):
    """Find the unique interior copy of the sample enclosed in the upper-left corner."""
    answers = []
    for n in range(2,min(s.h,s.w)-1):
        ink = s.g[n][n]
        if any(s.g[i][n]!=ink or s.g[n][i]!=ink for i in range(n)):
            continue
        tile = _crop(s.g,(0,0,n-1,n-1))
        if len({v for row in tile for v in row})<2:
            continue
        for i in range(1,s.h-n):
            for j in range(1,s.w-n):
                if i<=n and j<=n:
                    continue
                if all(s.g[i+k][j:j+n]==row for k,row in enumerate(tile)):
                    answers.append((i,j,n,ink))
                    if len(answers)>1:
                        return None
    if not answers:
        return None
    i,j,n,ink = answers[0]
    out = s.canvas()
    for k in range(-1,n+1):
        out[i-1][j+k] = out[i+n][j+k] = ink
        out[i+k][j-1] = out[i+k][j+n] = ink
    return out


def _balance_edges(s):
    """Fit a rectangle with one corner cut out. Transfer edge errors across each arm."""
    if len(s.colors)!=1 or min(s.h,s.w)<5 or len(s.ink)<12:
        return None
    ink, = s.colors
    t0,l0,b0,r0 = s.bounds
    # Signed integral image. The agreement score is the redrawn foreground
    # minus the number of background cells covered by the proposed shape.
    sums = [[0]*(s.w+1) for _ in range(s.h+1)]
    for i,row in enumerate(s.g):
        for j,c in enumerate(row):
            sums[i+1][j+1] = (sums[i+1][j]+sums[i][j+1]-sums[i][j]+(1 if c==ink else -1))
    def score(t,l,b,r):
        return sums[b+1][r+1]-sums[b+1][l]-sums[t][r+1]+sums[t][l]
    best,form = 0,None
    for t in (t0,t0+1):
        for l in (l0,l0+1):
            for b in (b0-1,b0):
                for r in (r0-1,r0):
                    whole = score(t,l,b,r)
                    for i in range(t+2,b):
                        for j in range(l+2,r):
                            for y,x,a,d in [(t,l,i-1,j-1),(t,j,i-1,r),(i,l,b,j-1),(i,j,b,r)]:
                                value = whole-score(y,x,a,d)
                                if value>best:
                                    best,form = value,(t,l,b,r,y,x,a,d)
                                elif value==best:
                                    form = None
    if form is None or not 0<len(s.ink)-best<=len(s.ink)//5:
        return None
    t,l,b,r,y,x,a,d = form
    ideal = {(i,j) for i in range(t,b+1) for j in range(l,r+1) if not (y<=i<=a and x<=j<=d)}
    actual = set(s.ink)
    out = s.canvas()
    for i,j in sorted(ideal^actual):
        bump = (i,j) in actual
        dirs = [(dy,dx) for dy,dx in _STEPS[:4]
                if (i+dy,j+dx) in ideal and (i-dy,j-dx) not in ideal]
        if len(dirs)!=1:
            return None
        dy,dx = dirs[0]
        u,v = i+dy,j+dx
        while (u,v) in ideal:
            u,v = u+dy,v+dx
        if bump:
            u,v = u-dy,v-dx
        if not s.inside(u,v) or (u,v) in ideal^actual:
            return None
        out[u][v] = s.bg if bump else ink
    return out


def _edge_reservoirs(s,paint,well,base):
    """Move edge strips into neighboring rectangular wells, conserving paint area."""
    exterior = {v for row in s.g for v in row}-{paint,well,base}
    if len(exterior)>1:
        return None
    s = _Scene(s.g,next(iter(exterior),-1))
    if s.colors.keys()!={paint,well,base}:
        return None
    t,l,b,r = s.bounds
    if len(s.ink)!=(b-t+1)*(r-l+1):
        return None
    wells = list(_groups(s.g,s.colors[well],4,False))
    owners = {point:k for k,part in enumerate(wells) for point in part}
    volumes = defaultdict(int)
    sides = defaultdict(set)
    out = s.canvas()
    for strip in _groups(s.g,s.colors[paint],4,False):
        top,left,bottom,right = _box(strip)
        if top==bottom and top in (t,b):
            side = (0,top)
        elif left==right and left in (l,r):
            side = (1,left)
        else:
            return None
        choices = {owners[i+dy,j+dx] for i,j in strip for dy,dx in _STEPS[:4]
                   if (i+dy,j+dx) in owners}
        if len(choices)!=1:
            return None
        k = choices.pop()
        volumes[k] += len(strip)
        sides[k].add(side)
        for i,j in strip:
            out[i][j] = base
    for k,n in volumes.items():
        part = wells[k]
        top,left,bottom,right = _box(part)
        if len(part)!=(bottom-top+1)*(right-left+1) or n>len(part):
            return None
        if n<len(part):
            if len(sides[k])!=1:
                return None
            axis,border = next(iter(sides[k]))
            part = sorted(part,key=lambda p:abs(p[axis]-border))
            if part[n-1][axis]==part[n][axis]:
                return None
        for i,j in part[:n]:
            out[i][j] = paint
    return out


def infer_frames(engine,pairs,changes,common):
    if all(len(s.colors)==1 for s,_ in pairs):
        engine.offer('transfer dents and bumps across the arms of an L',8,_balance_edges)
    if not engine.extra:
        steps = {(p,q) for s,p,q in changes}
        if len(steps)==2:
            for well,paint in sorted(steps):
                for source,base in sorted(steps):
                    if source==paint and base!=well:
                        engine.offer(f'move {paint} strips from {base} into adjacent {well} rectangles',8,
                                     partial(_edge_reservoirs,paint=paint,well=well,base=base))
    if all(len(s.colors)==2 for s,_ in pairs):
        engine.offer('complete self-tiling and highlight corresponding cells',7,_self_tiling,recolor='marks')
        for ink in sorted(common):
            engine.offer(f'stretch outer {ink} frame to adjacent marker positions',7,
                         partial(_stretch_frame,ink=ink))
    removed = {p for s,p,q in changes}
    if len(removed)==1 and removed<=common:
        key, = removed
        engine.offer(f'repair occluding {key} crosses on stacked rectangles',7,
                     partial(_repair_occlusion,key=key))
    if not engine.extra and len({q for s,p,q in changes})==1:
        engine.offer('frame a unique match for the corner sample',7,_matching_patch)

