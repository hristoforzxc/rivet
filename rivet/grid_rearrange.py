"""Infer size-preserving programs that both erase and introduce ink."""
from collections import Counter
from functools import partial
from itertools import groupby

from .grid_search import _Scene, _STEPS, _box, _crop, _groups, _transpose
from .grid_rearrange_motion import infer_motion
from .grid_rearrange_frames import infer_frames


def _mixed(pairs):
    # Restrict this family to examples with redistribution, including changes
    # involving a dominant nonzero color even in the zero-background pass.
    votes = Counter()
    for s,out in pairs:
        counts = Counter(x for row in s.g for x in row)
        if counts==Counter(x for row in out for x in row):
            votes['unchanged counts'] += 1
            continue
        ground = counts.most_common(1)[0][0]
        diff = [(x,y) for a,b in zip(s.g,out) for x,y in zip(a,b) if x!=y]
        source = {x for x,y in diff}
        dest = {y for x,y in diff}
        if source=={ground}:
            votes['addition'] += 1
        elif dest=={ground}:
            votes['removal'] += 1
        elif ground not in source|dest:
            votes['recolor'] += 1
        else:
            votes['mixed'] += 1
    # A tie permits proposing mixed rules. Every pair still has to match.
    return bool(votes) and votes['mixed'] == max(votes.values())


def _color_count_stroke(s):
    n = len({x for row in s.g for x in row})
    if s.w!=s.h or s.w<2 or n>3:
        return None
    out = [[11]*s.w for row in s.g]
    for i in range(s.w):
        out[0 if n==1 else i][s.w-1-i if n==3 else i] = 10
    return out


def _tally_t(s):
    if len(s.colors)!=1 or s.w%2==0 or len(s.ink)>s.w+s.h-1:
        return None
    out = s.canvas(blank=True)
    for k in range(len(s.ink)):
        if k<s.w:
            out[0][k] = 10
        else:
            out[1+k-s.w][s.w//2] = 10
    return out


def _windows(s, side):
    if s.w%side or s.h%side or len(s.colors)!=1:
        return
    for y in range(0,s.h,side):
        for x in range(0,s.w,side):
            mask = tuple((i,j) for i in range(side) for j in range(side)
                         if s.g[y+i][x+j]!=s.bg)
            yield y,x,mask


def _label_glyphs(s,side,classes):
    out = s.canvas(blank=True)
    for y,x,mask in _windows(s,side):
        if mask not in classes:
            return None
        for row in out[y:y+side]:
            row[x:x+side] = [classes[mask]]*side
    return out if len(s.colors)==1 and s.w%side==s.h%side==0 else None


def _glyph_rule(engine,pairs,ground=None):
    def normalize(s):
        return s if ground is None else _Scene(s.g,ground)
    scenes = [normalize(s) for s,_ in pairs]
    if not all(len(s.colors)==1 for s in scenes):
        return
    for side in range(2,min(min(s.h,s.w) for s in scenes)+1):
        if not all(s.h%side==s.w%side==0 and max(s.h,s.w)>=2*side for s in scenes):
            continue
        counts = Counter(mask for s in scenes for y,x,mask in _windows(s,side))
        if 2<=len(counts)<=10 and sum(n>=2 for n in counts.values())>=2:
            classes = {mask:10+i for i,mask in enumerate(sorted(counts))}
            def render(s,side=side,classes=classes):
                return _label_glyphs(normalize(s),side,classes)
            engine.offer(f'label recurring {side}x{side} glyphs with solid tiles', 6,
                         render,recolor='marks',mask='occupancy')


def _crossing(s):
    if min(s.h,s.w)<3 or len(s.colors)!=2:
        return None
    cols = [j for j,col in enumerate(zip(*s.g)) if s.bg not in col]
    rows = [i for i,row in enumerate(s.g) if s.bg not in row]
    if len(rows)!=1 or len(cols)!=1 or len(s.ink)!=s.h+s.w-1:
        return None
    i,j = rows[0],cols[0]
    out = s.canvas()
    for dy,dx in _STEPS:
        if s.inside(i+dy,j+dx):
            out[i+dy][j+dx] = 10
    return out


def _inset_elbow(s):
    """Exchange the colors at the two edge strips, then mark their shared diagonal."""
    if min(s.h,s.w)<3:
        return None
    rows = [i for i in (0,s.h-1) if len(set(s.g[i]))==1]
    cols = [j for j in (0,s.w-1) if len({row[j] for row in s.g})==1]
    if len(rows)!=1 or len(cols)!=1:
        return None
    y,x = rows[0],cols[0]
    edge,inside = s.g[y][x],s.g[s.h-1-y][s.w-1-x]
    if edge==inside or any(s.g[i][j]!=inside for i in range(s.h) for j in range(s.w) if i!=y and j!=x):
        return None
    out = s.canvas()
    for i,row in enumerate(out):
        for j in range(s.w):
            dy,dx = abs(y-i),abs(x-j)
            row[j] = (10 if dy==dx and dy<=1 else inside if min(dy,dx)==0 or dy==dx
                      else edge if min(dy,dx)==1 else 10)
    return out


def _mirrored_interior(s,vertical):
    g = _transpose(s.g) if vertical else s.g
    if len(s.colors)!=1:
        return None
    color, = s.colors
    w = len(g[0])
    out = []
    for row in g:
        marks = [j for j,c in enumerate(row) if c!=s.bg]
        span = [s.bg]*w
        if marks:
            a,b = min(marks),max(marks)
            if b-a+1!=len(marks) or (a<w//2 and b>=w//2):
                return None
            k = min(b+1,w-a)
            if 2*k<w:
                span[k:w-k] = [color]*(w-2*k)
        out.append(span)
    return _transpose(out) if vertical else out


def _extend_strokes(s):
    cols,rows = {},{}
    for p in s.objects(4,True):
        t,l,b,r = _box(p)
        if len(p)<2 or (t!=b and l!=r):
            return None
        index,table = (t,rows) if t==b else (l,cols)
        ink = s.g[t][l]
        if table.setdefault(index,ink)!=ink:
            return None
    if not (cols and rows):
        return None
    return [[rows.get(i,cols.get(j,s.bg)) for j in range(s.w)] for i in range(s.h)]


def _paired_codes(s,marker):
    """Apply one palette substitution strictly between equal marks on opposite edges."""
    if min(s.h,s.w)<3:
        return None
    locations = {(i,j) for i,row in enumerate(s.g) for j,c in enumerate(row) if c==marker}
    out = s.canvas()
    inner = set()
    for i in range(s.h):
        if {(i,0),(i,s.w-1)}<=locations:
            locations -= {(i,0),(i,s.w-1)}
            inner.update((i,j) for j in range(1,s.w-1))
    for j in range(s.w):
        if {(0,j),(s.h-1,j)}<=locations:
            locations -= {(0,j),(s.h-1,j)}
            inner.update((i,j) for i in range(1,s.h-1))
    if locations or not inner:
        return None
    for i,j in inner:
        out[i][j] = 10+s.g[i][j]
    return out


def _clockwise_corners(s):
    corners = [(0,0),(0,s.w-1),(s.h-1,s.w-1),(s.h-1,0)]
    if min(s.h,s.w)<3:
        return None
    out = s.canvas()
    lookup = {p:piece for piece in s.objects(4,True) for p in piece if p in corners}
    if len(lookup)<2 or len({p[0] for p in lookup.values()})!=len(lookup):
        return None
    used = set()
    for (y,x),(dy,dx) in zip(corners,corners[1:]+corners[:1]):
        if (y,x) not in lookup:
            continue
        pts = lookup[y,x]
        t,l,b,r = _box(pts)
        for i,j in pts:
            a,c = dy+i-(b if dy else t),dx+j-(r if dx else l)
            if (a,c) in used:
                return None
            used.add((a,c))
            out[a][c] = s.g[y][x]
    return out


def _pips(s,style):
    if not s.ink or (style=='rare' and len(s.colors)<2):
        return None
    if style=='rare':
        pts = [p[0] for p in s.colors.values() if len(p)==1]
        if len(pts)!=1:
            return None
    else:
        if len(s.colors)!=1:
            return None
        pts = s.ink
    out = s.canvas(blank=True)
    for i,j in pts:
        for dy,dx in (_STEPS[4:] if style=='rays' else _STEPS):
            if s.inside(i+dy,j+dx):
                out[i+dy][j+dx] = 10
    if style=='rays':
        for i,j in pts:
            for k in range(s.h):
                out[k][j] = s.g[i][j]
            out[i] = [s.g[i][j]]*s.w
    for i,j in pts:
        out[i][j] = s.g[i][j] if style=='rare' else 11 if style=='rays' else 10
    return out


def _quadrant_beacon(s):
    if s.h!=s.w or s.h%2==0 or s.h<3:
        return None
    center = s.h//2
    ink = s.g[center][center]
    if ink==s.bg:
        return None
    directions = {(1 if i>center else -1,1 if j>center else -1)
                  for i,j in s.colors[ink] if i!=center and j!=center}
    if len(directions)!=1:
        return None
    dy,dx = directions.pop()
    out = s.canvas(blank=True)
    for n in range(center+1):
        out[center+dy*n][center+dx*n] = ink
    return out


def _nearest_dot(s):
    pieces = [part for part in s.objects(4,True) if len(part)>1]
    if len(pieces)!=1:
        return None
    body, = pieces
    color = s.g[body[0][0]][body[0][1]]
    if len(body)!=len(s.colors[color]) or len(s.colors)<2:
        return None
    distances = {v:min((y-i)**2+(x-j)**2 for y,x in pts for i,j in body)
                 for v,pts in s.colors.items() if v!=color}
    nearest = [v for v,d in distances.items() if d==min(distances.values())]
    if len(nearest)!=1:
        return None
    out = s.canvas(blank=True)
    for i,j in body:
        out[i][j] = nearest[0]
    return out


def _magnet(s):
    if len(s.colors)!=2:
        return None
    boxes = []
    for color,pts in s.colors.items():
        t,l,b,r = _box(pts)
        if t<b and l<r and (b-t+1)*(r-l+1)==len(pts):
            boxes.append((color,t,l,b,r))
    if len(boxes)!=1:
        return None
    color,t,l,b,r = boxes[0]
    dots, = s.colors.keys()-{color}
    routes = []
    for y,x in s.colors[dots]:
        i,j = min(b,max(t,y)),min(r,max(l,x))
        if i!=y and j!=x:
            return None
        routes.append((abs(i-y)+abs(j-x),i,j,(y>i)-(y<i),(x>j)-(x<j)))
    distance = min(d for d,*_ in routes)
    out = s.canvas(blank=True)
    for y,x in s.colors[color]:
        out[y][x] = 10
    for d,i,j,dy,dx in routes:
        if d!=distance:
            i,j = i+dy,j+dx
        if out[i][j]==dots:
            return None
        out[i][j] = dots
    return out


def _panels(s):
    def axis(lines):
        cuts = [(i,row[0]) for i,row in enumerate(lines) if len(set(row))==1 and row[0]!=s.bg]
        if not cuts or len({c for _,c in cuts})!=1:
            return None
        indices = [i for i,_ in cuts]
        width = indices[0]
        if not width or indices!=list(range(width,len(lines),width+1)) or len(lines)%(width+1)!=width:
            return None
        return width,cuts[0][1]
    h,w = axis(s.g),axis(_transpose(s.g))
    if not h or not w or h[1]!=w[1]:
        return None
    return h[0],w[0],h[1]


def _densest(s):
    geometry = _panels(s)
    if not geometry or len(s.colors)!=2:
        return None
    h,w,divider = geometry
    color, = s.colors.keys()-{divider}
    counts = Counter((i//(h+1),j//(w+1)) for i,j in s.colors[color])
    high = max(counts.values())
    return [[x if x==divider else color if counts[i//(h+1),j//(w+1)]==high else s.bg
             for j,x in enumerate(row)] for i,row in enumerate(s.g)]


def _move_panel(s,key):
    geometry = _panels(s)
    if not geometry or len(s.colors.get(key,()))!=1:
        return None
    h,w,divider = geometry
    if s.h+1!=h*(h+1) or s.w+1!=w*(w+1):
        return None
    y,x = s.colors[key][0]
    y,dy = divmod(y,h+1)
    x,dx = divmod(x,w+1)
    out = [[c if c==divider else s.bg for c in row] for row in s.g]
    for i in range(h):
        for j in range(w):
            out[dy*(h+1)+i][dx*(w+1)+j] = s.g[y*(h+1)+i][x*(w+1)+j]
    return out


def _column_bands(s):
    palette = []
    masks = []
    active = False
    for j,col in enumerate(zip(*s.g)):
        values = set(col)-{s.bg}
        if not values:
            continue
        if len(values)!=1:
            return None
        if not active and s.bg not in col:
            palette.append(col[0])
            continue
        active = True
        masks.append((j,col))
    if len(palette)<2 or len(set(palette))!=len(palette) or not masks:
        return None
    if len({x for j,col in masks for x in col if x!=s.bg})!=1:
        return None
    out = s.canvas(blank=True)
    k = 0
    for ix,(j,col) in enumerate(masks):
        if ix and (masks[ix-1][0]+1!=j or masks[ix-1][1]!=col):
            k += 1
        if k>=len(palette):
            return None
        for i,c in enumerate(col):
            if c!=s.bg:
                out[i][j] = palette[k]
    return out if k+1==len(palette) else None


def _outer_shell(s):
    if len(s.colors)<2:
        return None
    rim = set(s.ink)
    remaining = set(rim)
    seen = set()
    while remaining:
        next_layer = {p for p in remaining if all((p[0]+dy,p[1]+dx) in remaining for dy,dx in _STEPS[:4])}
        colors = {s.g[i][j] for i,j in remaining-next_layer}-seen
        if len(colors)!=1:
            return None
        seen.update(colors)
        core, = colors
        if len(seen)==len(s.colors):
            break
        remaining = next_layer
    out = s.canvas(blank=True)
    for i,j in rim:
        for dy,dx in _STEPS[:4]:
            if s.inside(i+dy,j+dx) and (i+dy,j+dx) not in rim:
                out[i+dy][j+dx] = core
    return out


def _band_holes(s,gap=None):
    if gap is not None:
        s = _Scene(s.g,gap)
    if len(s.colors)<2:
        return None
    for vertical in (False,True):
        g = _transpose(s.g) if vertical else s.g
        inks = [set(row)-{s.bg} for row in g]
        if any(len(ink)!=1 for ink in inks):
            continue
        out = [row[:] for row in g]
        for _,runs in groupby(range(len(g)),key=lambda i:inks[i]):
            rows = list(runs)
            for j in range(len(g[0])):
                if any(g[i][j]==s.bg for i in rows):
                    for i in rows:
                        out[i][j] = s.bg
        return _transpose(out) if vertical else out


def _keyed_silhouette(engine,pairs,key):
    def symbol(s):
        pts = s.colors.get(key,())
        if len(s.colors)!=2 or len(pts)<2:
            return None
        t,l,b,r = _box(pts)
        if any(t<=i<=b and l<=j<=r for i,j in s.ink if s.g[i][j]!=key):
            return None
        return tuple((i-t,j-l) for i,j in pts)
    keys = set(symbol(s) for s,_ in pairs)
    if None in keys or not 2<=len(keys)<=10 or len(keys)>=len(pairs):
        return
    palette = {shape:10+n for n,shape in enumerate(sorted(keys))}
    def paint(s):
        shape = symbol(s)
        if shape not in palette:
            return None
        return [[s.bg if x in (s.bg,key) else palette[shape] for x in row] for row in s.g]
    engine.offer(f'color silhouette by detached glyph of {key}', 6,paint,recolor='marks',mask='occupancy')


def _tally_rows(s):
    if s.w<3 or s.h<5:
        return None
    ground = s.g[0][-1]
    split = next((i for i,row in enumerate(s.g) if len(set(row))==1 and row[0]!=ground),None)
    if not split or split==s.h-1:
        return None
    tags = [row[0] for row in s.g[:split] if row[0]!=ground]
    if len(tags)<2 or len(set(tags))!=len(tags) or any(x!=ground for row in s.g[:split] for x in row[1:]):
        return None
    area = _Scene(s.g[split:],s.g[split][0])
    counts = Counter(area.g[p[0][0]][p[0][1]] for p in area.objects(4,True))
    if any(counts[x]>s.w for x in tags):
        return None
    top = [[row[0]]*counts[row[0]]+[ground]*(s.w-counts[row[0]]) if row[0]!=ground else row[:]
           for row in s.g[:split]]
    return top+[[x if x in tags else area.bg for x in row] for row in area.g]


def _stack_legend(s):
    """Translate equal silhouetted layers to every position in their color legend."""
    if len(s.colors)<3:
        return None
    parts = s.objects(4,False)
    clues = []
    for part in parts:
        t,l,b,r = _box(part)
        if len(part)!=(r-l+1)*(b-t+1):
            continue
        palette = s.g[t][l:r+1]
        if len(set(palette))!=len(palette) or set(palette)!=s.colors.keys():
            continue
        if all(row[l:r+1]==palette for row in s.g[t:b+1]):
            clues.append((palette,part))
    if len(clues)!=1:
        return None
    palette,part = clues[0]
    hide = set(part)
    anchors = set()
    motifs = set()
    for k,c in enumerate(palette):
        points = [(i,j) for i,j in s.colors[c] if (i,j) not in hide]
        if points:
            t,l,b,r = _box(points)
            anchors.add((t-k*(b-t+1),l,b-t+1))
            motifs.add(tuple((i-t,j-l) for i,j in points))
    if len(anchors)!=1 or len(motifs)!=1:
        return None
    y,x,h = anchors.pop()
    motif = motifs.pop()
    if y<0 or y+len(palette)*h>s.h:
        return None
    out = s.canvas(blank=True)
    for k,c in enumerate(palette):
        for i,j in motif:
            out[y+k*h+i][x+j] = c
    return out


def infer_rearrange(engine, pairs, changes):
    if not changes or not _mixed(pairs):
        return
    common = set.intersection(*(set(s.colors) for s,_ in pairs))
    infer_motion(engine,pairs,changes,common)
    infer_frames(engine,pairs,changes,common)
    if not engine.extra:
        palettes = [{v for row in s.g for v in row} for s,_ in pairs]
        if len(set.union(*palettes))==2 and any(len(s.colors)!=1 for s,_ in pairs):
            # Complementing every binary mask preserves the class partition.
            _glyph_rule(engine,pairs,ground=pairs[0][0].g[0][0])
        engine.offer('tally objects by row key and remove unlisted objects', 6, _tally_rows)
        dest = {y for s,x,y in changes}
        if len(dest)==1:
            gap, = dest
            engine.offer('extend missing points across their color bands', 6,partial(_band_holes,gap=gap))
        if all(s.h==s.w for s,_ in pairs):
            engine.offer('draw top or diagonal stroke by number of colors', 5, _color_count_stroke,
                         recolor='marks',mask='occupancy')
        engine.offer('inset an elbow and mark the diagonal from its corner', 6,
                     _inset_elbow,recolor='marks')
        for marker in sorted(set.intersection(*palettes)):
            engine.offer(f'translate codes between paired edge marks of {marker}', 6,
                         partial(_paired_codes,marker=marker),recolor='marks',mask='occupancy')
    if all(len(s.colors)==1 for s,_ in pairs):
        _glyph_rule(engine,pairs)
        engine.offer('count foreground along a T from upper left', 5, _tally_t,recolor='marks')
        for vertical in (True,False):
            engine.offer(f'fill inside a mirrored half-contour, vertical={vertical}', 5,
                         partial(_mirrored_interior,vertical=vertical))
        for style in ('square','rays'):
            engine.offer(f'expand points as {style}', 6,partial(_pips,style=style),
                         recolor='marks',mask='occupancy')
    if all(len(s.colors)>=2 for s,_ in pairs):
        engine.offer('frame a unique line crossing', 5, _crossing,recolor='marks')
        engine.offer('extend straight strokes with rows in front', 6, _extend_strokes)
        engine.offer('copy corner objects clockwise over their neighbors', 6, _clockwise_corners)
        engine.offer('retain and frame the unique singleton color', 5,
                     partial(_pips,style='rare'),recolor='marks')
        engine.offer('draw diagonal to quadrant matching center color', 5, _quadrant_beacon)
        engine.offer('color solid motif by the closest detached dot', 6, _nearest_dot)
        engine.offer('fill all tied densest panels and erase the rest', 6, _densest)
        engine.offer('recolor vertical slices by their ordered color legend', 6, _column_bands)
        engine.offer('trace exterior in the color of the innermost layer', 6, _outer_shell)
        engine.offer('reconstruct a vertical chain from its color order', 7, _stack_legend)
        for key in sorted(common):
            if all(len(s.colors[key])==1 for s,_ in pairs):
                engine.offer(f'move the panel of {key} to the cell it indicates', 6,
                             partial(_move_panel,key=key))
            if all(len(s.colors)==2 for s,_ in pairs):
                _keyed_silhouette(engine,pairs,key)
        if all(len(s.colors)==2 for s,_ in pairs):
            engine.offer('move dots to a rectangle, embedding the nearest', 6,
                         _magnet,recolor='marks')

