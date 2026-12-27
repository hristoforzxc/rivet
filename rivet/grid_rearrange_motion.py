"""Programs that move objects using guides, edges and barriers."""
from collections import Counter
from functools import partial

from .grid_search import _STEPS, _Scene, _box, _crop, _groups, _transpose


def _sweep(s,block,ground):
    """Slide edge rectangles across the canvas, erasing their tracks."""
    scene = _Scene(s.g,ground)
    if len(scene.colors)!=2 or block not in scene.colors:
        return None
    out = s.canvas()
    landings = set()
    for part in _groups(s.g,scene.colors[block],4,False):
        t,l,b,r = _box(part)
        if len(part)!=(r-l+1)*(b-t+1) or sum((t==0,l==0,b==s.h-1,r==s.w-1))!=1:
            return None
        if t==0 or b==s.h-1:
            dy,dx = s.h-1-b-t,0
            for row in out:
                row[l:r+1] = [ground]*(r-l+1)
        else:
            dy,dx = 0,s.w-1-r-l
            for row in out[t:b+1]:
                row[:] = [ground]*s.w
        landings.update((i+dy,j+dx) for i,j in part)
    for i,j in landings:
        out[i][j] = block
    return out


def _compact_rows(s,key):
    if key not in s.colors:
        return None
    out = s.canvas(blank=True)
    for i,row in enumerate(s.g):
        if key not in row:
            continue
        if row.count(key)!=1:
            return None
        j = row.index(key)
        left = row[:j].count(s.bg)
        right = s.w-row[j:].count(s.bg)
        out[i][left:right] = [10]*(right-left)
    return out


def _corridor(s):
    """Follow a one-cell passage. Pass straight through a marker but never turn on it."""
    if not 1<=len(s.colors)<=2 or s.h<3:
        return None
    entries = [(j,s.g[0][j-1]) for j in range(1,s.w-1) if s.g[0][j]==s.bg
               and s.g[0][j-1]==s.g[0][j+1]!=s.bg]
    if len(entries)!=1:
        return None
    j,wall = entries[0]
    i,dy,dx = 0,1,0
    visited = set()
    out = s.canvas()
    while (i,j) not in visited:
        visited.add((i,j))
        if i==s.h-1 or j in (0,s.w-1):
            out[i][j] = 10
            return out
        ways = [(a,b) for a,b in _STEPS[:4] if s.inside(i+a,j+b)
                and s.g[i+a][j+b]!=wall and (i+a,j+b) not in visited]
        if len(ways)!=1:
            return None
        if s.g[i][j]!=s.bg and ways[0]!=(dy,dx):
            return out
        out[i][j] = 10
        dy,dx = ways[0]
        i,j = i+dy,j+dx


def _rotate_to_corner(s,key):
    """Rotate a filled tile until its attached pip enters the target bracket."""
    if len(s.colors)<2 or len(s.colors.get(key,()))!=4:
        return None
    body = [(i,j) for i,j in s.ink if s.g[i][j]!=key]
    t,l,b,r = _box(body)
    if b-t!=r-l or t==b or len(body)!=(r-l+1)**2:
        return None
    corners = {(i,j) for i in (t-1,b+1) for j in (l-1,r+1)}
    dots = set(s.colors[key])
    attached = dots&corners
    if len(attached)!=1:
        return None
    y,x = attached.pop()
    bracket = dots-{(y,x)}
    top,left,bottom,right = _box(bracket)
    if (bottom-top!=right-left or (bottom-top)%2 or
            any(i not in (top,bottom) or j not in (left,right) for i,j in bracket)):
        return None
    target = (top+bottom)//2,(left+right)//2
    if target not in corners:
        return None
    tile = _crop(s.g,(t,l,b,r))
    for _ in range(4):
        if (y,x)==target:
            out = s.canvas(blank=True)
            for row,data in zip(out[t:b+1],tile):
                row[l:r+1] = data
            out[y][x] = key
            return out
        y,x = t+x-l,l+b-y
        tile = _transpose(tile[::-1])


def _transfer_to_hook(s):
    if s.h%2!=1 or s.h<7 or len(s.colors)!=3:
        return None
    h = s.h//2
    bar = s.g[h][0]
    if bar==s.bg or len(s.colors[bar])!=s.w or len(set(s.g[h]))!=1:
        return None
    if any(i<h for i,j in s.ink):
        return None
    hooks = []
    for c in s.colors.keys()-{bar}:
        points = s.colors[c]
        t,l,b,r = _box(points)
        radius = (r-l)//2
        if not radius or (r-l)%2 or b-radius<=t:
            continue
        wings = {(b-radius+d,j) for d in range(radius+1) for j in (l+d,r-d)}
        if set(points)==wings|{(i,r) for i in range(t,b-radius)}:
            hooks.append((c,b-radius,l))
    if len(hooks)!=1:
        return None
    hook,y,x = hooks[0]
    shape, = s.colors.keys()-{bar,hook}
    out = s.canvas(blank=True)
    out[h] = s.g[h][:]
    for i,j in s.colors[hook]:
        out[i-h-1][j] = hook
    t,l,b,r = _box(s.colors[shape])
    if y+t-b<=h or x+l-r<0:
        return None
    for i,j in s.colors[shape]:
        out[y+i-b-h-1][x+j-r] = shape
    return out


def _noise_triangle(s):
    """Chart detached cells at the corner indicated by a diagonal, symmetric pointer."""
    if len(s.colors)<2 or min(s.h,s.w)<3:
        return None
    parts = sorted(s.objects(8,True),key=len,reverse=True)
    if len(parts[0])<4 or len(parts[1])>=len(parts[0]):
        return None
    body = set(parts[0])
    color = s.g[parts[0][0][0]][parts[0][0][1]]
    directions = []
    for dy,dx in _STEPS[4:]:
        # In coordinates along / across the pointer, the stem lies on the
        # symmetry axis and the opposite end is a transverse row of dots.
        pts = {(i*dy+j*dx,i*dx-j*dy) for i,j in body}
        start,end = min(pts)[0],max(pts)[0]
        head = [v for u,v in pts if u==start]
        tip = [v for u,v in pts if u==end]
        if len(head)>=3 and len(tip)==1 and all((u,2*tip[0]-v) in pts for u,v in pts):
            directions.append((dy,dx))
    if len(directions)!=1:
        return None
    dy,dx = directions[0]
    y,x = s.h-1 if dy>0 else 0,s.w-1 if dx>0 else 0
    loose = set(s.ink)-body-{(y,x)}
    counts = Counter(s.g[i][j] for i,j in loose)
    size = len(loose)
    if not 1<=size<=min(s.h,s.w):
        return None
    paints = [c for c,n in counts.items() if n==max(counts.values())]
    if len(paints)!=1:
        return None
    out = s.canvas(blank=True)
    for i,j in body:
        out[i][j] = color
    for i in range(size):
        for j in range(size-i):
            a,b = y-dy*i,x-dx*j
            if (a,b) in body:
                return None
            out[a][b] = paints[0]
    return out


def _align_columns(s):
    """Align the transition within each stack to the lower of two horizontal guides."""
    if s.w<3 or s.w%2==0 or len(s.colors)!=4:
        return None
    track = [row[0] for row in s.g]
    marks = [i for i,c in enumerate(track) if c!=s.bg]
    if len(marks)!=2 or marks[1]!=marks[0]+1 or len(set(track)-{s.bg})!=2:
        return None
    out = s.canvas()
    lengths = {}
    caps = []
    colors = set()
    for j,col in enumerate(zip(*s.g)):
        if j%2==0:
            if list(col)!=track:
                return None
            continue
        stack = [v for v in col if v!=s.bg]
        if len(set(stack))!=2 or not set(stack).isdisjoint(track) or stack!=list(col[-len(stack):]):
            return None
        count = stack.count(stack[0])
        if stack!=[stack[0]]*count+[stack[-1]]*(len(stack)-count):
            return None
        colors.add((stack[0],stack[-1]))
        lengths[j] = len(stack)-count
        caps.append(count)
    if len(colors)!=1:
        return None
    cap,stem = colors.pop()
    base = marks[1]
    start = base-max(caps)
    if start<0 or base+max(lengths.values())>s.h:
        return None
    for j,n in lengths.items():
        for i,row in enumerate(out):
            row[j] = s.bg if i<start else cap if i<base else stem if i<base+n else 10
    return out


def _reel(s,line):
    """Retract paths held by paired edge dots only when they touch a loose bead."""
    if len(s.colors)!=3 or line not in s.colors or min(s.h,s.w)<3:
        return None
    out = s.canvas()
    claimed = set()
    for part in _groups(s.g,s.colors[line],4,False):
        anchors = []
        for y,x in part:
            for dy,dx in _STEPS[:4]:
                if s.inside(y-dy,x-dx) or not s.inside(y+dx,x-dy) or not s.inside(y-dx,x+dy):
                    continue
                a,b = s.g[y+dx][x-dy],s.g[y-dx][x+dy]
                if a==b and a not in (s.bg,line) and (y+dy,x+dx) in part:
                    anchors.append((y,x,dy,dx,a))
        if len(anchors)!=1:
            return None
        y,x,dy,dx,hold = anchors[0]
        bead, = s.colors.keys()-{line,hold}
        targets = {(i+a,j+b) for i,j in part for a,b in _STEPS[:4]
                   if s.inside(i+a,j+b) and s.g[i+a][j+b]==bead}
        if not targets:
            continue
        if len(targets)!=1 or targets&claimed:
            return None
        claimed.update(targets)
        for i,j in set(part)|targets:
            out[i][j] = s.bg
        out[y][x] = line
        out[y+dy][x+dx] = bead
    return out if claimed else None


def _fork_layout(s,part,vertical):
    t,l,b,r = _box(part)
    if vertical and (t!=0 or b!=s.h-1) or not vertical and (l!=0 or r!=s.w-1):
        return None
    length,width = (s.h,r-l+1) if vertical else (s.w,b-t+1)
    if width<3 or width%2==0:
        return None
    def pos(i,j):
        return (j,l+i) if vertical else (t+i,j)
    starts = [j for j in (0,length-1) if pos(0,j) in part and pos(width-1,j) in part]
    if len(starts)!=1:
        return None
    x = starts[0]
    dx = -1 if x else 1
    depth = sum(pos(0,j) in part for j in range(length))
    if not 2<=depth<length:
        return None
    arms = {pos(i,x+dx*j) for i in (0,width-1) for j in range(depth)}
    joint = {pos(i,x+dx*(depth-1)) for i in range(width)}
    stem = {pos(width//2,x+dx*j) for j in range(depth,length)}
    if part!=arms|joint|stem:
        return None
    return {pos(i,x+dx*j):pos(i,x+dx*(length-depth+j))
            for i in range(width) for j in range(depth)}


def _fold_forks(s,ink):
    """Retract handles and transport the contents of each open fork to the far edge."""
    if ink not in s.colors or min(s.h,s.w)<3:
        return None
    moves = {}
    for part in _groups(s.g,s.colors[ink],4,False):
        layouts = [p for axis in (False,True) if (p:=_fork_layout(s,set(part),axis))]
        if len(layouts)!=1 or moves.keys()&layouts[0].keys():
            return None
        moves.update(layouts[0])
    if len(set(moves.values()))!=len(moves):
        return None
    out = s.canvas()
    for i,j in set(s.colors[ink])|moves.keys():
        out[i][j] = s.bg
    for (y,x),(i,j) in moves.items():
        out[i][j] = s.g[y][x]
    return out


def infer_motion(engine,pairs,changes,common):
    if all(len(s.colors)==4 for s,_ in pairs):
        engine.offer('align stacks at the lower guide and color the vacated cells',7,
                     _align_columns,recolor='marks')
    if all(len(s.colors)==3 for s,_ in pairs):
        for key in sorted(common):
            engine.offer(f'reel in {key} paths connected to beads',7,partial(_reel,line=key))
    if all(len(s.colors)==2 for s,_ in pairs):
        for key in sorted(common):
            engine.offer(f'fold {key} forks toward the far edge',7,partial(_fold_forks,ink=key))
    if not engine.extra:
        dest = {q for s,p,q in changes}
        if len(dest)==2 and len({p for s,p,q in changes})==3:
            for color in sorted(dest):
                ground, = dest-{color}
                engine.offer(f'sweep {color} blocks to opposite edges over {ground}',7,
                             partial(_sweep,block=color,ground=ground))
    if all(len(s.colors)>=2 for s,_ in pairs):
        for key in sorted(common):
            if all(len(s.colors[key])<=s.h for s,_ in pairs):
                engine.offer(f'compact rows around {key} and omit unmarked rows',6,
                             partial(_compact_rows,key=key),recolor='marks')
            if all(len(s.colors[key])==4 for s,_ in pairs):
                engine.offer(f'rotate a block so {key} enters the marked corner',7,
                             partial(_rotate_to_corner,key=key))
        engine.offer('transfer the lower objects onto a hook in the top panel',7,_transfer_to_hook)
        engine.offer('chart isolated dots at the corner indicated by the diagonal pointer',8,_noise_triangle)
    if all(1<=len(s.colors)<=2 for s,_ in pairs):
        engine.offer('follow the top passage, stopping at marked turns',7,_corridor,recolor='marks')

