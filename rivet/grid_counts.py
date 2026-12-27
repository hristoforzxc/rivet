"""Small outputs that encode object selection, cardinality and spatial order."""
from collections import Counter
from functools import partial

from .grid_search import _box, _crop, _groups, _STEPS, _transpose


def _largest_bars(s):
    n = max(map(len,s.colors.values()), default=0)
    if not 1 <= n <= 30:
        return None
    # Left edge is a meaningful order only if the winning items differ there.
    winners = sorted((min(c for r,c in cells), x) for x,cells in s.colors.items() if len(cells) == n)
    if len({c for c,x in winners}) != len(winners):
        return None
    return [[x for _,x in winners] for _ in range(n)]


def _symmetric(s, degree, horizontal):
    groups = s.objects(degree,True)
    if not 2 <= len(groups) <= 64:
        return None
    winner = None
    for group in groups:
        rect = _crop(s.g,_box(group))
        if rect == (rect[::-1] if horizontal else [row[::-1] for row in rect]):
            if winner is not None:
                return None
            winner = rect
    return winner


def _outlines(s):
    for group in s.objects(4, True):
        if len(group) < 8:
            continue
        t,l,b,r = _box(group)
        if (b-t >= 2 and r-l >= 2 and len(group) == 2*(r-l+b-t)
                and all(y in (t,b) or x in (l,r) for y,x in group)):
            yield t,l,b,r


def _frame(s):
    """The only monochrome rectangular outline. Ignore non-frame clutter."""
    boxes = list(_outlines(s))
    return boxes[0] if len(boxes) == 1 else None


def _inside(s, *, size, mode):
    box = _frame(s)
    if not box:
        return None
    t,l,b,r = box
    h,w = size
    if mode == 'color':
        return [[s.g[t][l]]*w for _ in range(h)]
    sub = _crop(s.g,box,1)
    if mode == 'center':
        if len(sub)%2 and len(sub[0])%2:
            return [[sub[len(sub)//2][len(sub[0])//2]]]
        return None
    counts = Counter(x for row in sub for x in row if x != s.bg)
    if sum(counts.values()) > h*w:
        return None
    values = [x for x,n in counts.most_common() for _ in range(n)]
    values += [s.bg]*(h*w-len(values))
    return [values[r*w:(r+1)*w] for r in range(h)]


def _largest_outline(s, size):
    frames = [((r-l+1)*(b-t+1),s.g[t][l]) for t,l,b,r in _outlines(s)]
    frames.sort(reverse=True)
    if len(frames) >= 2 and frames[0][0] > frames[1][0]:
        return [[frames[0][1]]*size[1] for _ in range(size[0])]


def _enclosing(s):
    cells = [(r,c) for r,row in enumerate(s.g) for c,x in enumerate(row) if x == s.bg]
    walls = set()
    for group in _groups(s.g,cells,4,False):
        if any(r in (0,s.h-1) or c in (0,s.w-1) for r,c in group):
            continue
        walls.update(s.g[r+dy][c+dx] for r,c in group for dy,dx in _STEPS[:4])
    walls.discard(s.bg)
    if len(walls) == 1:
        return [[walls.pop()]]


def _modal_object(s, degree):
    groups = s.objects(degree,True)
    if not 3 <= len(groups) <= 80:
        return None
    shapes = Counter()
    for obj in groups:
        t,l,b,r = _box(obj)
        if (b-t+1)*(r-l+1)>100:
            return None
        shapes[tuple(map(bytes,_crop(s.g,(t,l,b,r))))] += 1
    best = shapes.most_common(2)
    if len(best)==2 and best[0][1] > best[1][1]:
        return list(map(list,best[0][0]))


def _biggest(s, size):
    areas = sorted((len(points), x) for x,points in s.colors.items())
    if not areas or len(areas)>1 and areas[-1][0] == areas[-2][0]:
        return None
    return [[areas[-1][1]]*size[1] for _ in range(size[0])]


def _component_diagonal(s, degree):
    if len(s.colors) != 1:
        return None
    color, = s.colors
    n = len(s.objects(degree,True))
    if not 1 <= n <= 30:
        return None
    return [[color if r == c else s.bg for c in range(n)] for r in range(n)]


def _blocks(s, color, k):
    """Count disjoint, filled k by k squares in reading order."""
    if color == s.bg:
        return None
    occupied = set()
    count = 0
    for r,c in s.ink:
        if (color is not None and color != s.g[r][c]) or (r,c) in occupied:
            continue
        if r+k > s.h or c+k > s.w:
            continue
        cells = [(i,j) for i in range(r,r+k) for j in range(c,c+k)]
        if all(s.g[i][j] == s.g[r][c] and (i,j) not in occupied for i,j in cells):
            occupied.update(cells)
            count += 1
    return count


def _walks(h,w):
    cells = list(range(h*w))
    yield 'rows', cells
    if min(h,w) == 1:
        return
    yield 'snake', [r*w+(w-1-c if r%2 else c) for r in range(h) for c in range(w)]
    yield 'checkerboard', [i for i in cells if sum(divmod(i,w))%2 == 0]
    yield 'center first', sorted(cells,key=lambda i:(i//w,abs(2*(i%w)-w+1)))
    yield 'columns', [r*w+c for c in range(w) for r in range(h)]


def _indicators(engine, pairs, size):
    h,w = size
    if not 2 <= h*w <= 36:
        return
    if any(len({v for row in out for v in row}) > 2 for s,out in pairs):
        return
    common = sorted(set.intersection(*(set(s.colors) for s,_ in pairs)))
    measures = [('cells',lambda s:len(s.ink)), ('colors',lambda s:len(s.colors))]
    for degree in (4,8):
        measures.append((f'objects with connectivity {degree}',lambda s,d=degree:len(s.objects(d,True))))
    for color in common:
        measures.append((f'color {color}',lambda s,x=color:len(s.colors.get(x,()))))
    if sum(len(s.ink) for s,_ in pairs) <= 650:
        for k in (2,3):
            for color in [None,*common]:
                measures.append((f'{k}x{k} solid blocks, color={color}', partial(_blocks,color=color,k=k)))
    for name, measure in measures:
        engine.tick()
        counts = [measure(s) for s,_ in pairs]
        if None in counts or len(set(counts)) < 2 or max(counts)>h*w:
            continue
        for order,walk in _walks(h,w):
            if max(counts) > len(walk):
                continue
            def indicator(s):
                count = measure(s)
                if count is None or not 0 <= count <= len(walk):
                    return None
                positions = set(walk[:count])
                return [[10+int(r*w+c in positions) for c in range(w)] for r in range(h)]
            engine.offer(f'count {name} into {h}x{w} {order}',5,indicator,recolor='marks',mask='binary')


def _minor_colors(s, transpose):
    if not s.colors:
        return None
    counts = Counter({x:len(v) for x,v in s.colors.items()})
    ordered = counts.most_common()
    if len(ordered)<2 or ordered[0][1] == ordered[1][1]:
        return None
    values = [x for x,n in ordered[1:]]
    return _transpose([values]) if transpose else [values]


def _ring(s, degree, arms, key=None):
    """A local ring may touch other objects, including objects of its own color."""
    counts = Counter()
    for r in range(1,s.h-1):
        for c in range(1,s.w-1):
            center = s.g[r][c]
            if center == s.bg or (key is not None and center != key):
                continue
            colors = {s.g[r+dy][c+dx] for dy,dx in _STEPS[:degree]}
            if len(colors) == 1 and center not in colors and s.bg not in colors:
                counts[colors.pop() if arms else center] += 1
    top = counts.most_common(2)
    if top and (len(top)==1 or top[0][1] > top[1][1]):
        return [[top[0][0]]]


def _nested(s, action):
    boxes = {x:_box(pts) for x,pts in s.colors.items()}
    found = []
    for key,(t,l,b,r) in boxes.items():
        if b-t < 2 or r-l < 2:
            continue
        if action in ('crop','mask'):
            if any(s.g[i][j] != key for i in (t,b) for j in (l,r)):
                continue
            inside = _crop(s.g,(t,l,b,r),1)
            if action == 'mask':
                inside = [[key if x != s.bg else x for x in row] for row in inside]
            found.append(inside)
        else:
            inner = [box for x,box in boxes.items() if t < box[0] and l < box[1] and box[2]<b and box[3]<r]
            if len(inner) == 1:
                found.append(_crop(s.g,inner[0]))
    if found and all(rect == found[0] for rect in found[1:]):
        return found[0]


def _bands(s):
    ordered = sorted(s.colors,key=lambda x:len(s.colors[x]),reverse=True)
    if len({len(points) for points in s.colors.values()}) != len(ordered) or len(ordered) < 2:
        return None
    n = 2*len(ordered)-1
    return [[ordered[min(r,c,n-1-r,n-1-c)] for c in range(n)] for r in range(n)]


def _count_regions(s, axis, degree):
    cells = [(r,c) for r,row in enumerate(s.g) for c,x in enumerate(row) if x == s.bg]
    n = sum(1 for _ in _groups(s.g,cells,degree,False))
    if 1 <= n <= 30:
        return [[s.bg]]*n if axis else [[s.bg]*n]


def _accent(s, degree):
    color = s.color_roles.get('rare')
    if color is None or len(s.colors)<2:
        return None
    groups = s.objects(degree,False)
    if not 2 <= len(groups) <= 40:
        return None
    scores = [sum(s.g[r][c]==color for r,c in obj) for obj in groups]
    if scores.count(max(scores)) == 1:
        return _crop(s.g,_box(groups[scores.index(max(scores))]))


def summarize(engine):
    pairs = list(zip(engine.scenes,engine.answers))
    dims = [(len(g),len(g[0])) for s,g in pairs]
    if any(h*w > 100 for h,w in dims):
        return
    uniform = all(len({x for row in g for x in row}) == 1 for _,g in pairs)
    fixed = len(set(dims)) == 1
    if fixed and uniform:
        size = dims[0]
        engine.offer(f'fill {size} with color of largest rectangular outline',3,
                     lambda s:_largest_outline(s,size))
        if size == (1,1):
            engine.offer('color surrounding enclosed empty regions',2,_enclosing)
            engine.offer('color inside a rectangular outline',2,partial(_inside,size=size,mode='center'))
            shared = sorted(set.intersection(*(set(s.colors) for s,_ in pairs)))
            for degree in (8,4):
                engine.offer(f'center of uniform {degree}-neighbor ring',2 if degree==8 else 3,
                             lambda s:_ring(s,degree,False))
                for key in [None,*shared]:
                    engine.offer(f'most common {degree}-neighbor ring around {key}',3+(key is not None),
                                 lambda s:_ring(s,degree,True,key))
    if all(1 < h*w < s.h*s.w for (h,w),(s,_) in zip(dims,pairs)):
        for action in ('crop','mask','object'):
            engine.offer(f'find nested {action} within color bounds',3,lambda s:_nested(s,action))
        for degree in (4,8):
            engine.offer(f'crop most frequent {degree}-connected colored shape', 2,
                         lambda s:_modal_object(s,degree))
            engine.offer(f'crop {degree}-connected object with most rare pixels',4,
                         lambda s:_accent(s,degree))
    if all(h==w==2*len(s.colors)-1 for (s,_),(h,w) in zip(pairs,dims)):
        engine.offer('concentric frames in descending area order',4,_bands)
    if uniform and all(1 in dim for dim in dims) and not fixed:
        for degree in (4,8):
            for axis,name in enumerate(('row','column')):
                engine.offer(f'count {degree}-connected empty regions into a {name}',4,
                             lambda s:_count_regions(s,axis,degree))
    if engine.groups:
        return
    if all(h==w for h,w in dims) and len(set(dims)) > 1:
        for degree in (4,8):
            engine.offer(f'diagonal of {degree}-connected object count',4,
                         lambda s: _component_diagonal(s,degree))
    if all(h <= s.h and w <= s.w for (s,_),(h,w) in zip(pairs,dims)):
        for degree in (4,8):
            for horizontal in (False,True):
                axis = 'horizontal' if horizontal else 'vertical'
                engine.offer(f'crop only {degree}-connected object with {axis} symmetry',4,
                             lambda s:_symmetric(s,degree,horizontal))
    if all(len(set(map(tuple,g))) == 1 for s,g in pairs):
        engine.offer('list largest colors as bars in spatial order',5,_largest_bars)
    if all(1 in d for d in dims):
        for transpose in (False,True):
            engine.offer('list colors by frequency except most common, transpose='+str(transpose),5,
                         lambda s:_minor_colors(s,transpose))
    if not fixed:
        return
    size = dims[0]
    if uniform:
        engine.offer(f'fill {size} with largest color',4,lambda s:_biggest(s,size))
    if _frame(pairs[0][0]):
        for mode in ('color','pack'):
            engine.offer(f'find rectangular outline, {mode} in {size}',4,partial(_inside,size=size,mode=mode))
    _indicators(engine,pairs,size)
