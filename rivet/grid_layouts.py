"""Small compositional rules for making and reading gridded layouts."""
from collections import Counter, defaultdict
from functools import partial

from .grid_relations import _expression, _paint
from .grid_search import _GEOMETRY, _transpose


def _dims(g):
    return len(g), len(g[0])


def _block_tiles(engine, pairs, ny, nx):
    """Each input symbol emits one small tile. Learn a common motif, never an image."""
    if not 2 <= ny*nx <= 36:
        return
    for absolute in (False, True):
        slots = defaultdict(list)
        for s, out in pairs:
            engine.tick()
            for r, row in enumerate(s.g):
                for c, x in enumerate(row):
                    key = x if absolute else x != s.bg
                    block = [line[c*nx:c*nx+nx] for line in out[r*ny:r*ny+ny]]
                    slots[key].append((s, x, block))
        if any(len(examples) < 2 for examples in slots.values()) or len(slots) > 5:
            continue
        table = {}
        for key, examples in slots.items():
            tile = [[_expression([(s, x, block[r][c]) for s,x,block in examples])
                     for c in range(nx)] for r in range(ny)]
            if any(None in row for row in tile):
                break
            table[key] = tile
        else:
            def apply(s):
                if s.h*ny > 30 or s.w*nx > 30:
                    return None
                output = []
                for row in s.g:
                    keys = [x if absolute else x != s.bg for x in row]
                    if not all(k in table for k in keys):
                        return None
                    for r in range(ny):
                        stripe = [_paint(s,x,label) for x,k in zip(row,keys) for label in table[k][r]]
                        if None in stripe:
                            return None
                        output.append(stripe)
                return output
            label = 'color' if absolute else 'occupancy'
            engine.offer(f'replace cells by {ny}x{nx} tiles by {label}', 5+absolute+len(table), apply)
            if not absolute:
                return


def _fractal(s, *, selector, invert):
    if s.h**2 > 30 or s.w**2 > 30:
        return None
    if selector in ('rare','common') and selector not in s.color_roles:
        return None
    def active(x):
        if type(selector) is int:
            return x == selector
        if selector == 'foreground':
            return x != s.bg
        return x == s.color_roles[selector]
    source = s.g
    if invert:
        if len(s.colors) != 1:
            return None
        value, = s.colors
        source = [[value if x == s.bg else s.bg for x in row] for row in s.g]
    return [[x if active(y) else s.bg for y in band for x in row] for band in s.g for row in source]


def _reduce(s, *, ny, nx, mode):
    if s.h % ny or s.w % nx:
        return None
    result = []
    for r in range(0, s.h, ny):
        line = []
        for c in range(0, s.w, nx):
            counts = Counter(x for row in s.g[r:r+ny] for x in row[c:c+nx])
            if mode == 'ink':
                counts.pop(s.bg, None)
                if not counts:
                    line.append(s.bg)
                    continue
            amount = (min if mode == 'rarest' else max)(counts.values())
            best = [x for x,n in counts.items() if n == amount]
            if len(best) != 1:
                return None
            line.append(best[0])
        result.append(line)
    return result


def _corner(s, *, h, w, row, col):
    if s.h < h or s.w < w:
        return None
    r,c = (s.h-h)*row//2, (s.w-w)*col//2
    return [line[c:c+w] for line in s.g[r:r+h]]


def _counts(s, background, order):
    counts = Counter(x for row in s.g for x in row)
    if not background:
        counts.pop(s.bg, None)
    if order == 'appearance':
        return list(counts.items())
    return sorted(counts.items(), key=lambda item:item[1], reverse=order == 'descending')


def _bars(s, *, background, order, transpose, flip, single):
    items = _counts(s, background, order)
    if not items or max(n for _, n in items) > 30 and not single:
        return None
    height = 1 if single else max(n for _, n in items)
    out = [[x if n > r else s.bg for x,n in items] for r in range(height)]
    if flip:
        out.reverse()
    return _transpose(out) if transpose else out


def _unary(s, *, measure, layout, size):
    value = measure(s)
    if not 1 <= value <= 30:
        return None
    h,w = size or ((value,1) if layout == 'col' else (1,value))
    if value > h*w:
        return None
    return [[10+int(i*w+j < value) for j in range(w)] for i in range(h)]


def _summaries(engine, pairs, dims):
    first = dims[0]
    fixed = len(set(dims)) == 1
    if all(h == 1 or w == 1 for h,w in dims) or all(h*w <= 90 for h,w in dims):
        for transpose in (False, True):
            for background in (False, True):
                stats = [_counts(s,background,'appearance') for s,_ in pairs]
                if not all(len(items) == size[int(not transpose)] for items,size in zip(stats,dims)):
                    continue
                single = all(size[int(transpose)] == 1 for size in dims)
                if not single and not all(max(n for _,n in items) == size[int(transpose)]
                                          for items,size in zip(stats,dims)):
                    continue
                if single and not background:
                    continue  # Already tested by the foreground palette rules.
                for order in ('appearance', 'descending', 'ascending'):
                    for flip in ((False,) if single else (False, True)):
                        engine.offer(f'color histogram, order={order}, include background={background}, '
                                     f'transpose={transpose}, reverse={flip}', 4+background,
                                     partial(_bars, background=background, order=order,
                                             transpose=transpose,flip=flip,single=single))
    if fixed and first == (1,1):
        for name, transform in _GEOMETRY[1:]:
            if len({transform(s.g)==s.g for s,_ in pairs}) == 2:
                engine.offer(f'classify by {name} symmetry', 3,
                             lambda s:[[10+int(transform(s.g)==s.g)]], recolor='marks', mask='binary')
        return
    if any(len({x for row in out for x in row}) > 2 for _,out in pairs):
        return
    layout = 'col' if all(w == 1 for h,w in dims) else 'row'
    if not fixed and not all(1 in size for size in dims):
        return
    if fixed and first[0]*first[1] > 36:
        return
    for name, measure in [('marks', lambda s:len(s.ink)), ('ink colors', lambda s:len(s.colors)),
                          ('4-connected objects', lambda s:len(s.objects(4,False))),
                          ('8-connected objects', lambda s:len(s.objects(8,False)))]:
        counts = [measure(s) for s,_ in pairs]
        if len(set(counts)) < 2:
            continue
        if not fixed and any(n != h*w for n,(h,w) in zip(counts,dims)):
            continue
        engine.offer('unary count of '+name, 4, partial(_unary,measure=measure,layout=layout,
                     size=first if fixed else None),recolor='marks',mask='binary')
        if not fixed and all(len(s.colors) == 1 for s,_ in pairs):
            def repeated(s):
                if len(s.colors) != 1:
                    return None
                n = measure(s)
                if not 1 <= n <= 30:
                    return None
                row = [next(iter(s.colors))]*n
                return _transpose([row]) if layout == 'col' else [row]
            engine.offer('repeat foreground color once per '+name, 4, repeated)


def propose_layouts(engine):
    pairs = list(zip(engine.scenes,engine.answers))
    dims = [_dims(out) for _,out in pairs]
    if all(h % s.h == w % s.w == 0 for (s,_),(h,w) in zip(pairs,dims)):
        factors = {(h//s.h,w//s.w) for (s,_),(h,w) in zip(pairs,dims)}
        if len(factors) == 1:
            _block_tiles(engine,pairs,*next(iter(factors)))
        if all((s.h**2,s.w**2) == size for (s,_), size in zip(pairs,dims)):
            for color in sorted(set.intersection(*(set(s.colors) for s,_ in pairs))):
                engine.offer(f'self tile at color {color}', 4,
                             partial(_fractal,selector=color,invert=False))
            for selector in ('rare','common','background','foreground'):
                for invert in (False,True):
                    if selector == 'foreground' and not invert:
                        continue
                    engine.offer(f'self tile at {selector} cells, invert={invert}', 4+invert,
                                 partial(_fractal,selector=selector,invert=invert),recolor=True)
    if all(s.h % h == s.w % w == 0 for (s,_),(h,w) in zip(pairs,dims)):
        blocks = {(s.h//h,s.w//w) for (s,_),(h,w) in zip(pairs,dims)}
        if len(blocks) == 1:
            ny,nx = next(iter(blocks))
            for mode in ('ink','dominant','rarest'):
                engine.offer(f'reduce {ny}x{nx} blocks by {mode} color', 4,
                             partial(_reduce,ny=ny,nx=nx,mode=mode),recolor=True)
    if len(set(dims)) == 1 and all(s.h >= dims[0][0] and s.w >= dims[0][1] for s,_ in pairs):
        h,w = dims[0]
        for rx,vert in enumerate(('top','middle','bottom')):
            for cx,horiz in enumerate(('left','center','right')):
                engine.offer(f'crop {h}x{w} at {vert} {horiz}', 5,
                             partial(_corner,h=h,w=w,row=rx,col=cx))
    _summaries(engine,pairs,dims)
