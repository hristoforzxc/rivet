"""Small object and neighborhood rules inferred solely from labeled grid pairs."""
from collections import Counter, defaultdict
from functools import partial

from .grid_search import _box, _crop, _shape, _STEPS, _GEOMETRY, _resize, _panels, _transpose
from .grid_ranking import simple_fit


def _paint(scene, own, label):
    if label == 'self':
        return own
    return scene.color_roles.get(label, label if isinstance(label, int) else None)


def _expression(samples):
    # Prefer a relation to an object or the background over a palette literal.
    for label in ('self', 'background'):
        if all(_paint(s, x, label) == y for s, x, y in samples):
            return label
    palette = {y for _, _, y in samples}
    if len(palette) == 1:
        return next(iter(palette))
    for label in ('rare', 'common'):
        if all(_paint(s, x, label) == y for s, x, y in samples):
            return label
    return None


def _properties(scene, degree):
    objects = scene.objects(degree, True)
    areas = sorted(set(map(len, objects)))
    ranks = {size: min(i+1, 8) for i, size in enumerate(areas)}
    shapes = [_shape(obj) for obj in objects]
    counts = Counter(shapes)
    for obj, shape in zip(objects, shapes):
        r, c = obj[0]
        top, left, bottom, right = _box(obj)
        h, w = bottom-top+1, right-left+1
        yield obj, scene.g[r][c], {
            'aspect': (w > h)-(w < h), 'area': len(obj), 'size rank': ranks[len(obj)],
            'width': w, 'height': h, 'area parity': len(obj) % 2,
            'frame': len(obj) == w*h-max(0, w-2)*max(0, h-2),
            'touches edge': top == 0 or left == 0 or bottom+1 == scene.h or right+1 == scene.w,
            'repetitions': counts[shape], 'shape': shape,
            'vertical symmetry': shape == tuple(sorted((y, w-1-x) for y, x in shape)),
            'horizontal symmetry': shape == tuple(sorted((h-1-y, x) for y, x in shape)),
        }


def _repaint(scene, *, key, table, degree):
    out = scene.canvas()
    for obj, color, props in _properties(scene, degree):
        target = _paint(scene, color, table.get(props[key]))
        if target is None:
            return None
        for r, c in obj:
            out[r][c] = target
    return out


def _object_rules(engine, pairs, degree):
    rows = []
    for scene, answer in pairs:
        engine.tick()
        for obj, own, props in _properties(scene, degree):
            colors = {answer[r][c] for r, c in obj}
            if len(colors) != 1:
                return
            rows.append((props, (scene, own, next(iter(colors)))))
    if not rows:
        return
    for key in rows[0][0]:
        engine.tick()
        groups = defaultdict(list)
        for props, example in rows:
            groups[props[key]].append(example)
        if len(groups) > 8 or any(len(v) < 2 for v in groups.values()):
            continue
        table = {k: _expression(samples) for k, samples in groups.items()}
        if None in table.values():
            continue
        if key == 'shape' and any(len(k) > 32 for k in table):
            continue
        legend = '' if key == 'shape' else ' (' + ', '.join(f'{k}:{v}' for k,v in table.items()) + ')'
        engine.offer(f'repaint {degree}-connected objects by {key}'+legend,
                     3 + len(groups) + 2*(key == 'shape'),
                     partial(_repaint, key=key, table=table, degree=degree))


def _stamp(scene, *, offsets, anchor):
    grid = scene.canvas()
    for r, c in scene.ink:
        color = scene.g[r][c]
        if anchor is not None and anchor != color:
            continue
        for dy, dx, paint in offsets:
            y, x = r+dy, c+dx
            if not scene.inside(y, x) or scene.g[y][x] != scene.bg:
                continue
            value = _paint(scene, color, paint)
            if value is None or grid[y][x] not in (scene.bg, value):
                return None
            grid[y][x] = value
    return grid


def _offset_rules(engine, pairs):
    shared = set.intersection(*(set(s.colors) for s, _ in pairs))
    for anchor in [None, *sorted(shared)]:
        if anchor is not None and all(len(s.colors) == 1 for s, _ in pairs):
            continue
        sites = [(s, out, r, c) for s, out in pairs
                 for r, c in (s.ink if anchor is None else s.colors[anchor])]
        if not 2 <= len(sites) <= 128:
            continue
        stamps = []
        for dr in range(-3, 4):
            engine.tick()
            for dc in range(-3, 4):
                samples = []
                for s, out, r, c in sites:
                    y, x = r+dr, c+dc
                    if not s.inside(y, x) or s.g[y][x] != s.bg:
                        continue
                    if out[y][x] == s.bg:
                        break
                    samples.append((s, s.g[r][c], out[y][x]))
                else:
                    if len(samples) >= 2 and (label := _expression(samples)) is not None:
                        stamps.append((dr, dc, label))
        if stamps:
            label = 'each mark' if anchor is None else f'color {anchor}'
            engine.offer(f'stamp {len(stamps)} learned offsets around {label}', 5 + len(stamps) + (anchor is not None),
                         partial(_stamp, offsets=stamps, anchor=anchor))


_DIRECTIONS = ('right', 'below', 'left', 'above', 'SE', 'SW', 'NW', 'NE')


def _cell_fields(s):
    """Local colors and shape predicates. No absolute position enters a rule."""
    coords = [(r, c) for r in range(s.h) for c in range(s.w)]
    bg = s.bg
    ink = [x != bg for row in s.g for x in row]
    rows = [sum(x != bg for x in row) for row in s.g]
    cols = [sum(x != bg for x in col) for col in zip(*s.g)]
    fields = {
        'ink': ink,
        'cell': [x for row in s.g for x in row],
        'row-column crossing': [bool(rows[r] and cols[c]) for r,c in coords],
        'row occupied': [bool(rows[r]) for r,c in coords],
        'column occupied': [bool(cols[c]) for r,c in coords],
        'edge': [r in (0, s.h-1) or c in (0, s.w-1) for r,c in coords],
        'row marks': [rows[r] for r,c in coords],
        'column marks': [cols[c] for r,c in coords],
    }
    colors = {key: [s.color_roles.get(key, -1)]*len(coords) for key in ('background', 'rare', 'common')}
    near = []
    for (dy, dx), name in zip(_STEPS, _DIRECTIONS):
        # Scan far-to-near so every cell sees the first mark on its ray in O(1).
        adjacent = [bg]*len(coords)
        visible = [bg]*len(coords)
        order = reversed(coords) if dy > 0 or (not dy and dx > 0) else coords
        for r,c in order:
            y,x = r+dy, c+dx
            if s.inside(y,x):
                i = r*s.w+c
                adjacent[i] = s.g[y][x]
                visible[i] = adjacent[i] if adjacent[i] != bg else visible[y*s.w+x]
        near.append(adjacent)
        colors['nearest '+name] = visible
        colors['neighbor '+name] = adjacent
        fields['sees '+name] = [x != bg for x in visible]
        fields['neighbor '+name] = adjacent
        fields['touches '+name] = [x != bg for x in adjacent]
    for group, directions in [('orthogonal', near[:4]), ('diagonal', near[4:]), ('all', near)]:
        neighbors = list(zip(*directions))
        fields[group+' marks'] = [len(xs)-xs.count(bg) for xs in neighbors]
        fields[group+' same'] = [xs.count(x) for xs,x in zip(neighbors,fields['cell'])]
        fields[group+' colors'] = [len(set(xs)-{bg}) for xs in neighbors]
        colors[group+' neighbor'] = [next((x for x in xs if x != bg), bg) for xs in neighbors]
    return fields, colors


def _selectors(fields, changed, forbidden):
    """Find one or two conditions that cover every edit and no conflicting cell."""
    if not forbidden:
        yield ()
        return
    first = changed[0]
    filters = []
    for name, values in fields.items():
        value = values[first]
        if not all(values[i] == value for i in changed):
            continue
        # Only evaluate masks over disallowed edits. Correctly painted cells
        # already have an identical value for each condition that survives.
        mask = int.from_bytes(bytes(values[i] == value for i in forbidden))
        test = name, value
        if not mask:
            yield (test,)
        else:
            filters.append((test, mask))
    for i, (left, a) in enumerate(filters):
        for right, b in filters[i+1:]:
            if not a & b:
                yield left, right


def _cell_rules(engine, pairs):
    outcomes = [x for _, answer in pairs for row in answer for x in row]
    changed = [i for i,(a,b) in enumerate(zip((x for s,_ in pairs for row in s.g for x in row),outcomes)) if a != b]
    if len(changed) < 2 or len(outcomes) < 20:
        return
    # With different target colors a literal paint is impossible. All
    # remaining expressions read a palette role, a neighbor, or the first
    # visible mark on a ray. One counterexample rules out every selector.
    first = outcomes[changed[0]]
    constant = all(outcomes[i] == first for i in changed)
    if not constant:
        for s, target in pairs:
            engine.tick()
            roles = set(s.color_roles.values())
            for r, row in enumerate(target):
                for c, y in enumerate(row):
                    if s.g[r][c] == y or y in roles:
                        continue
                    for dr, dc in _STEPS:
                        a, b = r+dr, c+dc
                        while s.inside(a, b) and s.g[a][b] == s.bg:
                            a, b = a+dr, b+dc
                        if s.inside(a, b) and s.g[a][b] == y:
                            break
                    else:
                        return
    cache = {}
    def views(scene):
        if scene not in cache:
            cache[scene] = _cell_fields(scene)
        return cache[scene]
    fields, colors = defaultdict(list), defaultdict(list)
    for s, _ in pairs:
        engine.tick()
        props, actions = views(s)
        for key, values in props.items():
            fields[key].extend(values)
        for key, values in actions.items():
            colors[key].extend(values)
    if constant:
        colors[first] = [first]*len(outcomes)

    def apply(scene, *, action, tests):
        props, palette = views(scene)
        g = scene.canvas()
        for i in range(scene.h*scene.w):
            if all(props[key][i] == value for key, value in tests):
                y = action if isinstance(action, int) else palette[action][i]
                if y < 0:
                    return None
                g[i//scene.w][i%scene.w] = y
        return g

    for action, values in colors.items():
        engine.tick()
        if any(values[i] != outcomes[i] for i in changed):
            continue
        forbidden = [i for i,(a,b) in enumerate(zip(outcomes, values)) if a != b]
        for n, tests in enumerate(_selectors(fields, changed, forbidden)):
            if n >= 8:
                break
            label = ' and '.join(f'{k}={v}' for k,v in tests) or 'all cells'
            engine.offer(f'paint {action} if {label}', 6+len(tests), partial(apply, action=action, tests=tests))


def _tiles(s):
    tiles = {name: fn(s.g) for name, fn in _GEOMETRY}
    tiles['blank'] = s.canvas(blank=True)
    return {name: tile for name, tile in tiles.items() if len(tile) == s.h and len(tile[0]) == s.w}


def _mosaic(s, *, layout, nx, ny):
    if nx*s.w > 30 or ny*s.h > 30:
        return None
    tiles = _tiles(s)
    if not all(key in tiles for key in layout):
        return None
    return [[color for key in layout[r*nx:(r+1)*nx] for color in tiles[key][i]]
            for r in range(ny) for i in range(s.h)]


def _mosaics(engine, pairs, ny, nx):
    # A single geometric operation must explain the entire tile on every pair.
    if ny*nx > 16:
        return
    choices = None
    for s, out in pairs:
        engine.tick()
        tiles = _tiles(s)
        pieces = [[row[c:c+s.w] for row in out[r:r+s.h]]
                  for r in range(0, len(out), s.h) for c in range(0, len(out[0]), s.w)]
        if choices is None:
            choices = [list(tiles) for _ in pieces]
        for i, piece in enumerate(pieces):
            choices[i] = [k for k in choices[i] if tiles.get(k) == piece]
            if not choices[i]:
                return
    for layout in dict.fromkeys(tuple(group[i] for group in choices) for i in (0, -1)):
        if len(set(layout)) == 1 and layout[0] in ('blank', 'identity'):
            continue
        names = ', '.join(layout)
        if len(names) > 106:
            names = f'{len(set(layout))} orientations'
        engine.offer(f'mosaic {ny}x{nx}: {names}', 3 + len(set(layout)),
                     partial(_mosaic, layout=layout, ny=ny, nx=nx))


def _select_panel(scene, vertical, count, score, select):
    panels = _panels(scene, vertical, count)
    if not panels:
        return None
    values = [score(p, scene.bg) for p in panels]
    target = select(values)
    if values.count(target) == 1:
        return panels[values.index(target)]


def _choose_object(scene, degree, key):
    groups = scene.objects(degree, False)
    if len(groups) < 2:
        return None
    if key == 'repeated shape':
        shapes = [_shape(g) for g in groups]
        counts = Counter(shapes)
        if max(counts.values()) == 1:
            return None
        scores = [counts[shape] for shape in shapes]
    elif key == 'most colors':
        scores = [len({scene.g[r][c] for r,c in obj}) for obj in groups]
    else:
        scores = []
        for obj in groups:
            r, c, y, x = _box(obj)
            scores.append((y-r+1)*(x-c+1)-len(obj))
    if min(scores) == max(scores) and key != 'repeated shape':
        return None
    selected = groups[scores.index(max(scores))]
    return _crop(scene.g, _box(selected))


def _palette_line(scene, *, order, vertical, repeat):
    colors = list(scene.colors)
    if not colors:
        return None
    if order == 'ascending' or order == 'descending':
        colors.sort(key=lambda x: len(scene.colors[x]), reverse=order == 'descending')
    if repeat:
        colors = [x for x in colors for _ in scene.colors[x]]
    if not 1 <= len(colors) <= 30:
        return None
    return _transpose([colors]) if vertical else [colors]


def _layouts(engine, pairs):
    dims = [(len(out), len(out[0])) for _, out in pairs]
    if all(h <= s.h and w <= s.w for (s, _), (h,w) in zip(pairs, dims)):
        for degree in (4,8):
            for key in ('repeated shape', 'most colors', 'most empty space'):
                engine.offer(f'crop {degree}-connected object with {key}', 3,
                             lambda s: _choose_object(s, degree, key))
    if all(h % s.h == w % s.w == 0 for (s,_),(h,w) in zip(pairs,dims)):
        factors = {(h//s.h, w//s.w) for (s,_),(h,w) in zip(pairs,dims)}
        if len(factors) == 1:
            _mosaics(engine, pairs, *next(iter(factors)))
        for name, factor in (('all colors', lambda s: len(s.colors) + int(len(s.ink) < s.h*s.w)),
                             ('ink colors', lambda s: len(s.colors)), ('marked cells', lambda s: len(s.ink)),
                             ('objects', lambda s: len(s.objects(4, False)))):
            if not all((s.h*factor(s),s.w*factor(s)) == shape for (s,_),shape in zip(pairs,dims)):
                continue
            def resize(s):
                size = factor(s)
                return _resize(s, size, size, mode) if size else None
            for mode in ('stretch', 'tile', 'mirror tile'):
                engine.offer(f'{mode} by number of {name}', 4, resize)
    for vertical in (False, True):
        if all((w if vertical else h) == 1 for h,w in dims):
            for order in ('first appearance', 'ascending', 'descending'):
                for repeat in (False, True):
                    engine.offer(f'list foreground colors by {order} frequency, repeat={repeat}', 4,
                                 partial(_palette_line, order=order, vertical=vertical, repeat=repeat))
        for count in (2, 3, 4):
            if not all(((s.h//count, s.w) if vertical else (s.h, s.w//count)) == size
                       for (s,_),size in zip(pairs,dims)):
                continue
            for key, score in (('colors',lambda g,b: len({x for row in g for x in row})),
                               ('marks',lambda g,b: sum(x != b for row in g for x in row)),
                               ('mirror axes',lambda g,b: int(g==g[::-1])+int(all(r==r[::-1] for r in g)))):
                for select in (min, max):
                    engine.offer(f'select 1 of {count} panels by {select.__name__} {key}', 4,
                                 lambda s: _select_panel(s,vertical,count,score,select))


def _complete_copies(s, degree):
    parts = sorted(s.objects(degree, False), key=len, reverse=True)
    if not 2 <= len(parts) <= 40 or len(parts[0]) > 128 or len(parts[0]) == len(parts[-1]):
        return None
    template = {(r,c):s.g[r][c] for r,c in parts[0]}
    g = s.canvas()
    for part in parts[1:]:
        if len(part) == len(template):
            continue
        a,b = part[0]
        offsets = [(a-r, b-c) for (r,c),x in template.items() if x == s.g[a][b]]
        cells = set(part)
        valid = []
        for dy,dx in offsets:
            if not all(template.get((r-dy,c-dx)) == s.g[r][c] for r,c in part):
                continue
            if all(s.inside(r+dy,c+dx) and ((r+dy,c+dx) in cells or g[r+dy][c+dx] == s.bg)
                   for r,c in template):
                valid.append((dy,dx))
                if len(valid) > 1:
                    return None
        if not valid:
            return None
        dy,dx = valid[0]
        for (r,c),color in template.items():
            g[r+dy][c+dx] = color
    return g


def _lattice(scene, marked):
    g = scene.canvas()
    changed = False
    for color, points in scene.colors.items():
        if len(points) < 2:
            continue
        r,c = points[0]
        dy,dx = points[1][0]-r, points[1][1]-c
        if any((y,x) != (r+i*dy,c+i*dx) for i,(y,x) in enumerate(points)):
            continue
        while scene.inside(r-dy,c-dx):
            r,c = r-dy,c-dx
        while scene.inside(r,c):
            if g[r][c] == scene.bg:
                g[r][c] = 10 if marked else color
                changed = True
            r,c = r+dy,c+dx
    return g if changed else scene.g


def _extent(s, style, marked):
    g = s.canvas()
    for color, points in s.colors.items():
        top, left, bottom, right = _box(points)
        for r in range(top,bottom+1):
            for c in range(left,right+1):
                edges = (r in (top,bottom)) + (c in (left,right))
                if edges >= style and g[r][c] == s.bg:
                    g[r][c] = 10 if marked else color
    return g


def induce(engine, same, *, reoriented=False):
    pairs = list(zip(engine.scenes, engine.answers))
    if not same:
        _layouts(engine, pairs)
        return
    changes = [(s, x, y) for s, answer in pairs for a, b in zip(s.g, answer)
               for x, y in zip(a, b) if x != y]
    if not changes:
        return
    from .grid_motion import infer_motion
    infer_motion(engine, pairs, reoriented=reoriented)
    from .grid_dynamics import infer_dynamics
    infer_dynamics(engine, pairs)
    if all(x != s.bg for s, x, _ in changes):
        if not reoriented:
            for degree in (4, 8):
                _object_rules(engine, pairs, degree)
        from .grid_objects import infer_objects
        infer_objects(engine)
    if all(x == s.bg for s, x, _ in changes):
        from .grid_patterns import complete_patterns
        complete_patterns(engine, pairs, changes)
        from .grid_routes import extend_paths
        extend_paths(engine, pairs, changes)
        from .grid_completion import infer_completion
        infer_completion(engine, pairs, changes)
        if not reoriented:
            _offset_rules(engine, pairs)
        for degree in (4, 8):
            engine.offer(f'complete translated partial copies of largest {degree}-connected object', 5,
                         lambda s: _complete_copies(s, degree))
        # Only a clash between different colors can depend on scan order.
        for marked in (False, True):
            if reoriented and (marked or all(len(s.colors) <= 1 for s in engine.scenes)):
                continue
            engine.offer('extend equally spaced marks by their vector', 4,
                         lambda s: _lattice(s, marked), recolor='marks' if marked else False)
            for style, label in enumerate(('fill', 'outline', 'mark corners of')):
                engine.offer(f'{label} bounding box of each color', 4,
                             lambda s: _extent(s, style, marked), recolor='marks' if marked else False)
    if not engine.groups and not reoriented:
        _cell_rules(engine, pairs)
    from .grid_paint import propose_paint
    propose_paint(engine, pairs, changes)
    if not engine.groups:
        from .grid_regions import infer_regions
        infer_regions(engine, pairs, changes)
    if not engine.groups:
        from .grid_spatial import infer_spatial
        infer_spatial(engine, pairs, changes)
    if not simple_fit(engine.groups):
        from .grid_rearrange import infer_rearrange
        infer_rearrange(engine, pairs, changes)
    if not engine.groups:
        from .grid_extensions import infer_extensions
        infer_extensions(engine, pairs, changes)
    if not engine.groups:
        from .grid_legends import infer_legends
        infer_legends(engine, pairs, changes)
    if not engine.groups:
        from .grid_mixed import infer_mixed
        infer_mixed(engine, pairs, changes)
