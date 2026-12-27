"""Complete empty cells from connected regions, local symmetries and line templates."""
from collections import Counter
from functools import partial

from .grid_search import _bar, _box, _groups, _STEPS, _transpose


def _frame_corners(s, top, left, bottom, right):
    """Join the sides at real corners. A continuous rail does not turn there."""
    for r, dr in ((top-1, -1), (bottom+1, 1)):
        for c, dc in ((left-1, -1), (right+1, 1)):
            if not s.inside(r, c):
                continue
            if s.g[r][c] == s.bg:
                return False
            for y, x in ((r+dr, c), (r, c+dc)):
                if s.inside(y, x) and s.g[y][x] == s.g[r][c]:
                    return False
    return True


def _empty_regions(s):
    empty = [(r, c) for r, row in enumerate(s.g) for c, x in enumerate(row) if x == s.bg]
    parts = list(_groups(s.g, empty, 4, False))
    if not parts:
        return
    low, high = min(map(len, parts)), max(map(len, parts))
    for part in parts:
        top, left, bottom, right = _box(part)
        edges = (top == 0) + 2*(left == 0) + 4*(bottom+1 == s.h) + 8*(right+1 == s.w)
        h, w = bottom-top+1, right-left+1
        area = len(part)
        framed = area == h*w and edges in (0, 1, 2, 4, 8) and _frame_corners(s, top, left, bottom, right)
        yield part, {
            'area extremes': (area == high) - (area == low) + 1 if area in (low, high) and high != low else None,
            'largest area': 0 if area == high else None,
            'smallest area': 0 if area == low else None,
            'touched sides': edges,
            'interior or exterior': int(bool(edges)),
            'square holes': 0 if not edges and area == h*w and h == w else None,
            'rectangular holes': 0 if not edges and area == h*w else None,
            'frames, optionally clipped on one side': 0 if framed else None,
            'rectangles bounded above and below': 0 if area == h*w and edges in (0, 2, 8) else None,
            'rectangles bounded left and right': 0 if area == h*w and edges in (0, 1, 4) else None,
            'hole area parity': area % 2 if not edges else None,
            'hole span': h if not edges and h == w else None,
        }


def _region_rules(engine, pairs, paints):
    # If a label splits an empty component, no whole-component rule can fit.
    cache = {}

    def regions(s):
        if s not in cache:
            cache[s] = list(_empty_regions(s))
        return cache[s]

    for s, target in pairs:
        engine.tick()
        for cells, _ in regions(s):
            r, c = cells[0]
            if any(target[y][x] != target[r][c] for y, x in cells):
                return

    def classify(s, key):
        out = s.canvas()
        for cells, props in regions(s):
            label = props[key]
            if label is not None:
                for r, c in cells:
                    out[r][c] = 10 + label
        return out

    def propagate(s, seed):
        if seed == 'rare':
            seed = s.color_roles.get(seed)
        if seed not in s.colors:
            return None
        neighbors = {(r+dy, c+dx) for r, c in s.colors[seed] for dy, dx in _STEPS[:4]}
        out = s.canvas()
        for cells, _ in regions(s):
            if not neighbors.isdisjoint(cells):
                for r, c in cells:
                    out[r][c] = seed
        return out

    keys = next(props for s, _ in pairs for _, props in regions(s))
    for key in keys:
        cost = 7 if key == 'hole span' else 5 if key.startswith('rectangles bounded') else 4
        engine.offer('fill empty regions by '+key, cost,
                     partial(classify, key=key), recolor='marks', mask='occupancy')
    if len(paints) == 1 and all(next(iter(paints)) in s.colors for s, _ in pairs):
        color, = paints
        engine.offer(f'flood empty regions adjoining color {color}', 5, partial(propagate, seed=color))
    if all('rare' in s.color_roles for s, _ in pairs):
        engine.offer('flood empty regions adjoining rare marks', 5, partial(propagate, seed='rare'))


def _alternating_fill(s):
    wall = s.color_roles.get('common')
    if wall is None or len(s.colors) != 3:
        return None
    palette, queue = {}, []
    for color, cells in s.colors.items():
        if color == wall:
            continue
        for r, c in cells:
            if palette.setdefault((r+c) % 2, color) != color:
                return None
            queue.append((r, c))
    if len(palette) != 2:
        return None
    out = s.canvas()
    for r, c in queue:
        for dy, dx in _STEPS[:4]:
            i, j = r+dy, c+dx
            if s.inside(i, j) and out[i][j] == s.bg:
                out[i][j] = palette[(i+j) % 2]
                queue.append((i, j))
    return out


def _rotation_center(s):
    """Vote for doubled pivots from same-color pairs.

    Each pair implies one half-turn center and one clockwise center. The
    reverse quarter turn contributes an equal number of matches. With at most
    80 marks the tally requires at most 6,400 pair comparisons per scene.
    """
    if not 4 <= len(s.ink) <= 80:
        return None
    votes, complete = Counter(), Counter()
    for points in s.colors.values():
        size = len(points)
        score = Counter()
        for r, c in points:
            for y, x in points:
                score[r+y, c+x] += 1
                score[y-c+x+r, x+r-y+c] += 2
        for center, count in score.items():
            if (center[0]-center[1]) % 2 == 0:
                votes[center] += count
                if count == 3*size:
                    complete[center] += 1
    # Resolve equal support only if one center preserves more entire colors.
    scores = {p: (n, complete[p]) for p, n in votes.items() if n > 3}
    if scores:
        best = max(scores.values())
        winners = [p for p, score in scores.items() if score == best]
        if len(winners) == 1:
            return winners[0]


def _pivot(s, source):
    # Doubled coordinates allow even-sized objects to pivot between cells.
    if source == 'cross':
        r, c = _bar(s, False), _bar(s, True)
        if r is not None and c is not None:
            return 2*r, 2*c
        return None
    box = s.bounds if source == 'ink' else _box(s.colors.get(s.color_roles.get(source)))
    if box:
        top, left, bottom, right = box
        return top+bottom, left+right


def _reflect(s, center, mode, mark):
    pivot = center(s)
    if not pivot:
        return None
    ry, cx = pivot
    if mode == 'quarter turns' and (ry-cx) % 2:
        return None
    out = s.canvas()
    for r, c in s.ink:
        if mode == 'quarter turns':
            a, b = (ry-cx)//2, (ry+cx)//2
            images = ((ry-r, cx-c), (a+c, b-r), (b-c, r-a))
        elif mode == 'both axes':
            images = ((ry-r, cx-c), (r, cx-c), (ry-r, c))
        elif mode == 'half turn':
            images = ((ry-r, cx-c),)
        elif mode == 'horizontal axis':
            images = ((ry-r, c),)
        else:
            images = ((r, cx-c),)
        for y, x in images:
            if not s.inside(y, x):
                continue
            if s.g[y][x] != s.bg:
                if s.g[y][x] != s.g[r][c]:
                    return None
                continue
            color = 10 if mark else s.g[r][c]
            if out[y][x] not in (s.bg, color):
                return None
            out[y][x] = color
    return out


def _copy_half(rows, bg):
    half = len(rows)//2
    if not half or len(rows) % 2 and (rows[half][0] == bg or len(set(rows[half])) != 1):
        return None
    first, last = rows[:half], rows[-half:]
    a, b = (any(x != bg for row in part for x in row) for part in (first, last))
    if a == b:
        return None
    source = first if a else last
    return source + rows[half:-half] + source


def _header(rows, bg):
    if (len(rows) < 3 or bg in rows[0] or len(set(rows[0])) < 2 or rows[1][0] == bg
            or len(set(rows[1])) != 1 or any(x != bg for row in rows[2:] for x in row)):
        return None
    w = len(rows[0])
    return rows[:2] + [[rows[0][i % w]]*w for i in range(len(rows)-2)]


def _palette_rows(rows, bg):
    template = next((row for row in rows if bg not in row), None)
    if not template or len(set(template)) < 2:
        return None
    out = []
    for row in rows:
        if all(x == bg for x in row):
            out.append(row)
            continue
        palette = {}
        for ref, x in zip(template, row):
            if x != bg and palette.setdefault(ref, x) != x:
                return None
        if len(set(palette.values())) != len(palette) or not set(template) <= palette.keys():
            return None
        out.append([palette[x] for x in template])
    return out


def _orient(s, transpose, operation):
    rows = operation(_transpose(s.g) if transpose else s.g, s.bg)
    return _transpose(rows) if rows and transpose else rows


def _midpoint(s):
    if len(s.ink) != 2:
        return None
    (r, c), (y, x) = s.ink
    if (r+y) % 2 or (c+x) % 2:
        return None
    out = s.canvas()
    for dy, dx in ((0, 0), *_STEPS[:4]):
        a, b = (r+y)//2 + dy, (c+x)//2 + dx
        if s.inside(a, b) and out[a][b] == s.bg:
            out[a][b] = 10
    return out


def _elbows(s, hub, horizontal, vertical):
    if len(s.ink) != len(s.colors) or set(s.colors) != {hub, horizontal, vertical} - {None}:
        return None
    out = s.canvas()
    a, b = s.colors[hub][0]
    for key in (horizontal, vertical):
        if key is None:
            continue
        y, x = s.colors[key][0]
        row, col = (a, x) if key == horizontal else (y, b)
        for j in range(min(b, x), max(b, x)+1):
            if out[row][j] == s.bg:
                out[row][j] = 10
        for i in range(min(a, y), max(a, y)+1):
            if out[i][col] == s.bg:
                out[i][col] = 10
    return out


def _bridge(s, inset):
    objects = s.objects(4, False)
    if len(objects) != 2:
        return None
    boxes = []
    for part in objects:
        a, b, c, d = _box(part)
        if (c-a+1)*(d-b+1) != len(part):
            return None
        boxes.append((a, b, c, d))
    # The corridor runs through the gap and spans the overlap on the other axis.
    ranges = []
    for axis in (0, 1):
        start = max(b[axis] for b in boxes)
        stop = min(b[axis+2] for b in boxes)
        ranges.append(range(stop+1, start) if start > stop else range(start+inset, stop+1-inset))
    if all(max(b[i] for b in boxes) > min(b[i+2] for b in boxes) for i in (0, 1)):
        return None
    out = s.canvas()
    for r in ranges[0]:
        for c in ranges[1]:
            out[r][c] = 10
    return out


def _corridors(s, axes, centered):
    # Treat a partially occluded corridor as blocked in its entirety. This
    # avoids joining distant blocks through a slit beside an intervening box.
    parts = s.objects(4, True)
    if not 2 <= len(parts) <= 48:
        return None
    boxes = []
    for part in parts:
        a, b, y, x = _box(part)
        if (y-a+1)*(x-b+1) != len(part):
            return None
        boxes.append((a, b, y, x, s.g[a][b]))
    out = s.canvas()
    for vertical in axes:
        lines = _transpose(s.g) if vertical else s.g
        ordered = [(b, x, a, y, k) if not vertical else (a, y, b, x, k) for a, b, y, x, k in boxes]
        for _, end, top, bottom, color in ordered:
            for start, _, a, y, ink in ordered:
                if start <= end+1 or centered and (color != ink or a+y != top+bottom):
                    continue
                lo, hi = max(top, a)+centered, min(bottom, y)-centered
                if lo > hi or any(lines[i][j] != s.bg for i in range(lo, hi+1) for j in range(end+1, start)):
                    continue
                for i in range(lo, hi+1):
                    for j in range(end+1, start):
                        r, c = (j, i) if vertical else (i, j)
                        out[r][c] = 10
    return out


def _crosses(s, fill):
    if fill and len(s.ink) != 2:
        return None
    rows, cols = {}, {}
    for r, c in s.ink:
        if r in rows or c in cols:
            return None
        rows[r] = cols[c] = s.g[r][c]
    out = s.canvas()
    for r, line in enumerate(out):
        for c, x in enumerate(line):
            if x != s.bg:
                continue
            if r in rows and c in cols:
                line[c] = 10
            elif r in rows or c in cols:
                line[c] = rows.get(r, cols.get(c))
            elif fill and min(rows) < r < max(rows) and min(cols) < c < max(cols):
                line[c] = 11
    return out


def _near_edges(s):
    out = s.canvas()
    for r, c in s.ink:
        if 2*r == s.h-1 or 2*c == s.w-1:
            return None
        for dy, dx in ((-1 if 2*r < s.h-1 else 1, 0), (0, -1 if 2*c < s.w-1 else 1)):
            y, x = r+dy, c+dx
            while s.inside(y, x):
                if out[y][x] not in (s.bg, s.g[r][c]):
                    return None
                out[y][x] = s.g[r][c]
                y, x = y+dy, x+dx
    return out


def _alternating(s):
    if len(s.ink) != 2:
        return None
    vertical = all(r in (0, s.h-1) for r, _ in s.ink)
    horizontal = all(c in (0, s.w-1) for _, c in s.ink)
    if vertical == horizontal:
        return None
    (a, x), (b, y) = sorted((c if vertical else r, s.g[r][c]) for r, c in s.ink)
    if a == b:
        return None
    lines = _transpose(s.g) if vertical else s.canvas()
    for i, j in enumerate(range(a, len(lines), b-a)):
        lines[j] = [y if i % 2 else x]*len(lines[j])
    return _transpose(lines) if vertical else lines


def _edge_flow(rows, bg, reverse):
    out = [row[:] for row in (rows[::-1] if reverse else rows)]
    for c, color in enumerate(out[0]):
        if color == bg:
            continue
        for line in out[1:]:
            if line[c] == bg:
                line[c] = color
            else:
                color = line[c]
    return out[::-1] if reverse else out


def _bar_rays(s, vertical, directions, target=None):
    bar = _bar(s, vertical)
    if bar is None:
        return None
    out = s.canvas()
    for r, c in s.ink:
        offset = (c if vertical else r) - bar
        if not offset:
            continue
        color = s.g[r][c]
        direction = 1 if offset < 0 else -1
        dy, dx = (0, direction) if vertical else (direction, 0)
        if target is not None:
            # A painted neighbor disambiguates travel toward or away from the bar.
            for sign in (-1, 1):
                y, x = r+sign*dy, c+sign*dx
                if s.inside(y, x) and s.g[y][x] == s.bg and target[y][x] == color:
                    if directions.setdefault(color, sign) != sign:
                        return None
            continue
        if color not in directions:
            return None
        dy, dx = dy*directions[color], dx*directions[color]
        y, x = r+dy, c+dx
        while s.inside(y, x) and s.g[y][x] == s.bg:
            if out[y][x] not in (s.bg, color):
                return None
            out[y][x] = color
            y, x = y+dy, x+dx
    return out


def _toward_bar(s):
    directions = [axis for axis in (False, True) if _bar(s, axis) is not None]
    if len(directions) == 1:
        return _bar_rays(s, directions[0], dict.fromkeys(s.colors, 1))


def _spiral(s):
    if s.ink or s.h != s.w:
        return None
    # The outer side is followed by pairs of equal-length runs. Each pair
    # is two cells shorter so there is a blank lane between successive coils.
    out = s.canvas()
    out[0] = [10]*s.w
    r, c, turn = 0, s.w-1, 1
    for size in range(s.w-1, 0, -2):
        for _ in range(2):
            dy, dx = _STEPS[turn % 4]
            for _ in range(size):
                r, c = r+dy, c+dx
                out[r][c] = 10
            turn += 1
    return out


def _stairs(s, step, slope):
    if len(s.ink) != 1:
        return None
    out = s.canvas()
    for sign in (-1, 1):
        r, c = s.ink[0]
        i = 0
        while True:
            if i//step % 2:
                c += sign*slope
            else:
                r += sign
            if not s.inside(r, c):
                break
            out[r][c] = 10
            i += 1
    return out


def _growing_spacing(s):
    if len(s.ink) < 2:
        return None
    a, b = s.ink[0]
    dy, dx = s.ink[1][0]-a, s.ink[1][1]-b
    if (dy, dx) not in _STEPS[:2]:
        return None
    out = s.canvas()
    i, r, c = 0, a, b
    while s.inside(r, c):
        p, q = s.ink[i % len(s.ink)]
        if i < len(s.ink) and (r, c) != (p, q):
            return None
        out[r][c] = s.g[p][q]
        i += 1
        r, c = r+dy*i, c+dx*i
    return out if i >= len(s.ink) else None


def _stripe(s, axis, period, phase):
    out = s.canvas()
    for r in range(s.h):
        for c in range(s.w):
            if out[r][c] == s.bg and (r, c)[axis] % period == phase:
                out[r][c] = 10
    return out


def _periodic_stripes(engine, pairs):
    for axis, label in enumerate(('row', 'column')):
        length = min((s.h, s.w)[axis] for s, _ in pairs)
        if length < 4:
            continue
        marks = {(r, c)[axis] for s, target in pairs for r, row in enumerate(s.g)
                 for c, x in enumerate(row) if target[r][c] != x}
        if len(marks) < 2:
            continue
        for period in range(2, length//2+1):
            residues = {i % period for i in marks}
            if len(residues) == 1:
                phase, = residues
                engine.offer(f'fill {label} stripes with period {period} and offset {phase}', 5,
                             partial(_stripe, axis=axis, period=period, phase=phase), recolor='marks')


def _gap_lines(s, distinct):
    if not s.bounds:
        return None
    a, b, y, x = s.bounds
    rows = set(range(a, y+1)) - {r for r, _ in s.ink}
    cols = set(range(b, x+1)) - {c for _, c in s.ink}
    if not distinct and len(rows)+len(cols) != 1:
        return None
    out = s.canvas()
    for r in range(s.h):
        for c in range(s.w):
            if r in rows or c in cols:
                out[r][c] = 11 if distinct and a <= r <= y and b <= c <= x else 10
    return out


def _edge_overlap(rows, bg):
    length = len(rows)
    bars = [i for i in range(1, length-1) if rows[i][0] != bg and len(set(rows[i])) == 1]
    if len(bars) != 1:
        return None
    bar, = bars
    first, last = [{i for i, x in enumerate(row) if x != bg} for row in (rows[0], rows[-1])]
    if not first or not last or len(first) == len(last):
        return None
    out = [row[:] for row in rows]
    region = range(1, bar) if len(first) > len(last) else range(bar+1, length-1)
    for i in region:
        for j in first & last:
            if out[i][j] == bg:
                out[i][j] = 10
    return out


def _meet(s):
    if len(s.colors) != 2:
        return None
    boxes = []
    for color, points in s.colors.items():
        a, b, y, x = _box(points)
        if (y-a+1)*(x-b+1) != len(points):
            return None
        boxes.append((a, b, y, x, color))
    vertical = boxes[0][1:4:2] == boxes[1][1:4:2]
    if not vertical and boxes[0][:4:2] != boxes[1][:4:2]:
        return None
    axis = 0 if vertical else 1
    front, back = sorted(boxes, key=lambda box: box[axis])
    lo, hi = front[axis+2]+1, back[axis]
    lines = s.canvas() if vertical else _transpose(s.g)
    for i in range((hi-lo)//2):
        lines[lo+i] = [front[4]]*len(lines[0])
        lines[hi-1-i] = [back[4]]*len(lines[0])
    return lines if vertical else _transpose(lines)


def _toward_block(s):
    parts = s.objects(4, True)
    blocks = [part for part in parts if len(part) > 1]
    if len(blocks) != 1 or len(parts) < 2:
        return None
    a, b, y, x = _box(blocks[0])
    if (y-a+1)*(x-b+1) != len(blocks[0]):
        return None
    out = s.canvas()
    for part in parts:
        if len(part) != 1:
            continue
        r, c = part[0]
        if a <= r <= y:
            dy, dx = 0, 1 if c < b else -1
        elif b <= c <= x:
            dy, dx = 1 if r < a else -1, 0
        else:
            continue
        i, j = r+dy, c+dx
        while s.inside(i, j) and s.g[i][j] == s.bg:
            if out[i][j] not in (s.bg, s.g[r][c]):
                return None
            out[i][j] = s.g[r][c]
            i, j = i+dy, j+dx
    return out


def _deflect(s):
    if len(s.colors) != 2:
        return None
    top, bottom = [set(row)-{s.bg} for row in (s.g[0], s.g[-1])]
    if len(top)+len(bottom) != 1:
        return None
    color, = top | bottom
    rows = s.g if top else s.g[::-1]
    out = [row[:] for row in rows]
    for start, seed in enumerate(rows[0]):
        if seed != color:
            continue
        c = start
        for r in range(1, len(rows)):
            if rows[r][c] not in (color, s.bg):
                # Detour just enough to get past a barrier, turning to the
                # right when both ends are equally near the incoming ray.
                options = [j for j, x in enumerate(rows[r]) if x == s.bg]
                if not options:
                    return None
                new = min(options, key=lambda j: (abs(j-c), -j))
                for j in range(min(c, new), max(c, new)+1):
                    if out[r-1][j] not in (color, s.bg):
                        return None
                    out[r-1][j] = color
                c = new
            out[r][c] = color
    return out if top else out[::-1]


def _snake(s):
    if len(s.ink) != 1 or s.ink[0][0] not in (0, s.h-1):
        return None
    r, start = s.ink[0]
    color = s.g[r][start]
    out = s.canvas()
    for c in range(start, s.w, 2):
        for row in out:
            row[c] = color
        r = s.h-1-r
        if c+1 < s.w:
            out[r][c+1] = 10
    return out


def _edge_indicators(s):
    out = s.canvas()
    for vertical in (False, True):
        lines = _transpose(s.g) if vertical else s.g
        n = len(lines)
        if n < 4 or any(row[0] == s.bg or len(set(row)) != 1 for row in (lines[0], lines[-1])):
            continue
        for i in range(1, n-1):
            for j, x in enumerate(lines[i]):
                if x == s.bg:
                    continue
                if 2*i == n-1:
                    return None
                sign = -1 if 2*i < n-1 else 1
                r, c = (j, i+sign) if vertical else (i+sign, j)
                color = lines[0 if sign < 0 else -1][0]
                if out[r][c] not in (s.bg, color):
                    return None
                out[r][c] = color
        return out


def _lateral(s):
    if len(s.colors) != 2:
        return None
    for vertical in (False, True):
        lines = _transpose(s.g) if vertical else s.g
        seeds = [c for c, key in enumerate(lines[0]) if key != s.bg]
        if not seeds or len({lines[0][c] for c in seeds}) != 1:
            continue
        color = lines[0][seeds[0]]
        if len(s.colors[color]) != len(seeds):
            continue
        out = [row[:] for row in lines]
        shift = 0
        for row in out[1:]:
            if any(x != s.bg for x in row[1:-1]):
                return None
            shift += int(row[0] != s.bg)-int(row[-1] != s.bg)
            for c in seeds:
                if 0 <= c+shift < len(row):
                    if row[c+shift] != s.bg:
                        return None
                    row[c+shift] = color
        return _transpose(out) if vertical else out


def _arrow(s):
    ink = s.color_roles.get('rare')
    if len(s.colors) != 2 or ink is None or len(s.colors[ink]) != 1:
        return None
    a, b, y, x = s.bounds
    r, c = s.colors[ink][0]
    if min(y-a, x-b) < 1:
        return None
    if r in (a, y) and c*2 == b+x:
        dy, dx = (1 if r == a else -1), 0
        r = a+y-r
    elif c in (b, x) and r*2 == a+y:
        dy, dx = 0, (1 if c == b else -1)
        c = b+x-c
    else:
        return None
    if s.g[r][c] == s.bg:
        return None
    out = s.canvas()
    r, c = r+dy, c+dx
    while s.inside(r, c):
        out[r][c] = ink
        r, c = r+dy, c+dx
    return out


def _concentric(s):
    a, b = _bar(s, False), _bar(s, True)
    if a is None or b is None:
        return None
    out = s.canvas()
    for r, row in enumerate(out):
        for c, x in enumerate(row):
            if x == s.bg and max(abs(a-r), abs(b-c)) % 2 == 0:
                row[c] = 10
    return out


def _nested_midpoints(s):
    if len(s.ink) < 2 or s.bounds[0] != s.bounds[2]:
        return None
    dots = {c for _, c in s.ink}
    out = s.canvas()
    for i, r in enumerate(range(s.bounds[0]+2, s.h, 2)):
        dots = {c+1 for c in dots if c+2 in dots and c+1 not in dots}
        for c in dots:
            out[r][c] = 10+i%2
    return out


def _corner_cluster(s):
    if len(s.ink) not in (3, 4):
        return None
    a, b, y, x = s.bounds
    if (a+y) % 2 or (b+x) % 2 or min(y-a, x-b) < 4:
        return None
    out = s.canvas()
    i, j = (a+y)//2, (b+x)//2
    out[i][j] = 10
    for r, c in s.ink:
        if r not in (a, y) or c not in (b, x):
            return None
        out[i+(1 if r == y else -1)][j+(1 if c == x else -1)] = s.g[r][c]
    return out


def _side_box(s):
    if len(s.ink) != 5:
        return None
    a, b, y, x = s.bounds
    marks = [(r, c) for r, c in s.ink if a < r < y and b < c < x]
    if len(marks) != 1:
        return None
    u, v = marks[0]
    out = s.canvas()
    for axis, edges in ((1, (b, x)), (0, (a, y))):
        for edge in edges:
            points = [(r, c) for r, c in s.ink if (r, c)[axis] == edge]
            if len(points) != 1:
                return None
            r, c = points[0]
            if axis:
                for i in range(a+1, y):
                    out[i][c] = s.g[r][c]
            else:
                out[r][b:x+1] = [s.g[r][c]]*(x-b+1)
    for r in range(a+1, y):
        for c in range(b+1, x):
            if (r == u or c == v) and out[r][c] == s.bg:
                out[r][c] = 10
    return out


def _diagonal_ends(s, start):
    if len(s.ink) != 2 or len(s.colors) != 2 or start not in s.colors:
        return None
    r, c = s.colors[start][0]
    y, x = next(p for p in s.ink if p != (r, c))
    dy, dx = (y > r)-(y < r), (x > c)-(x < c)
    h, w = abs(y-r), abs(x-c)
    if min(h, w) < 2:
        return None
    out = s.canvas()
    for i in range(1, max(h, w)):
        out[r+dy*min(h-1, i)][c+dx*min(w-1, i)] = 10
    return out


def _boundary_colors(s):
    # Only components enclosing a hole acquire an outline on either side.
    holes = {p for part, props in _empty_regions(s) if not props['touched sides'] for p in part}
    out = s.canvas()
    if not holes:
        return out
    for part in s.objects(4, False):
        if not any((r+dy, c+dx) in holes for r, c in part for dy, dx in _STEPS[:4]):
            continue
        for r, c in part:
            for dy, dx in _STEPS:
                p = i, j = r+dy, c+dx
                if s.inside(i, j) and s.g[i][j] == s.bg:
                    out[i][j] = 11 if p in holes else 10
    return out


def _broken_cross(s):
    if len(s.colors) > 1:
        return None
    out = s.canvas()
    for r in range(3, s.h-3):
        for c in range(3, s.w-3):
            if s.g[r][c] == s.bg and all(s.g[r+dy][c+dx] == s.bg
                                         and s.g[r+2*dy][c+2*dx] != s.bg
                                         and s.g[r+3*dy][c+3*dx] != s.bg for dy, dx in _STEPS[:4]):
                out[r][c] = 10
    return out


def _refracted_rays(s):
    # A gap in a horizontal stroke transfers its color to the rising ray.
    if len(s.colors) < 2 or s.w < 3:
        return None
    out = s.canvas()
    changed = False
    for c, start in enumerate(s.g[-1]):
        if start == s.bg:
            continue
        if c == 0 or c == s.w-1 or s.g[-1][c-1] != s.bg or s.g[-1][c+1] != s.bg:
            return None
        color = start
        for r in range(s.h-2, -1, -1):
            if s.g[r][c] not in (s.bg, color):
                return None
            if s.g[r][c] == s.bg and s.g[r][c-1] == s.g[r][c+1] != s.bg:
                color = s.g[r][c-1]
                changed = True
            out[r][c] = color
    return out if changed else None


def _clear_rays(s):
    blocks = [part for part in s.objects(4, True) if len(part) > 1]
    if len(blocks) != 1:
        return None
    block, = blocks
    a, b, y, x = _box(block)
    if a == y or b == x or len(block) != (y-a+1)*(x-b+1):
        return None
    color = s.g[a][b]
    out = s.canvas()
    for vertical in (False, True):
        first, last, lo, hi, length = (b, x, a, y, s.h) if vertical else (a, y, b, x, s.w)
        for i in range(first, last+1):
            for side in (range(lo), range(hi+1, length)):
                points = [(j, i) if vertical else (i, j) for j in side]
                if all(s.g[r][c] == s.bg for r, c in points):
                    for r, c in points:
                        out[r][c] = color
    return out


def _marked_columns(s):
    if len(s.colors) != 2:
        return None
    shapes = [part for part in s.objects(8, True) if len(part) > 1]
    if not shapes:
        return None
    shape = max(shapes, key=len)
    if sum(len(p) == len(shape) for p in shapes) != 1:
        return None
    color = s.g[shape[0][0]][shape[0][1]]
    if len(shape) != len(s.colors[color]):
        return None
    paint = next(x for x in s.colors if x != color)
    out = s.canvas()
    bottom = {}
    for r, c in shape:
        bottom[c] = max(r, bottom.get(c, -1))
    for c, end in bottom.items():
        if any(s.g[r][c] != s.bg for r in range(end+1, s.h)):
            for r in range(end+1, s.h):
                if out[r][c] == s.bg:
                    out[r][c] = paint
    return out


def _line_rules(engine, pairs, copy, paints):
    engine.offer('draw a box from side marks and cross its interior', 6, _side_box, recolor='marks')
    engine.offer('project corners next to center', 6, _corner_cluster, recolor='marks')
    if len(paints) <= 2:
        engine.offer('draw successive midpoints with alternating colors', 6,
                     _nested_midpoints, recolor='marks', mask='occupancy')
    if all(len(s.ink) == 1 for s, _ in pairs):
        engine.offer('trace alternating columns from an edge seed', 6, _snake, recolor='marks')
    if len(paints) == 2:
        engine.offer('outline closed shapes inside and out', 6, _boundary_colors, recolor='marks', mask='occupancy')
        engine.offer('continue lattice gaps beyond the occupied box', 6,
                     partial(_gap_lines, distinct=True), recolor='marks', mask='occupancy')
    if len(paints) == 1:
        engine.offer('mark the center of four separated strokes', 6, _broken_cross, recolor='marks')
        engine.offer('draw concentric rings about a cross', 5, _concentric, recolor='marks')
        if all(len(s.ink) == len(s.colors) == 2 for s, _ in pairs):
            for start in sorted(pairs[0][0].colors):
                engine.offer(f'join with diagonal ends from {start}', 6,
                             partial(_diagonal_ends, start=start), recolor='marks')
        _periodic_stripes(engine, pairs)
        engine.offer('draw across a single missing line', 5, partial(_gap_lines, distinct=False), recolor='marks')
        for vertical, label in ((False, 'rows'), (True, 'columns')):
            engine.offer('extend overlap on the longer side of separated '+label, 6,
                         partial(_orient, transpose=vertical, operation=_edge_overlap), recolor='marks')
        if all(not s.ink for s, _ in pairs):
            engine.offer('draw a clockwise spiral with unit spacing', 6, _spiral, recolor='marks')
        if all(len(s.ink) == 1 for s, _ in pairs):
            for step in range(1, 5):
                for slope in (-1, 1):
                    engine.offer(f'extend a staircase of step {step}, slope={slope}', 6,
                                 partial(_stairs, step=step, slope=slope), recolor='marks')
        engine.offer('join centered matching blocks away from corners', 6,
                     partial(_corridors, axes=(False, True), centered=True), recolor='marks')
        for vertical, axis in ((False, 'rows'), (True, 'columns')):
            engine.offer('join facing blocks along '+axis, 5,
                         partial(_corridors, axes=(vertical,), centered=False), recolor='marks')
        for inset in (0, 1):
            engine.offer(f'bridge two rectangles with inset {inset}', 5,
                         partial(_bridge, inset=inset), recolor='marks')
        if all(len(s.ink) == 2 for s, _ in pairs):
            engine.offer('mark a cross at the midpoint', 5, _midpoint, recolor='marks')
        colors = sorted(pairs[0][0].colors)
        if len(colors) in (2, 3) and all(len(s.ink) == len(colors) and set(s.colors) == set(colors)
                                         for s, _ in pairs):
            for hub in colors:
                others = [k for k in colors if k != hub]
                for row in others:
                    col = next((k for k in others if k != row), None)
                    label = f'join color {hub} by elbows, horizontal to {row}'
                    engine.offer(label, 5 + (col is not None), partial(_elbows, hub=hub, horizontal=row,
                                 vertical=col), recolor='marks')
    if all(2 <= len(s.ink) <= min(s.w, s.h) for s, _ in pairs):
        engine.offer('extend both axes and mark intersections', 5, partial(_crosses, fill=False), recolor='marks')
        if all(len(s.ink) == 2 for s, _ in pairs):
            engine.offer('cross lines and fill their interior', 6, partial(_crosses, fill=True),
                         recolor='marks', mask='occupancy')
    if not copy:
        return
    engine.offer('project unobstructed rays from a block', 6, _clear_rays)
    engine.offer('extend columns under a shape where dots occur', 6, _marked_columns)
    engine.offer('take the color of each crossed stroke', 6, _refracted_rays)
    engine.offer('indicate the closer of two boundary strips', 6, _edge_indicators)
    engine.offer('shift lines according to side markers', 6, _lateral)
    engine.offer('continue arrow tip with its base marker', 6, _arrow)
    engine.offer('project aligned dots toward a block', 5, _toward_block)
    engine.offer('grow facing blocks to their midpoint', 5, _meet)
    engine.offer('deflect boundary rays around barriers', 6, _deflect)
    engine.offer('extend toward a single full bar', 5, _toward_bar)
    engine.offer('repeat seed sequence at increasing intervals', 6, _growing_spacing)
    engine.offer('alternate seed colors in reachable cells', 6, _alternating_fill)
    if all(len(s.ink) <= min(s.h, s.w) for s, _ in pairs):
        engine.offer('extend dots to nearest edges', 5, _near_edges)
        engine.offer('repeat full lines at edge mark spacing', 5, _alternating)
    for vertical, axis in ((False, 'rows'), (True, 'columns')):
        for reverse in (False, True):
            engine.offer(f'propagate from boundary {axis}, reverse={reverse}', 5,
                         partial(_orient, transpose=vertical, operation=partial(_edge_flow, reverse=reverse)))
        directions = {}
        if all(_bar_rays(s, vertical, directions, target) is not None for s, target in pairs) and directions:
            engine.offer(f'extend toward or away from a bar along {axis} by color', 5+len(directions),
                         partial(_bar_rays, vertical=vertical, directions=directions))


def infer_completion(engine, pairs, changes):
    if not pairs or not changes:
        return
    paints = {y for _, _, y in changes}
    _region_rules(engine, pairs, paints)
    copy = all(y in s.colors for s, _, y in changes)
    _line_rules(engine, pairs, copy, paints)
    from .grid_stamps import infer_stamps
    infer_stamps(engine, pairs, copy, len(paints) == 1)
    if copy:
        for transpose, axis in ((False, 'rows'), (True, 'columns')):
            for name, operation in (('copy into empty half', _copy_half), ('repeat header', _header),
                                    ('complete from a full line by palette', _palette_rows)):
                engine.offer(f'{name} along {axis}', 5, partial(_orient, transpose=transpose, operation=operation))
    if not copy and len(paints) > 1:
        return
    votes = {}

    def voted(s):
        if s not in votes:
            votes[s] = _rotation_center(s)
        return votes[s]

    for source in ('ink', 'common', 'rare', 'cross', 'rotation vote'):
        if source in ('common', 'rare') and all(len(s.colors) <= 1 for s, _ in pairs):
            continue
        center = voted if source == 'rotation vote' else partial(_pivot, source=source)
        if not all(center(s) for s, _ in pairs):
            continue
        for mode in ('vertical axis', 'horizontal axis', 'both axes', 'half turn', 'quarter turns'):
            if source == 'rotation vote' and mode not in ('quarter turns', 'both axes', 'half turn'):
                continue
            if source == 'cross' and mode in ('vertical axis', 'horizontal axis'):
                continue
            for mark in (False, True):
                if (not mark and not copy) or (mark and len(paints) != 1):
                    continue
                # A fourfold rotation has one generator. Symmetry across
                # two independent axes requires two reflection generators.
                cost = 5 + mark + (mode == 'both axes')
                engine.offer(f'complete {mode} about {source} center', cost,
                             partial(_reflect, center=center, mode=mode, mark=mark),
                             recolor='marks' if mark else False)
