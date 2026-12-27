"""Compare exact fits by stable relations observed across distinct labeled pairs."""
from collections import Counter
from itertools import chain


def simple_fit(groups):
    """Keep exploring beyond a fitted table or an arbitrary positional crop."""
    return any(choice[0] <= 3 for choice, _ in groups.values())


def _structure(src, dst, *, require_evidence=False):
    """Geometric properties with positive evidence, never inferred from absence."""
    h, w = len(src), len(src[0])
    y, x = len(dst), len(dst[0])
    structure = set()
    if y > h and y % h == 0 and all(row == dst[i % h] for i, row in enumerate(dst)):
        structure.add('repeated rows')
    if x > w and x % w == 0 and all(row[w:] == row[:-w] for row in dst):
        structure.add('repeated columns')
    if (h, w) != (y, x):
        return structure
    edits = {(i, j) for i, row in enumerate(dst) for j, v in enumerate(row) if src[i][j] != v}
    if (require_evidence and len(edits) < 2) or len({(src[i][j], dst[i][j]) for i, j in edits}) != 1:
        return structure
    rows, cols = zip(*edits)
    height, width = max(rows)-min(rows)+1, max(cols)-min(cols)+1
    if min(height, width) > 1 and height*width == len(edits):
        structure.add('solid rectangle')
    # Distinct rectangular gaps can have different widths and positions.
    # Isolated pixels alone provide no evidence of a solid fill.
    sizes = []
    rectangular = True
    while edits:
        pending = [edits.pop()]
        for i, j in pending:
            for p in ((i-1, j), (i+1, j), (i, j-1), (i, j+1)):
                if p in edits:
                    edits.remove(p)
                    pending.append(p)
        rows, cols = zip(*pending)
        sizes.append(len(pending))
        rectangular &= (max(rows)-min(rows)+1)*(max(cols)-min(cols)+1) == len(pending)
    if len(sizes) == 1:
        structure.add('contiguous repaint')
    elif rectangular and max(sizes) > 1:
        structure.add('separate rectangular fills')
    return structure


def _translation(src, dst):
    """A single nonzero displacement, without clipping, wrapping or recoloring."""
    counts = Counter(chain.from_iterable(src))
    ground, n = counts.most_common(1)[0]
    if not 2 <= counts.total()-n < n or counts != Counter(chain.from_iterable(dst)):
        return None

    def points(grid):
        return [(r, c, x) for r, row in enumerate(grid) for c, x in enumerate(row) if x != ground]

    before, after = points(src), points(dst)
    dy, dx = after[0][0]-before[0][0], after[0][1]-before[0][1]
    if (dy or dx) and all((i+dy, j+dx, x) == p for (i, j, x), p in zip(before, after)):
        return 'translate', dy, dx


def crop_axes(src, dst):
    """A nonconstant, smaller image can witness either or both mirror axes."""
    if (not 1 < len(dst) < len(src) or not 1 < len(dst[0]) < len(src[0])
            or len(set(chain.from_iterable(dst))) < 2):
        return set()
    axes = {axis for axis, match in (('vertical', all(row == row[::-1] for row in dst)),
                                     ('horizontal', dst == dst[::-1])) if match}
    if not axes:
        return set()
    # Repeated motifs also admit frequency-based selectors. Only infer the
    # symmetry of a single observed crop, independent of the background.
    height, width = len(dst), len(dst[0])
    motif = tuple(map(bytes, dst))
    rows = tuple(map(bytes, src))
    found = False
    for r in range(len(src)-height+1):
        for c in range(len(src[0])-width+1):
            if rows[r][c:c+width] == motif[0] and all(
                    rows[r+i][c:c+width] == motif[i] for i in range(1, height)):
                if found:
                    return set()
                found = True
    return axes if found else set()


def alternating(src, dst):
    """Two fresh paints on opposite sides of a single separating pigment."""
    if (len(src), len(src[0])) != (len(dst), len(dst[0])):
        return False
    before = set(chain.from_iterable(src))
    if len(before) != 2:
        return False
    after = set(chain.from_iterable(dst))
    if len(before - after) != 1 or len(after - before) != 2:
        return False
    wall, = before & after
    witness = False
    for i, row in enumerate(src):
        for j, x in enumerate(row):
            if (x == wall) != (dst[i][j] == wall):
                return False
            if x != wall:
                if ((i and src[i-1][j] == x and dst[i-1][j] != dst[i][j])
                        or (j and row[j-1] == x and dst[i][j-1] != dst[i][j])):
                    return False
                continue
            for u, v in ((1, 0), (0, 1)):
                if (u <= i < len(src)-u and v <= j < len(row)-v
                        and wall not in (src[i-u][j-v], src[i+u][j+v])):
                    if dst[i-u][j-v] == dst[i+u][j+v]:
                        return False
                    witness = True
    return witness


def _features(src, dst, *, training=False):
    props = _structure(src, dst, require_evidence=training)
    if (len(src), len(src[0])) != (len(dst), len(dst[0])):
        return props | crop_axes(src, dst)
    if min(len(dst), len(dst[0])) > 1 and len(set(chain.from_iterable(dst))) > 1:
        if all(len(set(row)) == 1 for row in dst):
            props.add('constant rows')
        if all(row == dst[0] for row in dst):
            props.add('constant columns')
    if shift := _translation(src, dst):
        props.add(shift)
    if alternating(src, dst):
        props.add('contrasting regions')
    return props


def _substitutions(src, dst):
    """Track changed colors only. Some copies of a color may remain as a key."""
    if (len(src), len(src[0])) != (len(dst), len(dst[0])):
        return {}
    changes = {}
    for a, b in zip(src, dst):
        for x, y in zip(a, b):
            if x != y and changes.setdefault(x, y) != y:
                changes[x] = None
    return changes


def _relations(src, dst):
    h, w = len(src), len(src[0])
    y, x = len(dst), len(dst[0])
    before, after = set(chain.from_iterable(src)), set(chain.from_iterable(dst))
    # Each entry describes one relation. Ratios of integer dimensions up to
    # 30 agree exactly for equal fractions, without a numerical tolerance.
    props = [(y, x), (y/h, x/w), len(after), len(before & after), after - before]
    if (h, w) == (y, x):
        edits = {(u, v) for a, b in zip(src, dst) for u, v in zip(a, b) if u != v}
        props.extend((bool(edits), {u for u, _ in edits}, {v for _, v in edits}))
    return props


def ordered(inputs, answers, groups, tick):
    """Prefer repeated geometry, then use soft ties to size and color roles.

    Keep each exact fit, including a candidate inconsistent with a soft
    invariant. Count a repeated query only once, like the search itself.
    """
    pairs, features, changes = [], [], []
    for src, dst in zip(inputs, answers):
        tick()
        pairs.append(_relations(src, dst))
        features.append(_features(src, dst, training=True))
        changes.append({(x, y) for x, y in _substitutions(src, dst).items() if y is not None})
    structure = set.intersection(*features)
    consistent = set.intersection(*changes)
    stable = [(i, col[0]) for i, col in enumerate(zip(*pairs)) if all(v == col[0] for v in col)]
    queries = inputs[len(answers):]

    def key(item):
        tick()
        predictions, (choice, support) = item
        broken = penalty = conflicts = 0
        for src, dst in zip(queries, predictions):
            props = _relations(src, dst)
            penalty += min(3, sum(i >= len(props) or props[i] != v for i, v in stable))
            if structure:
                broken += len(structure - _features(src, dst))
            if consistent:
                mapping = _substitutions(src, dst)
                conflicts += sum(x in mapping and mapping[x] != y for x, y in consistent)
        return broken, choice[0]*len(queries) + penalty, -support, conflicts, choice

    return sorted(groups.items(), key=key)


def paired_colors(inputs, answers):
    """Complete a partially observed exchange, requiring a witnessed swap."""
    direct = {}
    for src, dst in zip(inputs, answers):
        if (len(src), len(src[0])) != (len(dst), len(dst[0])):
            return None
        for row, target in zip(src, dst):
            for a, b in zip(row, target):
                if direct.setdefault(a, b) != b:
                    return None
    if not any(a != b and direct.get(b) == a for a, b in direct.items()):
        return None
    complete = direct.copy()
    for a, b in direct.items():
        if complete.setdefault(b, a) != a:
            return None
    if complete.keys() != direct.keys():
        return {a: b for a, b in complete.items() if a != b}

