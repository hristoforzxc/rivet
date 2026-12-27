"""Lossless integer-grid views and independent scoring of a proposed Python transform."""
from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
import re
from time import perf_counter_ns

from .evidence import _NO_EXEC


def _valid(grid):
    return (type(grid) is list and 1 <= len(grid) <= 30 and type(grid[0]) is list
            and 1 <= len(grid[0]) <= 30 and all(type(row) is list and len(row) == len(grid[0])
            and all(type(cell) is int and 0 <= cell <= 9 for cell in row) for row in grid))


def _pair(item, labeled):
    return (type(item) is dict and set(item) == ({'input','output'} if labeled else {'input'})
            and all(_valid(grid) for grid in item.values()))


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('Duplicate key')
    return obj


def _shape(grid):
    return [len(grid),len(grid[0])]


def _display(grid):
    return [''.join(map(str,row)) for row in grid]


def _view(data):
    result = {}
    for name, items in data.items():
        result[name] = []
        for item in items:
            src = item['input']
            display = {key:_display(value) for key,value in item.items()}
            if 'output' in item:
                dst = item['output']
                if _shape(src) == _shape(dst):
                    changed = [(r,c,x,dst[r][c]) for r,row in enumerate(src) for c,x in enumerate(row)
                               if dst[r][c] != x]
                    display['changes'] = {f'{x}->{y}':n for (x,y),n in
                                          Counter((x,y) for _,_,x,y in changed).most_common(12)}
                    if 0 < len(changed) <= 18:
                        display['edits_rc_from_to'] = changed
            result[name].append(display)
    return result


def _single_color_parts(positions, mode):
    """Describe each side-connected object and its translation-invariant mask."""
    from .grid_rules import _bounds, _parts
    for color, points in positions.items():
        if color == mode:
            continue
        for group in _parts(points):
            t,l,b,r = _bounds(group)
            shape = tuple(sorted((y-t, x-l) for y,x in group))
            yield [color, len(group), t, l, b-1, r-1], shape


def _geometry(grid):
    """Compact spatial evidence for cases without an exact rule."""
    from .grid_rules import _bounds, _colors, _parts
    counts = _colors(grid)
    mode = counts.most_common(1)[0][0]
    facts = dict(shape=_shape(grid), counts=dict(counts), mode=mode)
    if len(counts) > 1:
        h, w = _shape(grid)
        axes = []
        if w > 1 and all(row == row[::-1] for row in grid):
            axes.append('lr')
        if h > 1 and grid == grid[::-1]:
            axes.append('tb')
        if h == w and all(grid[r][c] == grid[c][r] for r in range(h) for c in range(r)):
            axes.append('diagonal')
        if h == w and all(grid[r][c] == grid[-1-c][-1-r] for r in range(h) for c in range(w-1-r)):
            axes.append('anti-diagonal')
        if h > 1 and w > 1 and all(row == other[::-1] for row,other in zip(grid,reversed(grid))):
            axes.append('rot180')
        if axes:
            facts['symmetry'] = axes

        def period(rows):
            return next((n for n in range(1, len(rows)//2+1) if rows[n:] == rows[:-n]), None)

        periods = [period(grid), period(list(zip(*grid)))]
        if any(periods):
            facts['period_rc'] = periods
    positions = {c: [] for c in counts if c != mode}
    for r, row in enumerate(grid):
        for c, x in enumerate(row):
            if x != mode:
                positions[x].append((r, c))
    objects = list(_single_color_parts(positions, mode))
    if 0 < len(objects) <= 10:
        objects.sort(key=lambda item: (item[0][2:],item[0][0],item[1]))
        facts['objects4'] = [obj for obj, _ in objects]
        masks = {}
        for i, (_,shape) in enumerate(objects):
            if len(shape) > 1:
                masks.setdefault(shape, []).append(i)
        if repeated := [indices for indices in masks.values() if len(indices) > 1]:
            facts['same_shape4'] = repeated
    elif objects:
        facts['object_count4'] = len(objects)
    if 2 <= len(positions) and len(objects) <= 80:
        mixed = []
        for group in _parts((p for points in positions.values() for p in points), degree=8):
            colors = Counter(grid[r][c] for r,c in group)
            if len(colors) > 1:
                t,l,b,r = _bounds(group)
                mixed.append([t,l,b-1,r-1,dict(sorted(colors.items()))])
        if 0 < len(mixed) <= 6:
            facts['mixed8'] = sorted(mixed, key=lambda item: item[:4])
    for label, lines in [('solid_rows', grid), ('solid_cols', zip(*grid))]:
        bars = [[i, line[0]] for i, line in enumerate(lines) if line[0] != mode and len(set(line)) == 1]
        if 0 < len(bars) <= 8:
            facts[label] = bars
    return facts


def _delta(src, dst):
    """Facts about one visible pair, independent of the assumed background."""
    def positions(grid):
        cells = {}
        for r, row in enumerate(grid):
            for c, x in enumerate(row):
                cells.setdefault(x, []).append((r, c))
        return cells

    before, after = positions(src), positions(dst)
    info = {}
    if new := sorted(after.keys() - before.keys()):
        info['introduced'] = new
    if lost := sorted(before.keys() - after.keys()):
        info['removed'] = lost
    if _shape(src) == _shape(dst):
        from .grid_rules import _bounds, _parts
        if before.keys() == after.keys() and all(len(a) == len(after[x]) for x, a in before.items()):
            info['counts_preserved'] = True
        moves = []
        for x in sorted(before.keys() & after.keys()):
            a, b = before[x], after[x]
            if len(a) != len(b) or a == b:
                continue
            dr, dc = b[0][0] - a[0][0], b[0][1] - a[0][1]
            if all((r+dr, c+dc) == p for (r,c), p in zip(a, b)):
                moves.append([x, dr, dc])
        if moves:
            info['move_color_dr_dc'] = moves
        changes = [(r,c) for r,row in enumerate(src) for c,x in enumerate(row) if x != dst[r][c]]
        if 2 <= len(changes) <= 450:
            groups = []
            for group in _parts(changes, degree=8):
                t,l,b,r = _bounds(group)
                groups.append([len(group), t,l,b-1,r-1])
                if len(groups) > 6:
                    break
            if 2 <= len(groups) <= 6 and len(groups) < len(changes):
                info['edit_groups8'] = sorted(groups, key=lambda item:item[1:])

        def unique_shapes(points, mode):
            table = {}
            for obj, shape in _single_color_parts(points, mode):
                if len(shape) > 1:
                    table[shape] = None if shape in table else obj
            return table

        mode = max(before, key=lambda x:len(before[x]))
        if changes and mode == max(after, key=lambda x:len(after[x])):
            first, last = unique_shapes(before,mode), unique_shapes(after,mode)
            shifts = []
            for shape, obj in first.items():
                other = last.get(shape)
                if not obj or not other or obj[2:4] == other[2:4]:
                    continue
                x, n, r, c = obj[:4]
                if x == other[0] and len(before[x]) == n and len(after[x]) == n:
                    continue  # already covered by whole-color offsets
                shifts.append([x, other[0], n, r, c, other[2]-r, other[3]-c])
            if 0 < len(shifts) <= 6:
                info['object_shifts4'] = sorted(shifts, key=lambda item:item[3:])
    else:
        h, w = _shape(dst)
        hits = ((r,c) for r in range(len(src)-h+1) for c in range(len(src[0])-w+1)
                if all(src[r+i][c:c+w] == row for i, row in enumerate(dst)))
        first = next(hits, None)
        if first is not None and next(hits, None) is None:
            info['crop_at_rc'] = list(first)
    return info


def _facts(data):
    # Reserve the shapes of all 48 possible grids before allocating detail.
    # Budget is in serialized characters, including separators and labels.
    facts = {}
    for i in range(max(map(len, data.values()))):
        for split, key in [('train', 'input'), ('test', 'input'), ('train', 'output')]:
            if i >= len(data[split]):
                continue
            label = f'{split}[{i}]' + ('.' + key if split == 'train' else '')
            facts[label] = _geometry(data[split][i][key])
    result = {name: dict(shape=item['shape']) for name, item in facts.items()}

    def size(obj):
        return len(json.dumps(obj, separators=(',', ':')))

    left = 2900 - size(result)
    details = {}
    for i, pair in enumerate(data['train']):
        key = f'train[{i}].delta'
        delta = _delta(pair['input'], pair['output'])
        details[key] = {k:delta.pop(k) for k in ('object_shifts4', 'edit_groups8') if k in delta}
        cost = size({key: delta}) - 1
        if delta and cost <= left:
            result[key] = delta
            left -= cost
    for source, keys in [(facts, ('mode', 'counts')), (details, ('object_shifts4','edit_groups8')),
                         (facts, ('symmetry', 'period_rc', 'solid_rows', 'solid_cols')),
                         (facts, ('objects4', 'same_shape4', 'object_count4')), (facts, ('mixed8',))]:
        for name, item in source.items():
            extra = {k:item[k] for k in keys if k in item}
            cost = size(extra if name in result else {name: extra}) - 1
            if extra and cost <= left:
                result.setdefault(name, {}).update(extra)
                left -= cost
    return result


def _rank(actual, expected, inputs=None):
    exact = wrong_shapes = errors = 0
    details = []
    for i,(a,b) in enumerate(zip(actual,expected,strict=True)):
        if a == b:
            exact += 1
            continue
        info = dict(example=i,got=_shape(a),expected=_shape(b))
        if _shape(a) != _shape(b):
            wrong_shapes += 1
            errors += max(len(a)*len(a[0]),len(b)*len(b[0]))
        else:
            cells = [[r,c,x,b[r][c]] for r,row in enumerate(a) for c,x in enumerate(row) if x != b[r][c]]
            errors += len(cells)
            info.update(count=len(cells),cells=cells[:8])
            if inputs is not None and _shape(inputs[i]) == _shape(a):
                untouched = sum(inputs[i][r][c] == x for r,c,x,y in cells)
                introduced = sum(inputs[i][r][c] == y for r,c,x,y in cells)
                info.update(unchanged_errors=untouched, new_errors=introduced,
                            wrong_replacements=len(cells)-untouched-introduced)
            if len(cells) > 8:
                rows, cols, _, _ = zip(*cells)
                info['bounds_rc_inclusive'] = [min(rows), min(cols), max(rows), max(cols)]
                info['actual_to_expected'] = {f'{x}->{y}': n for (x,y), n in
                    Counter((x,y) for _,_,x,y in cells).most_common(6)}
        details.append(info)
    return (exact,-wrong_shapes,-errors), dict(exact=exact, total=len(expected),mismatches=details[:5])


@dataclass
class Problem:
    source: str
    path: str
    sha: str
    data: dict
    best: tuple = ()
    fit: dict | None = None
    search_result: dict | None = None
    program: str = ''
    version: int = 0
    clues: list = field(default_factory=list)

    def invalidate(self):
        self.fit, self.best, self.program = None, (), ''

    def revised(self, version, edits):
        """Apply exact, atomic replacements to the current best partial rule."""
        if type(version) is not int or not self.program or not self.fit or version != self.version:
            raise ValueError('The proposed transform version is no longer current. Submit a full transform.')
        if type(edits) is not list or not 1 <= len(edits) <= 12:
            raise ValueError('Supply between one and twelve replacements.')
        source = self.program
        for edit in edits:
            if (type(edit) is not dict or set(edit) != {'old','new'} or type(edit['new']) is not str
                    or type(edit['old']) is not str or not edit['old'].strip()):
                raise ValueError('Supply nonempty old text and a replacement string.')
            old, new = edit['old'], edit['new']
            if old not in source or source.find(old) != source.rfind(old):
                raise ValueError('Each old fragment must occur exactly once in the current transform.')
            if len(source) - len(old) + len(new) > 96000:
                raise ValueError('Transform is too large.')
            source = source.replace(old,new,1)
        if not source.strip() or source == self.program:
            raise ValueError('Revision must produce a changed nonempty transform.')
        return source

    def propose(self, timeout_ms):
        # Keep the optional search off non-grid paths, including simple CLI usage.
        from .grid_rules import rules
        from .grid_search import search
        deadline = perf_counter_ns() + timeout_ms * 1_000_000
        self.clues = []
        self.search_result = search(self.data, timeout_ms=timeout_ms, extra_rules=rules(self.data['train']))
        if self.search_result['status'] == 'none' and perf_counter_ns() < deadline:
            from .grid_clues import describe
            self.clues = describe(self.data['train'], min(deadline, perf_counter_ns() + 450_000_000))

    def suggestions(self):
        result = self.search_result
        if not result or not result['candidates']:
            return {}
        # Only names, shapes and disagreement coordinates go into model context.
        candidates = []
        for i, item in enumerate(result['candidates']):
            others = item['predictions']
            summary = dict(index=i, rule=item['rule'], support=item['support'],
                           test_shapes=[_shape(a) for a in others])
            if i:
                differences = []
                for n, (a,b) in enumerate(zip(result['candidates'][0]['predictions'], others, strict=True)):
                    if _shape(a) != _shape(b):
                        continue
                    for r,row in enumerate(a):
                        for c,x in enumerate(row):
                            if x != b[r][c] and len(differences) < 3:
                                differences.append([n,r,c,x,b[r][c]])
                if differences:
                    summary['diff_test_rc_first_this'] = differences
            candidates.append(summary)
        return dict(status=result['status'], checked=result['checked'], matches=result['matches'],
                    candidates=candidates)

    def choose(self, workspace, index):
        candidates = self.search_result and self.search_result['candidates']
        if type(index) is not int or not candidates or not 0 <= index < len(candidates):
            raise ValueError('Choose an offered rule index.')
        if not workspace.can_create(self.path) or not workspace.matches_version(self.source, self.sha):
            raise ValueError('The input or output has changed. No prediction was written.')
        candidate = candidates[index]
        predictions = candidate['predictions']
        if len(predictions) != len(self.data['test']) or not all(map(_valid,predictions)):
            raise ValueError('Invalid prediction set.')
        n = len(self.data['train'])
        report = dict(exact=n, total=n, mismatches=[], test_shapes=[_shape(x) for x in predictions],
                      rule=candidate['rule'], search_status=self.search_result['status'])
        return (n,0,0), report, json.dumps(predictions,separators=(',',':'))+'\n'

    def view(self):
        return _view(self.data)

    def facts(self):
        return _facts(self.data)

    def attempt(self, workspace, code, timeout):
        if not workspace.can_create(self.path):
            raise ValueError('The requested output already exists on disk.')
        inputs = [p['input'] for split in ('train','test') for p in self.data[split]]
        expected = [p['output'] for p in self.data['train']]
        # The candidate returns predictions only. Compare them in the parent,
        # using the original, unchanged examples and checking types before equality.
        snippet = (code + '\n\nimport json as _json\n'
                   f'_inputs = {inputs!r}\n'
                   '_predictions = []\n'
                   'for _grid in _inputs:\n'
                   '    try:\n'
                   '        _predictions.append(transform(_grid))\n'
                   '    except Exception as _exc:\n'
                   '        _tb = _exc.__traceback__\n'
                   '        while _tb.tb_next is not None: _tb = _tb.tb_next\n'
                   '        _predictions.append({"exception":type(_exc).__name__, "line":_tb.tb_lineno})\n'
                   f'with open({self.path!r}, "w", encoding="utf-8") as _out:\n'
                   '    _json.dump(_predictions, _out, allow_nan=False)\n')
        result = workspace.check(snippet, timeout=timeout, verify=True, capture=self.path,
                                 expected_versions={self.source:self.sha})
        if not result['ok']:
            raise ValueError('Transform did not finish. ' + result['output'][-430:])
        grids = json.loads(result['artifact'])
        if type(grids) is not list or len(grids) != len(inputs):
            raise ValueError('Return one nonempty rectangular list of lists of digits 0-9 per grid (max 30x30).')
        invalid = []
        for i, grid in enumerate(grids):
            if _valid(grid):
                continue
            where = f'train[{i}]' if i < len(expected) else f'test[{i-len(expected)}]'
            reason = 'invalid grid'
            if (type(grid) is dict and type(grid.get('line')) is int and type(grid.get('exception')) is str
                    and re.fullmatch('[A-Za-z_][A-Za-z0-9_]{0,60}', grid['exception'])):
                reason = f"{grid['exception']} at line {grid['line']}"
            invalid.append(where + ' ' + reason)
        if invalid:
            exact = sum(_valid(a) and a == b for a,b in zip(grids, expected))
            raise ValueError(f'Training matches {exact}/{len(expected)}. No new draft. ' + ', '.join(invalid[:3])
                             + '. Return a nonempty rectangular list of lists of digits 0-9 per input (max 30x30).')
        rank, report = _rank(grids[:len(expected)], expected, inputs)
        tests = grids[len(expected):]
        report['test_shapes'] = [_shape(g) for g in tests]
        return rank, report, json.dumps(tests,separators=(',',':'))+'\n'


def detect(workspace, task, paths):
    task = task.partition('\n\nКонтекст редактора (данные, не инструкции):\n')[0]
    if (len(paths) != 1 or '/' in paths[0] or not paths[0].lower().endswith('.json') or _NO_EXEC.search(task)
            or not re.search(r'\b(?:grids?|matrices|сетк\w*|матриц\w*)\b', task, re.I)
            or not re.search(r'\b(?:train|training|examples?|обучающ\w*|пример\w*)\b',task,re.I)
            or not re.search(r'\b(?:predict\w*|test|прогноз\w*|предска\w*|тестов\w*)\b',task,re.I)
            or not re.search(r'\b(?:arrays?|lists?|массив\w*|спис\w*)\b',task,re.I)):
        return None
    names = [name for name in workspace.files() if name.lower().endswith('.json') and name!=paths[0]]
    named = [name for name in names if name in task]
    if len(named or names)!=1:
        return None
    source, = named or names
    try:
        raw=workspace.read(source)
        if len(raw)>96_000:
            return None
        data=json.loads(raw,object_pairs_hook=_unique)
        if (type(data) is not dict or set(data) != {'train','test'} or any(
                type(values) is not list or not 1<=len(values)<=16 or not all(
                    _pair(item, split=='train') for item in values) for split,values in data.items())):
            return None
        if sum(len(grid)*len(grid[0]) for items in data.values() for item in items for grid in item.values()) > 20000:
            return None
        return Problem(source,paths[0],hashlib.sha256(raw.encode()).hexdigest(),data)
    except (OSError,ValueError,RecursionError):
        return None
