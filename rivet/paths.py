"""Trace named places on a regular grid, a ring or a rooted tree."""

from collections import defaultdict
import re

from .calculation import Calculation


_DIRECTION = {'up-left': (-1, 1), 'up-right': (1, 1), 'down-left': (-1, -1),
              'down-right': (1, -1), 'left': (-2, 0), 'right': (2, 0), 'up': (0, 2), 'down': (0, -2)}
_NUM = dict(zip('zero one two three four five six seven eight nine ten'.split(), range(11)))
_SIGHT = r'(?:,? where you (?:find|see)| and see) (?:an? |the )?([^.,\n]{1,80})'
_MOVE = re.compile(r'(?:Then you|You) move ([a-z-]{2,12}) (?:for|by) (\w{1,9}) steps?(?:'+_SIGHT+r')?')
_JUMP = re.compile(r'Then,? you jump to a random vertex (\w+)'+_SIGHT)
_BACK = re.compile(r'Then you jump back to the random vertex (\w+) and do the following moves: (.+)')


def _count(text):
    value = int(text) if re.fullmatch(r'\d{1,4}', text) else _NUM.get(text)
    if value is None or value <= 0:
        raise ValueError('Expected a positive number')
    return value


def _shift(pos, direction, steps):
    if direction not in _DIRECTION:
        raise ValueError('Unknown direction')
    dx, dy = _DIRECTION[direction]
    return pos[0] + dx*steps, pos[1] + dy*steps


def _translate(frames, unique):
    """Fit a translation only if a unique shared object fixes both coordinate frames."""
    result = frames[-1].copy()
    if not unique:
        return result
    for other in reversed(frames[:-1]):
        here, there = [{obj: p for p, obj in frame.items()} for frame in (result, other)]
        if len(here) != len(result) or len(there) != len(other):
            raise ValueError('Duplicate landmark')
        shifts = {(here[name][0]-there[name][0], here[name][1]-there[name][1])
                  for name in here.keys() & there.keys()}
        if len(shifts) != 1:
            raise ValueError('No unique translation')
        dx, dy = shifts.pop()
        for (x, y), obj in other.items():
            if result.setdefault((x+dx,y+dy), obj) != obj:
                raise ValueError('Inconsistent maps')
    return result


def walk(text):
    if 'tile map' not in text or 'What will you find?' not in text:
        return None
    first = re.search(r'(?:Initially, you are positioned|You are initially)[^.\n]{1,140}?'+_SIGHT+r'\. ', text)
    if not first:
        return None
    log = text[first.end():].partition(' What will you find?')[0].removesuffix('.')
    if len(log)>38000:
        return None
    pos = (0, 0)
    frames, anchor, moves = [{pos: first[1]}], None, 0
    for event in log.split('. '):
        if event == "Then you don't move for a while":
            continue
        if jump := _JUMP.fullmatch(event):
            if anchor:
                return None
            anchor, pos = jump[1], (0, 0)
            frames.append({pos: jump[2]})
        elif back := _BACK.fullmatch(event):
            if back[1] != anchor:
                return None
            pos = (0, 0)
            for direction in back[2].split(', '):
                pos = _shift(pos, direction, 1)
                moves += 1
        elif move := _MOVE.fullmatch(event):
            steps = _count(move[2])
            pos = _shift(pos, move[1], steps)
            moves += steps
            if move[3] and frames[-1].setdefault(pos, move[3]) != move[3]:
                return None
        else:
            return None
    if not moves:
        return None
    unique = 'unique object' in text
    if len(frames)>1 and pos in frames[-1] and not unique:
        known = frames[-1]
    else:
        known = _translate(frames, unique)
    value = known.get(pos)
    if value is None and '"unknown"' in text and (unique or len(frames)==1):
        value = 'unknown'
    return Calculation('trace relative coordinates', {'moves': moves, 'landmarks': len(known),
                       'origin': anchor or 'initial', 'final_coordinate': pos}, value)


_RING = re.compile(r'circular path consisting of (\d{1,4}) connected dots\..*?where you find (?:an? )?([^.,]+)\. '
                   r'Moving in a (clockwise|counter-clockwise) direction from the ([^,]+), '
                   r'the elements on the path are ([^.]+)\. Starting from the ([^,]+), ([^.]+)\.')
_TURN = re.compile(r'[Yy]ou move around the ring by (\d{1,6}) steps? in a (clockwise|counter-clockwise) direction')
_SIGHTING = re.compile(_TURN.pattern + r'(?:' + _SIGHT + r')?')
_CIRCLE = re.compile(r'circular (?:grid|path) consisting of (\d{1,4}) connected dots\.'
                     r'(?: Starting from a vertex, you will move along the edges of the circular (?:grid|path)\.)?'
                     r' Initially, you are positioned [^.\n]{1,160}?' + _SIGHT + r'\. ')


def _sightings(text, start):
    size = _count(start[1])
    steps, sep, query = text[start.end():].partition('. What will you find?')
    if size < 2 or not sep or len(steps) > 38000 or text.count('What will you find?') != 1:
        return None
    pos, known = 0, {0: start[2]}
    turns = steps.split('. ')
    for step in turns:
        turn = _SIGHTING.fullmatch(step)
        if not turn or not int(turn[1]):
            return None
        direction = 1 if turn[2] == 'clockwise' else -1
        pos = (pos + direction * int(turn[1])) % size
        if turn[3] and known.setdefault(pos, turn[3]) != turn[3]:
            return None
    value = known.get(pos)
    if value is None and re.search(r'\bnot (?:previously )?seen\b[^.\n]{0,120}"unknown"', query):
        value = 'unknown'
    return Calculation('modular walk with observations', {'size': size, 'turns': len(turns),
                       'landmarks': len(known), 'end_index': pos}, value)


def ring(text):
    if 'move around the ring' in text and 'the elements on the path are' not in text and (start := _CIRCLE.search(text)):
        if text.count('connected dots.') != 1:
            return None
        return _sightings(text, start)
    if 'circular path' not in text or len(text)>8000:
        return None
    data = _RING.search(text)
    if not data or data[2] != data[4]:
        return None
    objects = [data[2]] + [re.sub(r'^(?:an? |the )', '', s) for s in re.split(', (?:and )?', data[5])]
    if len(set(objects)) != len(objects) or len(objects)!=int(data[1]) or data[6] not in objects:
        return None
    delta = 0
    for turn in data[7].split(', and '):
        move = _TURN.fullmatch(turn)
        if not move:
            return None
        delta += int(move[1]) * (1 if move[2]==data[3] else -1)
    start = objects.index(data[6])
    end = (start+delta) % len(objects)
    return Calculation('modular walk', {'size': len(objects), 'direction': data[3], 'start_index': start,
                       'displacement': delta, 'end_index': end}, objects[end])


def _list(text):
    words = re.split(r', (?:and )?| and ', text.removeprefix('and '))
    if any(not re.fullmatch(r'[\w-]{1,50}', w) for w in words) or len(words)!=len(set(words)):
        raise ValueError('Malformed node list')
    return words


def relatives(text):
    question = re.search(r'What (?:is|are) the (cousin|sibling|parent|grandparent|child|grandchild)(?:s|ren)? of (?:the )?([\w-]+)\?', text)
    if not question or 'children' not in text:
        return None
    parent, children = {}, defaultdict(set)
    no_children, no_grandchildren = set(), set()
    groups = []

    def connect(a, b):
        if a == b or parent.setdefault(b,a) != a or len(parent) > 2048:
            raise ValueError('Invalid parent')
        children[a].add(b)

    for line in text[:question.start()].strip().removesuffix('.').split('. '):
        if line.endswith(' are siblings'):
            groups.append(_list(line.removesuffix(' are siblings')))
            continue
        statement = re.fullmatch(r'([\w-]+) has (?:no grandchildren but has )?(\w+) (grand)?children[;:] (.+)',line)
        if not statement:
            if empty := re.fullmatch(r'([\w-]+) has no (grand)?children', line):
                (no_grandchildren if empty[2] else no_children).add(empty[1])
                continue
            if 'tree structure with' in line:
                continue
            return None
        root, count, grand, body = statement.groups()
        if 'has no grandchildren but' in line:
            no_grandchildren.add(root)
        size = 0
        if grand:
            extra = re.search(r'\) and (\d{1,3}) children: (.+)$', body)
            if extra:
                added = _list(extra[2])
                if len(added) != _count(extra[1]):
                    return None
                for name in added:
                    connect(root, name)
                body = body[:extra.start()+1]
            if not body.endswith(')'):
                return None
            for part in re.split(r'\)(?:, | and )', body[:-1]):
                branch, sep, owner = part.partition(' (whose parent is ')
                if not sep or not re.fullmatch(r'[\w-]{1,50}', owner):
                    return None
                connect(root, owner)
                for name in _list(branch):
                    connect(owner, name)
                    size += 1
        else:
            for name in _list(body):
                connect(root, name)
                size += 1
        if size != _count(count):
            return None
    for names in groups:
        owners = {parent[n] for n in names if n in parent}
        if len(owners) > 1:
            return None
        owner = next(iter(owners), object())
        for name in names:
            connect(owner, name)
    if any(children.get(n) for n in no_children):
        return None
    if any(children.get(c) for n in no_grandchildren for c in children.get(n, ())):
        return None
    resolved = set()
    for node in parent:
        path = set()
        while node in parent and node not in resolved:
            if node in path:
                return None
            path.add(node)
            node = parent[node]
        resolved.update(path)
    kind, item = question.groups()
    owner = parent.get(item)
    grandparent = parent.get(owner)
    if kind == 'cousin' and grandparent is not None:
        found = {node for other in children[grandparent] if other != owner for node in children[other]}
    elif kind == 'sibling' and owner is not None:
        found = children[owner] - {item}
    elif kind == 'parent' and isinstance(owner, str):
        found = {owner}
    elif kind == 'grandparent' and isinstance(grandparent, str):
        found = {grandparent}
    elif kind == 'child':
        found = children[item]
    elif kind == 'grandchild':
        found = {node for direct in children[item] for node in children[direct]}
    else:
        return None
    if not found or item in found:
        return None
    return Calculation('tree relationships', {'relation': kind, 'node': item, 'links': len(parent)},
                       ', '.join(sorted(found)))
