"""Replay a bracket trace, a custom alphabet or a log of explicit exchanges."""

import re
from string import ascii_lowercase

from .calculation import Calculation, option


_PAIRS = dict(zip('([{<', ')]}>'))
_GLYPH = r'[(){}<>\[\]]'
_INPUT = re.compile(r'(?im)\b(?:input|sequence|ввод|последовательность)\s*:[ \t]*('
                    + _GLYPH + r'(?:[ \t]*' + _GLYPH + r')*)[ \t]*$')
_STEP = re.compile(r'(?im)^(?:thought|step|stage|шаг|этап)\s+(\d{1,6})[:.)]\s*([^\n]*)$')
_STACK = re.compile(r'(?:(?P<token>' + _GLYPH + r')\s*[;,→]\s*)?(?:stack|стек)\s*[:=]\s*'
                    r'(?P<state>empty|пуст(?:ой)?|(?:' + _GLYPH + r'[ \t]*)+)', re.I)


def _no_error(text):
    """A completed trace can use a user-specified no-error token, never an inferred label."""
    match = re.search(r'(?i)\b(?:write|return|answer) ["\x27]([\w-]{1,18})["\x27] if there (?:are|is) no '
                      r'(?:mistakes?|errors?)\b', text)
    return match[1] if match else None


def _numbered(steps):
    return all(int(n) == i for i, (n, _) in enumerate(steps, 1))


def _compact(text):
    return ''.join(c for c in text if c in '(){}<>[]')


def brackets(text):
    if not re.search(r'(?i)\b(?:stack|стек)\s*[:=]', text):
        return None
    sources = _INPUT.findall(text)
    if len(sources) != 1:
        return None
    source = _compact(sources[0])
    steps = _STEP.findall(text)
    if not steps or len(source) > 2048 or len(steps) > 2100:
        return None
    if not _numbered(steps):
        return None
    stack = []
    read = 0
    closed = False
    proof = {'input_length': len(source)}

    def conflict(reason, wanted, got):
        return Calculation('bracket stack', {**proof, 'first_disagreement': int(number),
                           'reason': reason, 'expected': wanted, 'reported': got}, number)

    for number, line in steps:
        row = _STACK.fullmatch(line)
        if row:
            if closed:
                return None
            token = row['token']
            if token:
                wanted = source[read:read+1]
                if token != wanted:
                    return conflict('input symbol at position ' + str(read+1), wanted, token)
                read += 1
                if token in _PAIRS:
                    stack.append(token)
                elif not stack or _PAIRS[stack[-1]] != token:
                    return conflict('closing bracket', _PAIRS[stack[-1]] if stack else None, token)
                else:
                    stack.pop()
            displayed = _compact(row['state'])
            if displayed != ''.join(stack):
                return conflict('stack after ' + str(read) + ' symbols', ''.join(stack), displayed)
            continue
        if not read and not re.search(_GLYPH, line):
            continue
        end = re.search(r'(?i)\bfinal stack (?:is|=)\s*(.+)', line)
        pop = re.search(r'(?i)\bpop out\s+(.+)', line)
        answer = re.search(r'(?i)\b(?:answer is|closing sequence[:=])\s*(.*)', line)
        if not (end or pop or answer):
            return None
        if read != len(source):
            return conflict('end of input, symbols consumed', len(source), read)
        closed = True
        if end:
            wanted, got = ''.join(stack), _compact(end[1])
        elif pop:
            wanted, got = ''.join(reversed(stack)), _compact(pop[1])
        else:
            wanted, got = ''.join(_PAIRS[s] for s in reversed(stack)), _compact(answer[1])
        if got != wanted:
            return conflict('conclusion', wanted, got)
    if read == len(source):
        return Calculation('bracket stack', {**proof, 'first_disagreement': None, 'stack': ''.join(stack),
                           'completion': ''.join(_PAIRS[s] for s in reversed(stack))}, _no_error(text))
    return None


_ALPHABET = re.compile(r'(?i)\b(?:alphabet(?: order)?|алфавит)\s*[:=]?\s*\[([^\[\]\n]{2,512})\]')
_MOVED = re.compile(r'(?i)\b(?:english alphabet|latin alphabet),? except (?:that )?'
                    r'([a-z])(?: and ([a-z]))? (?:is|are) (?:the )?(swapped|first|last)'
                    r'(?: two)?(?: letters?)?[.\n]')
_WORDS = re.compile(r'(?im)\b(?:sort|order|отсортируй(?:те)?)\b[^:\n]{0,180}:\s*'
                    r'([^:\n]{3,4096})$')


def collate(text):
    if not re.search(r'(?i)\b(?:alphabet|алфавит)\b', text):
        return None
    explicit, moved, lines = _ALPHABET.findall(text), _MOVED.findall(text), _WORDS.findall(text)
    if len(explicit) + len(moved) != 1 or len(lines) != 1:
        return None
    if explicit:
        letters = re.split(r'[,\s]+', explicit[0].strip())
        if len(letters) == 1:
            letters = list(letters[0])
    else:
        a, b, how = (v.lower() for v in moved[0])
        if a == b or not b and how == 'swapped':
            return None
        if how == 'swapped':
            letters = list(ascii_lowercase.translate(str.maketrans(a+b, b+a)))
        else:
            others = ''.join(c for c in ascii_lowercase if c not in a+b)
            letters = list(a+b+others if how == 'first' else others+a+b)
    rank = {c: i for i, c in enumerate(letters)}
    if not 2 <= len(rank) == len(letters) <= 128 or not all(len(c) == 1 and c.isalpha() for c in rank):
        return None
    words = [w.strip() for w in lines[0].removesuffix('.').split(',')]
    if not 2 <= len(words) <= 256 or any(not w or not set(w) <= rank.keys() for w in words):
        return None
    descending = bool(re.search(r'(?i)\b(?:descending|reverse order|по убыванию)\b', text))
    ordered = sorted(words, key=lambda w: tuple(map(rank.get, w)), reverse=descending)
    return Calculation('lexicographic sort', {'alphabet': ''.join(letters), 'descending': descending,
                        'count': len(words)}, ', '.join(ordered))


_NAME = r'[^\W\d_]\w{0,31}'
_ASSIGN = re.compile(r'(?P<name>' + _NAME + r')\s*(?:=|\b(?:has|gets|holds|is playing|is dancing with)\b)'
                     r'\s*(?:an? )?(?P<value>[\w -]{1,80})')
_SWAP = re.compile(r'(' + _NAME + r')(?: and |\s*↔\s*)(' + _NAME + r')'
                   r'(?: (swap|switch|exchange|trade)(?: (?:their )?[\w-]{1,30})?| (discuss something|talk))?')
_ALIAS = re.compile(r"\s*\((?:let's call it |labelled |named )?(?:Action|Step) (\d{1,5})\)$")
_REPEAT = re.compile(r'(?:Action|Step) (\d{1,5}) repeats|[Rr]epeat (?:Action|Step) (\d{1,5})')


def _exchange_log(fields, actions):
    # The inverse walk independently tracks where each final item originated.
    owners = {}
    for field in re.split(r',\s*(?:and )?', fields):
        pair = _ASSIGN.fullmatch(field.strip())
        if not pair or pair['name'] in owners:
            return None
        owners[pair['name']] = pair['value'].strip()
    if not 2 <= len(owners) <= 40 or len(set(owners.values())) != len(owners):
        return None
    events, labels = [], {}
    for action in actions:
        alias = _ALIAS.search(action)
        if alias:
            if alias[1] in labels:
                return None
            action = action[:alias.start()]
        swap, repeat = _SWAP.fullmatch(action), _REPEAT.fullmatch(action)
        if repeat:
            label = repeat[1] or repeat[2]
            if label not in labels:
                return None
            event = labels[label]
        elif swap and swap[1] in owners and swap[2] in owners:
            if not (swap[3] or swap[4] or '↔' in action):
                return None
            event = None if swap[4] else (swap[1], swap[2])
        elif action in ('nothing happens for a while', 'nothing happens', 'wait', 'skip'):
            event = None
        else:
            return None
        if alias:
            labels[alias[1]] = event
        if event:
            events.append(event)
    state = owners.copy()
    for a, b in events:
        state[a], state[b] = state[b], state[a]
    inverse = {who: who for who in owners}
    for a, b in reversed(events):
        inverse[a], inverse[b] = inverse[b], inverse[a]
    if any(state[dest] != owners[src] for src, dest in inverse.items()):
        return None
    return dict(final=state, swaps=len(events), actions=len(actions), labels=len(labels))


def exchanges(text):
    if not re.search(r'\b(?:swap|switch|exchange|trade)\b|↔', text):
        return None
    formal = re.search(r'(?im)^initial:\s*([^\n]+)\n(?:moves|exchanges):\s*([^\n]+)$', text)
    if formal:
        fields, actions = formal[1], [event.strip() for event in formal[2].split(';')]
        tail = text[formal.end():]
    else:
        head, sep, log = text.partition('First, ')
        if not sep or len(head) > 4096 or 'First, ' in log:
            return None
        start = re.findall(r':\s*([^.:\n]{3,3000},[^.:\n]{3,2000})\.', head)
        if len(start) != 1:
            return None
        fields = start[0]
        parts = re.split(r'\.\s+(?:Then|Finally|Next|After that),\s+', log)
        final, dot, tail = parts[-1].partition('. ')
        if not dot or not re.match(r'(?:At the end|Who |What |Which )', tail):
            return None
        actions = parts[:-1] + [final]
    if not 1 <= len(actions) <= 2048:
        return None
    facts = _exchange_log(fields, actions)
    if not facts:
        return None
    query = re.search(r'(?:, |^Who is |^What does )(' + _NAME + r') (?:is playing|is dancing with|'
                      r'has|have|hold|holds)\b', tail, re.M)
    value = None
    if query and query[1] in facts['final']:
        facts['requested_owner'] = query[1]
        value = option(tail, facts['final'][query[1]])
    return Calculation('replay swaps and check inverse permutation', facts, value)


_ORDINALS = ('first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh', 'eighth', 'ninth', 'tenth')
_QUOTED_WORD = re.compile(r'"([a-z\x27-]{1,64})"')
_LETTER_RANK = re.compile(r'"([a-z\x27-]{1,64})"\s*:\s*"([a-z])"\s*\((\d{1,3})\)')


def _rank_groups(expr, numbered):
    groups = []
    for group in expr.strip().removesuffix('.').split('<'):
        rank = re.match(r'\s*\((\d{1,3})\)\s*', group)
        if not rank and numbered:
            return None
        group = group[rank.end():].strip() if rank else group.strip()
        names = _QUOTED_WORD.findall(group)
        if not names or len(set(names)) != len(names):
            return None
        if len(names) > 1 and not (group.startswith('[') and group.endswith(']') and '?' in group):
            return None
        groups.append((int(rank[1]) if rank else None, frozenset(names)))
    return groups


def check_sort(text):
    """Check rank annotations, tie splitting, word conservation and the displayed final order."""
    if 'alphabet' not in text.lower() or not _LETTER_RANK.search(text):
        return None
    lists = re.findall(r'(?im)\blist:\s*([a-z\x27 -]{3,2000})$', text)
    if len(lists) != 1:
        return None
    words = lists[0].split()
    if not 2 <= len(words) == len(set(words)) <= 128:
        return None
    blocks, pending, finished = [frozenset(words)], None, False
    steps = _STEP.findall(text)
    if len(steps) > 256 or not _numbered(steps):
        return None

    def conflict(reason):
        return Calculation('alphabetic order trace', {'first_disagreement': int(number), 'reason': reason}, number)

    for number, line in steps:
        if finished:
            return None
        annotations = _LETTER_RANK.findall(line)
        if annotations:
            if pending:
                return None
            marker = re.search(r'(?i)\b([a-z]+) letters?:\s*"', line)
            if not marker or marker[1].lower() not in _ORDINALS:
                return None
            offset = _ORDINALS.index(marker[1].lower())
            claims = frozenset(w for w, _, _ in annotations)
            if claims not in blocks or len(claims) != len(annotations):
                return conflict('letter annotations do not cover one unresolved group')
            if len({w[:offset] for w in claims}) != 1:
                return conflict('compared a later letter before resolving earlier letters')
            ranks = {}
            for word, char, rank in annotations:
                if word[offset:offset+1] != char or ord(char)-96 != int(rank):
                    return conflict(f'letter {offset+1} or its rank is wrong for {word}')
                ranks.setdefault(int(rank), set()).add(word)
            pending = (blocks.index(claims), [(r, frozenset(ranks[r])) for r in sorted(ranks)])
            continue
        done = re.search(r'(?i)\b(?:answer is|final order:)\s*(.+)', line)
        if done:
            if pending or any(len(block) != 1 for block in blocks):
                return None
            if done[1].rstrip('.').split() != sorted(words):
                return conflict('final words differ from the sorted input')
            finished = True
            continue
        if not pending or ':' not in line:
            return None
        i, groups = pending
        local, _, whole = line.partition(':')[2].partition(' for the subpart')
        observed = _rank_groups(local, True)
        if observed is None:
            return None
        if observed != groups:
            return conflict('rank, order or membership differs from the annotated letters')
        blocks[i:i+1] = [group for _, group in groups]
        pending = None
        if 'we have ' in whole:
            tail = whole.partition('we have ')[2]
            if '"' in tail:
                summary = _rank_groups(tail, False)
                if summary is None:
                    return None
                if [group for _, group in summary] != blocks:
                    return conflict('the merged order does not preserve the current groups')
            elif tail.rstrip('.').split() != sorted(words):
                return conflict('merged words differ from the sorted input')
    if finished:
        return Calculation('alphabetic order trace', {'words': len(words), 'steps': len(steps),
                           'checks': 'letter ranks, tie groups, final list', 'first_disagreement': None}, _no_error(text))
    return None
