"""Find word correspondences in two independently shuffled lists of phrases."""

from collections import Counter, defaultdict
import re

from .calculation import Calculation, checkpoint


_ENTRY = re.compile(r'^([1-9][0-9]?|[A-Z])[.)][ \t]+([^\n]{1,160})$', re.M)


def _tokens(phrase):
    return tuple(w.strip('.,?!;:').casefold() for w in phrase.split())


def _incidence(rows):
    links = defaultdict(list)
    for i, row in enumerate(rows):
        for word in row:
            links[word].append(i)
    return links


def _features(rows):
    """A translation must preserve frequencies of a word and of all its neighbours."""
    indices = _incidence(rows)
    signatures = [tuple(sorted(len(indices[x]) for x in row)) for row in rows]
    return {w: tuple(sorted(signatures[i] for i in ii)) for w, ii in indices.items()}


def _compatible(left, right, mapping, blocks):
    """The multiset of partial phrases must agree for any extension to a bijection."""
    targets = set(mapping.values())
    a = Counter((key, tuple(sorted(mapping[w] for w in row if w in mapping)))
                for key, row in zip(blocks, left, strict=True))
    b = Counter((key, tuple(sorted(w for w in row if w in targets)))
                for key, row in zip(blocks, right, strict=True))
    return a == b


def correspondences(left, right, *, limit=3000, blocks=None):
    """Collect every possible alignment. Discard the entire search if it reaches the cap."""
    a, b = _features(left), _features(right)
    if not 2 <= len(a) == len(b) <= 40 or len(left) != len(right) or Counter(a.values()) != Counter(b.values()):
        return None
    blocks = (0,) * len(left) if blocks is None else tuple(blocks)
    if len(blocks) != len(left):
        return None
    choices = {w: [v for v in b if b[v] == a[w]] for w in a}
    order = sorted(a, key=lambda w: (len(choices[w]), -len(a[w]), w))
    selected = {}
    supported = defaultdict(set)
    nodes = 0

    def visit():
        nonlocal nodes
        checkpoint()
        if len(selected) == len(order):
            for w, v in selected.items():
                supported[w].add(v)
            return True
        w = order[len(selected)]
        for v in choices[w]:
            if v in selected.values():
                continue
            nodes += 1
            if nodes > limit:
                return False
            selected[w] = v
            if _compatible(left, right, selected, blocks) and not visit():
                return False
            del selected[w]
        return True

    if visit() and supported:
        return dict(supported)
    return None


def _clues(rows, labels, query):
    """Show spelling evidence without assuming that a repeated segment is a morpheme."""
    occurrences = defaultdict(set)
    for label, row in zip(labels, rows, strict=True):
        checkpoint()
        for word in row:
            for sought in query:
                if word == sought:
                    occurrences['word', word].add(label)
                    continue
                for side in ('prefix', 'suffix'):
                    for n in range(min(len(word), len(sought), 32), 2, -1):
                        part = slice(n) if side == 'prefix' else slice(-n, None)
                        if word[part] == sought[part]:
                            occurrences[side, word[part]].add(label)
                            break
    output = []
    for (kind, segment), which in sorted(occurrences.items(), key=lambda it: (
            it[0][0] != 'word', -len(it[0][1]), -len(it[1]), it[0])):
        if len(which) < len(rows):
            output.append({kind: segment, 'labels': [label for label in labels if label in which]})
    return output[:4]


def shuffled(text, query):
    """Parse consecutive pairs of numbered and lettered lists, preserving block membership."""
    entries = _ENTRY.findall(text)
    n = len(entries) // 2
    if not 3 <= n <= 26 or len(entries) != 2 * n:
        return None
    blocks = []
    pos = 0
    while pos < n:
        end = pos
        while end + pos < len(entries) and entries[end + pos][0].isdigit():
            end += 1
        if not pos + 2 <= end <= n:
            return None
        labels = [label for label, _ in entries[2 * pos:2 * end]]
        if labels != [str(i + 1) for i in range(pos, end)] + list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'[pos:end]):
            return None
        blocks.append((pos, end))
        pos = end
    entries = [entry for side in range(2) for a, b in blocks
               for entry in entries[2*a + side*(b-a):2*a + (side+1)*(b-a)]]
    labels, body = zip(*entries)
    rows = [_tokens(phrase) for phrase in body]
    words = _tokens(query)
    if any(not row or len(row) > 12 or not all(row) for row in [words, *rows]):
        return None
    left, right = rows[:n], rows[n:]
    # A pairing across independently shuffled blocks can suggest an impossible translation.
    links = correspondences(left, right, blocks=[a for a, b in blocks for _ in range(a, b)])
    metadata = {}
    if len(blocks) > 1:
        metadata['paired_blocks'] = [dict(numbers=list(labels[a:b]), letters=list(labels[n+a:n+b])) for a, b in blocks]
    if links:
        matches = [{'numbered': a, 'possible_in_lettered': sorted(values)}
                   for a, values in sorted(links.items()) if a in words or set(words) & values]
        if matches:
            return Calculation('shuffled phrase matching', {
                'pairs': n, 'correspondences': matches[:8], **metadata,
                'assumption': 'one-to-one vocabulary preserving word counts in each phrase, word order unknown',
            })
    hits = _clues(left, labels[:n], words) + _clues(right, labels[n:], words)
    if not hits:
        return None
    contrasts = []
    for group, indices in ((left, labels[:n]), (right, labels[n:])):
        for word, items in sorted(_incidence(group).items(), key=lambda pair: (-len(set(pair[1])), pair[0])):
            if 2 <= len(set(items)) < n:
                contrasts.append([word, [indices[i] for i in sorted(set(items))]])
    return Calculation('shuffled vocabulary overlaps', {
        'query_parts': hits, 'repeated_words': contrasts[:12], **metadata,
        'scope': 'spelling overlaps only, repeated concepts may have several surface forms',
    })
