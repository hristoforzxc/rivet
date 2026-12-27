"""Lossless references within a single outgoing request. No state crosses requests."""

from collections import Counter
import json
import re


_CHUNK = re.compile(r'@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@\n')


def compact_diff(diff, text):
    """Reference complete runs of added lines already present in the review's full draft."""
    if not 960 <= len(diff) <= 64_000 or not text:
        return None
    lines = text.splitlines(keepends=True)
    parts = []
    source = diff.splitlines(keepends=True)
    line = None
    i = start = 0
    while i < len(source):
        row = source[i]
        if hunk := _CHUNK.fullmatch(row):
            line = int(hunk[1]) - 1
        elif line is not None and row.startswith(' '):
            line += 1
        elif line is not None and row.startswith('+'):
            # A truncated diff, a newline marker, or a different draft must
            # never result in a reference to text we have not matched exactly.
            end = i
            while end < len(source) and source[end].startswith('+'):
                pos = line + end - i
                if (not 0 <= pos < len(lines) or not lines[pos].endswith('\n')
                        or source[end][1:] != lines[pos]):
                    return None
                end += 1
            if sum(map(len, source[i:end])) >= 720:
                parts.extend((''.join(source[start:i]), {'added_lines': [line + 1, line + end - i]}))
                start = end
            line += end - i
            i = end
            continue
        i += 1
    if not parts:
        return None
    if start < len(source):
        parts.append(''.join(source[start:]))
    return {'parts': parts, 'join': 'Concatenate in order. For added_lines, take the inclusive 1-based '
            'lines from this path in contents and prefix each with +.'}


class ReadIndex:
    """Refer only to literal text in this request's snapshot or earlier results."""

    def __init__(self, turns, pinned=None):
        self._ids = Counter(item['call_id'] for turn in turns for item in turn
                            if item.get('type') == 'function_call')
        self._pinned = pinned or {}
        self._pages = {}
        self._listings = {}
        self.whole_files = {}

    def reduce(self, call, result):
        name, label = call['name'], call['call_id']
        if self._ids[label] != 1 or not label or len(label) > 160:
            return False
        args = json.loads(call['arguments'])
        path = args.get('path')
        offset = args.get('offset', 0)
        if name in ('search', 'files'):
            field = 'matches' if name == 'search' else 'files'
            key = (name, args.get('query', ''), offset)
            previous = self._listings.get(key)
            if previous and previous[0] == result:
                del result[field]
                result[field + '_in_result'] = previous[1]
                return True
            self._listings[key] = (result, label)
            return False

        text = result['text']
        if len(text) < 512:
            return False
        if not offset and result['next_offset'] is None:
            if self._pinned.get(path) == text:
                del result['text']
                result['whole_file_in_snapshot_contents'] = path
                return True
            previous = self.whole_files.get(path)
            if previous and previous[0] == text:
                del result['text']
                result['whole_file_in_read_result'] = previous[1]
                return True
            self.whole_files[path] = (text, label)
            return False

        # Keep short navigation excerpts readable on their own. A slice of the
        # last few lines is often the specific definition or call the user wants.
        if len(text) < 2048:
            return False
        # A page is never evidence about unseen text. Share only a byte-for-byte
        # identical overlap at the same position in another page of this path.
        pages = self._pages.setdefault(path, [])
        best, parts = 0, None
        for start, src, prior in pages:
            left = max(start, offset)
            right = min(start + len(src), offset + len(text))
            saving = right - left - len(prior)
            if saving < 720 or saving <= best:
                continue
            a, b = left - offset, right - offset
            lo, hi = left - start, right - start
            if text[a:b] != src[lo:hi]:
                continue
            parts = [part for part in (text[:a], {'read_result': prior, 'text_slice': [lo, hi]}, text[b:]) if part]
            best = saving
        if parts is None:
            pages.append((offset, text, label))
            return False
        del result['text']
        result['text_parts'] = parts
        result['join'] = 'Concatenate in order. text_slice is [start, end) in the referenced read text, in characters.'
        return True
