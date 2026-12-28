"""Bounded structural observations from input tables. Never send sampled cell values."""

from collections import Counter
import csv
from io import StringIO
from itertools import islice
import json
import re


_WINDOW = 64 * 1024
_RECORDS = 128
_WIDTH = 96


def _whole_lines(text):
    """Exclude an incomplete physical line, including the CR of a split CRLF."""
    chunk = text[:_WINDOW]
    if len(chunk) != len(text):
        if chunk.endswith('\r') and text[_WINDOW] == '\n':
            chunk = chunk[:-1]
        chunk = chunk[:1 + max(chunk.rfind('\n'), chunk.rfind('\r'))]
    return StringIO(chunk.removeprefix('\ufeff'), newline='')


def _delimiter(stream, suffix):
    if suffix == 'tsv':
        return '\t'
    # Choose a dialect only when the first record has a unique plausible separator.
    candidates = []
    for sep in (',', ';', '\t', '|'):
        stream.seek(0)
        try:
            first = next(csv.reader(stream, delimiter=sep, strict=True), [])
        except csv.Error:
            continue
        if len(first) >= 2:
            candidates.append(sep)
    stream.seek(0)
    return candidates[0] if len(candidates) == 1 else None


def _delimited(stream, suffix):
    sep = _delimiter(stream, suffix)
    if not sep:
        return None
    reader = csv.reader(stream, delimiter=sep, strict=True)
    first = next(reader, [])
    if not 2 <= len(first) <= _WIDTH:
        return None
    widths = Counter()
    blanks, padded = set(), set()
    lines = reader.line_num
    multiline = lines > 1
    try:
        for row in islice(reader, _RECORDS):
            multiline |= reader.line_num > lines + 1
            lines = reader.line_num
            widths[len(row)] += 1
            if len(row) != len(first):
                continue
            for pos, value in enumerate(row, 1):
                if not value.strip():
                    blanks.add(pos)
                if re.fullmatch(r'0[0-9]+', value):
                    padded.add(pos)
    except csv.Error:
        # A quoted record can span the sample boundary. Count only completed records.
        pass
    if not widths or len(widths) > 8:
        return None
    result = {'delimiter': sep, 'first_width': len(first), 'following_width_counts': dict(sorted(widths.items()))}
    if len(set(first)) < len(first):
        result['repeated_first_fields'] = True
    if multiline:
        result['multiline'] = True
    if blanks:
        result['blank_columns_1based'] = sorted(blanks)
    if padded:
        result['leading_zero_columns_1based'] = sorted(padded)
    return result


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('Repeated key')
    return obj


def _invalid(_):
    raise ValueError('Non-standard number')


def _objects(stream):
    first = None
    count = changed = nested = nulls = 0
    for line in islice(stream, _RECORDS):
        obj = json.loads(line, object_pairs_hook=_unique, parse_constant=_invalid)
        if type(obj) is not dict or len(obj) > _WIDTH:
            return None
        if first is None:
            first = set(obj)
        count += 1
        changed += set(obj) != first
        nested += any(isinstance(v, (dict, list)) for v in obj.values())
        nulls += None in obj.values()
    if count:
        return {'objects': count, 'different_keys_from_first': changed, 'with_nested_values': nested,
                'with_null': nulls}
    return None


def sample(path, text):
    """Describe at most 128 records after the first CSV row or 128 JSON Lines objects."""
    stream = _whole_lines(text)
    suffix = path.rsplit('.', 1)[-1].casefold()
    try:
        if suffix in ('csv', 'tsv'):
            return _delimited(stream, suffix)
        if suffix in ('jsonl', 'ndjson'):
            return _objects(stream)
    except (ValueError, RecursionError, csv.Error, OverflowError):
        return None
