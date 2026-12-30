"""Offer an advisory string transformation for an explicitly referenced pair table."""

import csv
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
import re

from . import evidence, rewrites


_INTENT = re.compile(r'\b(?:learn|infer|reconstruct|recover|deduce|induce|derive|predict|'
                     r'найд\w*|определ\w*|восстанов\w*|вывед\w*|предскаж\w*)\b', re.I)
_TRANSFORM = re.compile(r'\b(?:substitutions?|replacements?|rewrit(?:es?|ing)|sound changes?|transductions?|'
                        r'(?:string|transformation|ordered|character|letter|phonological) rules?|'
                        r'замен\w*|преобразован\w*|переписыван\w*|фонетическ\w*|подстанов\w*)\b', re.I)
_EXAMPLES = re.compile(r'\b(?:pairs?|examples?|mappings?|training|образц\w*|пример\w*|пар(?:ы|ам|ах|у)?|'
                       r'обучающ\w*)\b', re.I)
_VOWELS = re.compile(r'\b(?:vowels?|гласн\w*)\b[ \t:=—–\-(*\x60\["\']{1,16}([^\W\d_]{2,32})'
                     r'(?=[\x60*\])"\']|[.,;](?:\s|$)|$)', re.I)
_HEADER = {'source', 'input', 'from', 'original', 'before', 'вход', 'исходное', 'до'}
_OUTPUT = {'target', 'output', 'to', 'result', 'after', 'выход', 'результат', 'после'}


@dataclass(frozen=True)
class Proposal:
    path: str
    sha256: str
    groups: dict[str, str]
    fit: rewrites.Fit
    pairs: tuple[tuple[str, str], ...] = ()

    def records(self):
        return [dict(rule._asdict()) for rule in self.fit.rules]

    def summary(self):
        return dict(input=self.path, distinct_inputs=self.fit.total, exact=self.fit.exact,
                    limited=self.fit.limited, classes=self.groups,
                    exceptions_input_expected_actual=self.fit.mismatches,
                    columns=list(rewrites.Rule._fields), ordered_rows=list(self.fit.rules))


def _classes(request, pairs):
    candidates = set(_VOWELS.findall(request))
    if len(candidates) != 1:
        return {}
    vowels = next(iter(candidates))
    alphabet = set(''.join(a + b for a, b in pairs))
    rest = alphabet - set(vowels)
    if (len(set(vowels)) != len(vowels) or not alphabet.intersection(vowels) or not rest
            or not all(c.isalpha() for c in alphabet) or alphabet.intersection('CV')):
        return {}
    return {'V': vowels, 'C': ''.join(sorted(rest))}


def detect(workspace, request, outputs, remaining, cancel, event):
    """Read one named two-column table. Never import project code or stage files here."""
    request = evidence.request_text(request)
    if (not outputs or not _INTENT.search(request) or not _TRANSFORM.search(request)
            or not _EXAMPLES.search(request) or remaining() < 12):
        return None
    inputs = []
    for name in workspace.files():
        if name in outputs or not name.lower().endswith(('.tsv', '.csv')):
            continue
        if re.search(r'(?<![\w.-])' + re.escape(name) + r'(?![\w-])', request.replace('\\', '/')):
            inputs.append(name)
    if len(inputs) != 1:
        return None
    path = inputs[0]
    try:
        text = workspace.read(path)
        if not 32 <= len(text) <= 128_000:
            return None
        sep = '\t' if path.lower().endswith('.tsv') else ','
        pairs = list(csv.reader(StringIO(text.removeprefix('\ufeff'), newline=''), delimiter=sep, strict=True))
        if not 12 <= len(pairs) <= 2049 or any(len(row) != 2 for row in pairs):
            return None
        if pairs[0][0].casefold() in _HEADER and pairs[0][1].casefold() in _OUTPUT:
            pairs.pop(0)
        if len(set(a for a, _ in pairs)) < 12:
            return None
        groups = _classes(request, pairs)
        event('rewrite_search', 'Подбираю порядок замен и проверяю его на парах строк')
        fit = rewrites.learn(pairs, groups, seconds=min(16., remaining() * .18),
                             cancelled=cancel.is_set if cancel is not None else None)
        remaining()
        if not fit.rules or fit.exact <= sum(a == b for a, b in {tuple(row) for row in pairs}):
            return None
        return Proposal(path, sha256(text.encode('utf-8')).hexdigest(), groups, fit, tuple(dict(pairs).items()))
    except (csv.Error, OSError, ValueError):
        return None


def replay(pairs, records, groups, remaining):
    """Interpret literal rules from the saved files independently of the fitting engine.

    Multi-character matches advance over the original word. Never execute a submitted
    rule as code. An unfamiliar rule language or a partial replay has no reported fit.
    """
    if not pairs or len(records) > 128 or remaining() < .2:
        return None
    rules = []
    for row in records:
        if not isinstance(row, dict):
            return None
        keys = set(row) - {'id', 'name'}
        for a, b in (('source', 'target'), ('src', 'tgt')):
            if {a, b} <= keys <= {a, b, 'left', 'right'}:
                src, tgt = row[a], row[b]
                break
        else:
            return None
        left, right = row.get('left', ''), row.get('right', '')
        if (not all(isinstance(x, str) and len(x) <= 48 for x in (src, tgt, left, right)) or not src
                or any(len(x) > 1 or x in ('C', 'V') and x not in groups for x in (left, right))):
            return None
        rules.append((src, tgt, groups.get(left, left), groups.get(right, right)))
    result = dict(exact=0, total=len(pairs), steps=len(rules), changed_pairs_matched=0)
    budget = 2_000_000
    for index, (source, expected) in enumerate(pairs):
        if index % 16 == 0 and remaining() < .15:
            return None
        word = source
        for src, tgt, left, right in rules:
            budget -= len(word) + 1
            if budget < 0:
                return None
            if src not in word:
                continue
            parts = []
            i = 0
            while i < len(word):
                end = i + len(src)
                if (word.startswith(src, i) and (not left or i > 0 and word[i-1] in left)
                        and (not right or end < len(word) and word[end] in right)):
                    parts.append(tgt)
                    i = end
                else:
                    parts.append(word[i])
                    i += 1
            word = ''.join(parts)
            if len(word) > 512:
                return None
        if word == expected:
            result['exact'] += 1
            result['changed_pairs_matched'] += source != expected
        elif 'mismatch' not in result:
            result['mismatch'] = dict(input=source, expected=expected, actual=word[:80])
    return result
