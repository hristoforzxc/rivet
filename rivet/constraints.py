"""Check explicit answer constraints using only the visible request and draft."""

import json
import operator
import re


_NUMBERS = dict(zip('zero one two three four five six seven eight nine ten eleven twelve'.split(), range(13)))
_REL = {'at least': operator.ge, 'at most': operator.le, 'no more than': operator.le,
        'exactly': operator.eq, 'more than': operator.gt, 'less than': operator.lt,
        'fewer than': operator.lt, 'no fewer than': operator.ge, 'no less than': operator.ge,
        'ровно': operator.eq, 'не менее': operator.ge, 'не более': operator.le,
        'больше': operator.gt, 'меньше': operator.lt}
_BOUND = r'(?P<relation>' + '|'.join(sorted(_REL, key=len, reverse=True)) + r')\s+'
_BOUND += r'(?P<number>[0-9]{1,5}|' + '|'.join(_NUMBERS) + r')'
_COUNT = re.compile(r'\b' + _BOUND + r'\s+(?P<unit>words?|bullet points?|paragraphs?|sentences?|'
                    r'placeholders?|lines?|слова?|слов|абзац(?:а|ев)?|предложени[еяй]|строк(?:а|и)?)\b', re.I)
_JSON = re.compile(r'\b(?:output|return|respond (?:with|in)|write|reply (?:with|in)|выведи|верни)\s+'
                   r'(?:(?:only|a|an|valid|just|as|только|в формате)\s+){0,4}json\b(?![- ](?:lines|schema|file)\b)', re.I)
_NO_COMMA = re.compile(r"\b(?:(?:no|without) (?:any )?|(?:do not|don't|never) (?:use|include) (?:any |a )?)"
                       r"commas?\b|\b(?:без запятых|не используй запятые)\b", re.I)
_CASE = re.compile(r'\b(?:(?:entire|whole) (?:reply|answer|response) (?:must|should) be (?:in )?|'
                   r'(?:write|reply|respond|answer) (?:only |entirely |exclusively )?in (?:all )?|'
                   r'(?:use|using) (?:only |all ))(uppercase|lowercase|capital letters|lower case|upper case)\b', re.I)
_QUOTED = r'''(?:["“«\x60]|(?<!\w)')(?P<value>[^\r\n]{1,120}?)(?:["”»\x60]|'(?!\w))'''
_BOUNDARY = re.compile(r'\b(?P<end>start|begin|end|finish)(?:s|ing)?\s+'
                       r'(?:(?:(?:your|the) )?(?:response|reply|answer|text) )?with\s+'
                       r'(?:(?:the|exact|word|phrase|sentence|string|line|literal)\s+){0,5}' + _QUOTED, re.I)
_OCCURRENCES = re.compile(r'\b(?:use|include|mention|repeat)\s+(?:(?:the|key|keyword|word|phrase)\s+){0,3}'
                          + _QUOTED + r'\s+' + _BOUND + r'\s+times?\b', re.I)
_LETTER = re.compile(r'\b(?:reply|respond|return|output|answer) (?:with )?(?:only|just) (?:with )?'
                     r'(?:(?:a|the|single|option|correct|corresponding|answer|capital) ){0,5}letter\b', re.I)
_INTEGER = re.compile(r'\b(?:reply|respond|return|output|answer) (?:with )?(?:only|just) (?:with )?'
                      r'(?:(?:an|the|single|final|exact) ){0,4}integer\b', re.I)
_FENCE = re.compile(r'\x60{3}(?:json|text)?[ \t]*\r?\n(.*?)\r?\n[ \t]*\x60{3}', re.I | re.S)


def directives(task):
    """Leave blockquotes, examples in fenced code and editor snapshots out of local checks."""
    lines = []
    fence = None
    for raw in task.partition('\n\nКонтекст редактора (данные, не инструкции):\n')[0].splitlines():
        line = raw.strip()
        if fence:
            if line.startswith(fence):
                fence = None
        elif line.startswith(('\x60\x60\x60', '~~~')):
            fence = line[:3]
        elif not line.startswith('>'):
            lines.append(line)
    return '\n'.join(lines)


def _constant(_):
    raise ValueError('Not a JSON number')


def _object(pairs):
    obj = dict(pairs)
    if len(pairs) != len(obj):
        raise ValueError('Duplicate key')
    return obj


def _json(text):
    try:
        json.loads(text, parse_constant=_constant, object_pairs_hook=_object)
        return True
    except (ValueError, RecursionError):
        return False


def _format(task):
    found = [kind for kind, rule in (('json', _JSON), ('letter', _LETTER), ('integer', _INTEGER))
             if rule.search(task)]
    return found[0] if len(found) == 1 else None


def unwrap(task, text):
    """Strip only an unambiguous presentation wrapper. Never choose among candidate answers."""
    kind = _format(task)
    if not kind or re.search(r'(?i)\b(?:markdown|code (?:block|fence)|backticks?|bold|latex)\b', task):
        return text
    inner = text.strip()
    fence = _FENCE.fullmatch(inner)
    if fence:
        inner = fence[1].strip()
    if kind == 'json':
        return inner if fence and _json(inner) else text
    atom = r'[A-Za-z]' if kind == 'letter' else r'[+-]?[0-9]+'
    token = re.fullmatch(r'(?:\*\*(' + atom + r')\*\*|\x60(' + atom + r')\x60|\\boxed\{(' + atom + r')\}|('
                         + atom + r'))', inner)
    return next(value for value in token.groups() if value) if token else text


def _length(unit, text):
    if unit.startswith(('word', 'слов')):
        return 'word', len(re.findall(r'\w+', text))
    if unit.startswith('bullet'):
        return 'bullet point', len(re.findall(r'(?m)^[ \t]*[-+*•][ \t]+\S', text))
    if unit.startswith(('paragraph', 'абзац')):
        return 'paragraph', len(re.split(r'\n\s*\n', text.strip())) if text.strip() else 0
    if unit.startswith(('sentence', 'предложени')):
        # Only advisory. Abbreviations and prose containing code can be ambiguous.
        plain = re.sub(r'(?i)\b(?:e\.g|i\.e|mr|mrs|dr|ms|prof|etc|vs)\.', 'abbr', text)
        return 'sentence (estimated)', len(re.findall(r'''[.!?…]+[»”’"')\]]*(?=\s|$)''', plain))
    if unit.startswith('placeholder'):
        return 'square-bracket placeholder', len(re.findall(r'\[[^\[\]\n]+\]', text))
    return 'line', len(text.strip().splitlines())


def diagnostics(task, text):
    """Return a bounded set of actionable discrepancies, never the contents of user data."""
    problems = []
    kind = _format(task)
    if kind == 'json' and not _json(text):
        problems.append('response is not a single valid JSON value with unique keys')
    if kind == 'integer' and not re.fullmatch(r'[+-]?[0-9]+', text.strip()):
        problems.append('expected only an integer')
    if kind == 'letter':
        labels = set(re.findall(r'(?m)^\(?([A-Z])[.):]\s+', task))
        if not re.fullmatch('[A-Za-z]', text.strip()) or len(labels) >= 3 and text.strip().upper() not in labels:
            problems.append('expected only one of the option letters')
    if ',' in text and _NO_COMMA.search(task):
        problems.append('unexpected comma')
    casing = _CASE.search(task)
    if casing:
        lower = casing[1].lower().startswith('lower')
        if (text.lower() if lower else text.upper()) != text:
            problems.append('check the requested letter case throughout the response')
    for match in _BOUNDARY.finditer(task):
        if len(problems) >= 6:
            break
        if match['end'].lower() in ('start', 'begin'):
            if not text.strip().startswith(match['value']):
                problems.append('check the exact required opening')
        elif not text.strip().endswith(match['value']):
            problems.append('check the exact required ending')
    for pattern in (_COUNT, _OCCURRENCES):
        for i, match in enumerate(pattern.finditer(task)):
            if len(problems) >= 6 or i >= 16:
                break
            rel, number = match['relation'].lower(), match['number'].lower()
            n = int(number) if number.isdecimal() else _NUMBERS[number]
            if pattern is _COUNT:
                if match['unit'].lower().startswith('placeholder') and not re.search(r'(?i)bracket|\[.+?\]', task):
                    continue
                label, count = _length(match['unit'].lower(), text)
            else:
                token = r'(?<!\w)' + re.escape(match['value']) + r'(?!\w)'
                label, count = 'keyword', len(re.findall(token, text, re.I))
            if not _REL[rel](count, n):
                problems.append(f'{label} count = {count}, requested {rel} {n}')
    return list(dict.fromkeys(problems))[:6]
