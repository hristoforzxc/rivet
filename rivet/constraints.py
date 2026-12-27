"""Check explicit answer constraints using only the visible request and draft."""

import json
import operator
import re

from .recall import QUOTED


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
_RANGE = re.compile(r'\s*,?\s*(?:from\s+([+-]?[0-9]{1,18})\s+to\s+([+-]?[0-9]{1,18})'
                    r'|(?:in\s+)?\[\s*([+-]?[0-9]{1,18})\s*,\s*([+-]?[0-9]{1,18})\s*\])'
                    r'(?:\s+inclusive)?\s*(?=$|[.?!](?:\s|$))', re.I)
_PRECISION = re.compile(r'\b(?:(?:return|output|give|reply with|answer with) (?:only|just) '
                        r'|(?:your |the )?final answer must be (?:only )?)'
                        r'(?:(?:a|the|single|final|decimal) ){0,4}number (?:with|to) '
                        r'(?:exactly )?([0-9]{1,2}) decimal places?\b', re.I)
_RU_INTEGER = re.compile(r'\b(?:верни|выведи|напиши|укажи) (?:только|лишь) (?:одно )?целое число\b', re.I)
_RU_LETTER = re.compile(r'\b(?:верни|выведи|напиши|укажи) (?:только|лишь) (?:одну )?букву\b', re.I)
_JSON_SHAPE = re.compile(r'\s+(array|object)\b(?!\s+(?:or|and)\b)', re.I)
_FENCE = re.compile(r'\x60{3}(?:json|text)?[ \t]*\r?\n(.*?)\r?\n[ \t]*\x60{3}', re.I | re.S)


# Attribute the length to the requested output, never to a source noun phrase.
_START = r'(?:^|[.!?;]\s+)(?:(?:please|пожалуйста,?)\s+)?'
_WORD_TARGET = re.compile(
    _START + r'(?:(?:write|compose|draft|create|produce|give me)\s+(?:an?\s+)?'
    r'([1-9][0-9]{0,4})[-‐‑]word\s+[a-z]+\b|'
    r'(?:напиши(?:те)?|составь(?:те)?|придумай(?:те)?|создай(?:те)?)\s+'
    r'(?:([1-9][0-9]{0,4})[-‐‑]словн[а-яё]+\s+[а-яё]+\b|'
    r'[а-яё]+\s+(?:на|из)\s+([1-9][0-9]{0,4})\s+слов[ао]?\b))', re.I | re.M)
_SCOPED = re.compile(r'\b(?:each|per|every|or|кажд\w*|либо|или)\b', re.I)
_GLYPH = r'(?P<glyph>[a-zа-яё])\b'
_BANNED = re.compile(
    r"(?:" + _START + r"(?:(?:do not|don't|never) (?:use|contain|include)|avoid(?: using)?|"
    r"(?:(?:your|the) (?:reply|response|answer|text) )?(?:must|should) not (?:use|include|contain)) "
    r"|\bwithout (?:using )?)(?:the )?letter " + _GLYPH +
    r'(?:(?: anywhere)?(?: (?:in|throughout) (?:your|the) (?:reply|response|answer|text))?)'
    r'(?=\s*(?:[.!?;]|$))', re.I | re.M)
_RU_BANNED = re.compile(r'(?:' + _START + r'не (?:используй|включай)(?:те)? букву |\bбез буквы )'
                        + _GLYPH + r'(?=\s*(?:[.!?;]|$))', re.I | re.M)
_FREQUENCY = re.compile(
    _START + r'(?:(?:use|include|repeat) (?:the )?letter |(?:the )?letter |'
    r'(?:используй|повтори)(?:те)? букву |буква )' + _GLYPH +
    r'\s+(?:(?:(?:must|should) (?:appear|occur)|должна (?:встречаться|появиться))\s+)?'
    + _BOUND + r'\s+(?:times?|раз[а]?)\b(?=\s*(?:[.!?;]|$))', re.I | re.M)


def _writing_rules(task):
    """Recognize global instructions only. Keep quoted single letters as arguments."""
    def hide(match):
        value = match[0][1:-1]
        return value if len(value) == 1 and value.isalpha() else '…'

    visible = QUOTED.sub(hide, task).replace('’', "'")
    targets = set()
    for m in _WORD_TARGET.finditer(visible):
        end = re.search(r'[.!?;\n]', visible[m.end():m.end() + 201])
        if not end and len(visible) - m.end() > 200:
            continue
        if not _SCOPED.search(visible, m.end(), m.end() + end.start() if end else len(visible)):
            targets.add(int(next(v for v in m.groups() if v)))
    if len(targets) == 1:
        yield None, 'exactly', targets.pop()
    for pattern in (_BANNED, _RU_BANNED, _FREQUENCY):
        for m in pattern.finditer(visible):
            if pattern is _FREQUENCY:
                yield m['glyph'].lower(), m['relation'].lower(), _number(m['number'])
            else:
                yield m['glyph'].lower(), 'exactly', 0


def _number(token):
    return int(token) if token.isdecimal() else _NUMBERS[token.lower()]


def writing_requested(task):
    return bool(_COUNT.search(QUOTED.sub('…', task))) or next(_writing_rules(task), None) is not None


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
    found = {kind for kind, rule in (('json', _JSON), ('letter', _LETTER), ('integer', _INTEGER),
                                     ('integer', _RU_INTEGER), ('letter', _RU_LETTER), ('decimal', _PRECISION))
             if rule.search(task)}
    return next(iter(found)) if len(found) == 1 else None


def option_labels(task):
    labels = set(re.findall(r'(?m)^[(]?([A-ZА-ЯЁ])[.):]\s+', task))
    return labels if len(labels) >= 3 else set()


def _number_issues(task, text):
    if not re.fullmatch(r'[+-]?[0-9]+', text):
        return ['expected only an integer']
    bounds = set()
    for match in _INTEGER.finditer(task):
        if limit := _RANGE.match(task, match.end()):
            low, high = (int(x) for x in limit.groups() if x is not None)
            if low <= high:
                bounds.add((low, high))
    if len(bounds) == 1:
        low, high = bounds.pop()
        digits = text.lstrip('+-').lstrip('0') or '0'
        if len(digits) > 18 or not low <= int(digits) * (-1 if text.startswith('-') else 1) <= high:
            return [f'expected an integer from {low} to {high}']
    return []


_OPTION = re.compile(r'^(\([A-ZА-ЯЁ]\)|[A-ZА-ЯЁ][.):])[ \t]+(\S[^\n]{0,1023})$', re.M)
_FINAL_ONLY = re.compile(r'\b(?:give|provide|output|return|write|state|reply with) (?:just|only) '
                         r'(?:(?:the|your) )?(?:final )?(?:answer|choice|option)\b|'
                         r'\b(?:верни|напиши|укажи) только (?:итоговый )?ответ\b', re.I)
_OTHER_CHOICE = re.compile(r'\b(?:explain|explanation|reasoning|justify|rationale|full text|option text|'
                           r'(?:return|include|provide|give|write) (?:the )?(?:text|name|value)|'
                           r'list the|not the letter|all (?:that|correct)|multiple (?:choices|answers)|'
                           r'(?:select|choose) (?:two|three|several|[2-9])|concatenat\w*|'
                           r'поясн\w*|объясн\w*|обосну\w*|все (?:ответы|варианты)|текст ответа)\b', re.I)


def _option_echo(task, answer, kind):
    """Drop only a verbatim option echo with its own label in a contiguous, unique list."""
    if kind not in (None, 'letter') or len(answer) > 1032:
        return None
    if kind is None and not _FINAL_ONLY.search(task):
        return None
    rows = list(_OPTION.finditer(task))
    if not 3 <= len(rows) <= 33:
        return None
    labels = [m[1].strip('().:') for m in rows]
    if (len(set(labels)) != len(labels) or len({m[1].replace(c, '') for c, m in zip(labels, rows)}) != 1
            or any(task[a.end():b.start()].strip() for a, b in zip(rows, rows[1:]))):
        return None
    context = task[:rows[0].start()] + '\n' + task[rows[-1].end():]
    if _OTHER_CHOICE.search(context):
        return None
    if kind == 'letter' and re.fullmatch(r'\([A-ZА-ЯЁ]\)|[A-ZА-ЯЁ][.):]', answer):
        label = answer.strip('().:')
        return label if label in labels else None
    for m, label in zip(rows, labels):
        if m[0].strip() == answer:
            return m[1] if kind is None and m[1].startswith('(') else label
    return None


def unwrap(task, text):
    """Strip only an unambiguous presentation wrapper. Never choose among candidate answers."""
    kind = _format(task)
    if re.search(r'(?i)\b(?:markdown|code (?:block|fence)|backticks?|bold|latex)\b', task):
        return text
    inner = text.strip()
    if echo := _option_echo(task, inner, kind):
        return echo
    if not kind:
        return text
    fence = _FENCE.fullmatch(inner)
    if fence:
        inner = fence[1].strip()
    if kind == 'json':
        return inner if fence and _json(inner) else text
    if kind == 'letter':
        atom = r'[A-Za-zА-Яа-яЁё]'
    elif kind == 'decimal':
        atom = r'[+-]?[0-9]+(?:\.[0-9]+)?'
    else:
        atom = r'[+-]?[0-9]+'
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
    if kind == 'json':
        shapes = {m[1].lower() for match in _JSON.finditer(task) if (m := _JSON_SHAPE.match(task, match.end()))}
        if not _json(text):
            problems.append('response is not a single valid JSON value with unique keys')
        elif len(shapes) == 1:
            shape = shapes.pop()
            if not text.lstrip().startswith('[' if shape == 'array' else '{'):
                problems.append(f'expected JSON {shape} at the top level')
    if kind == 'integer':
        problems.extend(_number_issues(task, text.strip()))
    if kind == 'decimal':
        digits = {int(m[1]) for m in _PRECISION.finditer(task)}
        if len(digits) == 1:
            n = digits.pop()
            suffix = rf'\.[0-9]{{{n}}}' if n else ''
            if not re.fullmatch(r'[+-]?[0-9]+' + suffix, text.strip()):
                problems.append(f'expected a number with exactly {n} decimal places')
    if kind == 'letter':
        labels = option_labels(task)
        alphabet = '[A-Za-zА-Яа-яЁё]' if labels or _RU_LETTER.search(task) else '[A-Za-z]'
        if not re.fullmatch(alphabet, text.strip()) or labels and text.strip().upper() not in labels:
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
            rel, n = match['relation'].lower(), _number(match['number'])
            if pattern is _COUNT:
                if match['unit'].lower().startswith('placeholder') and not re.search(r'(?i)bracket|\[.+?\]', task):
                    continue
                label, count = _length(match['unit'].lower(), text)
            else:
                token = r'(?<!\w)' + re.escape(match['value']) + r'(?!\w)'
                label, count = 'keyword', len(re.findall(token, text, re.I))
            if not _REL[rel](count, n):
                problems.append(f'{label} count = {count}, requested {rel} {n}')
    folded = None
    for i, (letter, rel, n) in enumerate(_writing_rules(task)):
        if len(problems) >= 6 or i >= 16:
            break
        if letter is None:
            label, count = _length('word', text)
        else:
            if folded is None:
                folded = text.lower()
            label, count = 'letter', folded.count(letter)
        if not _REL[rel](count, n):
            problems.append(f'{label} count = {count}, requested {rel} {n}')
    return list(dict.fromkeys(problems))[:6]
