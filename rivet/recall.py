"""A second reading for short facts when the user explicitly prefers abstention."""

import re
import unicodedata


# Hide quotations when inferring a user preference. Preserve the original string
# separately so that a requested fallback survives casing, punctuation and apostrophes.
QUOTED = re.compile(r'''"([^"\r\n]*)"|“([^”\r\n]*)”|«([^»\r\n]*)»|\x60([^\x60\r\n]*)\x60|'''
                     r'''(?<!\w)'((?:[^'\r\n]|'(?=\w))*)'(?!\w)|‘([^’\r\n]*)’''')
_SIGNALS = re.compile(r"\b(?:do not know|don't know|(?:if|when) (?:you(?: are|'re) )?(?:unsure|uncertain|not sure)|"
                      r"abstain|не уверен(?:а|ы)?|не зна(?:ешь|ете)|нет уверенности|сомнева(?:ешься|етесь))\b", re.I)
_PREFERENCE = re.compile(r"\b(?:do not guess|don't guess|never guess|no guesses|"
                         r"(?:better|prefer|rather)[^.!?]{0,100}\b(?:wrong|incorrect|than guess\w*)|"
                         r"не (?:угадывай|гадай)(?:те)?|лучше[^.!?]{0,80}(?:ошиб\w*|угад\w*|неверн\w*))\b", re.I)
_SAY = (r'(?:say|write|print|output|respond(?: with)?|reply(?: with)?|return|answer(?: with)?|'
        r'(?:скажи|ответь|напиши|верни|укажи|выведи)(?:те)?)')
_LITERAL = re.compile(r'\b' + _SAY + r'\s+(?:(?:exactly|only|только|ровно)\s+){0,2}(\x01)')
_SKIP = re.compile(r"\b(?:(?:do not|don't|never|cannot|must not) (?:abstain|say|write|answer|return|reply|respond)|"
                   r"(?:must|always|please|or|should|to) guess|take a guess|best guess|leave (?:it )?blank|"
                   r"не (?:отказывай\w*|говори\w*|пиши\w*|отвечай\w*)|(?:лучше|обязательно) угадай\w*|"
                   r"несмотря на сомнения|оставь\w* (?:поле )?пуст\w*)\b")
_OTHER_FORMAT = re.compile(r'\b(?:' + _SAY + r'|use|explain|specify|skip|omit|оставь\w*|объясни\w*|пропусти\w*)\b')
_UNKNOWN = re.compile(r"(?:i (?:do not|don't|don’t) (?:know|have enough information)|i(?:'m| am) (?:not sure|unsure)|"
                      r"unknown|unsure|not enough information|(?:я )?не знаю|(?:я )?не уверен[а]?|"
                      r"недостаточно (?:информации|данных))[.!]?", re.I)


def _visible(task):
    literals = []

    def hide(match):
        literals.append(next(part for part in match.groups() if part is not None))
        return '\x01'

    masked = QUOTED.sub(hide, task).replace('’', "'").lower()
    return ' '.join(masked.split()), literals


def allowed(task):
    return len(task) <= 8000 and bool(_SIGNALS.search(_visible(task)[0]))


def fallback(task, candidate):
    """Return an authorized uncertainty phrase or leave this as a single answer."""
    if (len(task) > 8000 or '\x01' in task or len(candidate) > 180 or '\n' in candidate
            or not candidate.strip() or _UNKNOWN.fullmatch(candidate.strip())):
        return None
    visible, values = _visible(task)
    if not _SIGNALS.search(visible) or _SKIP.search(visible):
        return None
    if re.search(r'''["“”«»\x60]|(?<!\w)'(?!s\b)''', visible):
        return None  # Unbalanced or unsupported quotation.
    literals = set()
    for sentence in re.finditer(r'[^.!?;]+', visible):
        clause = sentence[0]
        if not _SIGNALS.search(clause):
            continue
        matches = list(_LITERAL.finditer(clause))
        if not matches:
            # Don't invent a different format for e.g. "if unsure, reply null".
            # In a preference such as "better to admit it than give a wrong
            # answer", answer is a noun. Keep real output instructions visible.
            direction = re.sub(r'\b(?:(?:the|wrong|incorrect) answer|to answer|say so|say this)\b', '', clause)
            if _OTHER_FORMAT.search(direction):
                return None
            continue
        if len(matches) != 1 or re.search(r'\x01\s*(?:,|or\b|или\b)\s*\x01', clause):
            return None
        match = matches[0]
        before, after = clause[:match.start()], clause[match.end():]
        if not (_SIGNALS.search(before) or re.match(r'^\s*,?\s*(?:if|when|если)\b', after)):
            return None
        if re.search(r'\b(?:or|and|или|и)\b', after) or _OTHER_FORMAT.search(after):
            return None
        # Find this quotation by its ordinal even when the same sentence occurs twice.
        ordinal = visible.count('\x01', 0, sentence.start() + match.start(1))
        literals.add(values[ordinal])
    if literals:
        if len(literals) != 1:
            return None
        value = literals.pop()
        if not 1 <= len(value) <= 60 or not value.strip() or same(value, candidate):
            return None
        return value
    if not _PREFERENCE.search(visible):
        return None
    if re.search(r'\b(?:не уверен\w*|не зна\w+|нет уверенности|не угадывай\w*|не гадай\w*)\b', visible):
        return 'Не знаю.'
    return "I don't know."


def same(first, second):
    """Never erase digits, units, case, accents, signs or punctuation in a factual identifier."""
    def normal(text):
        return ' '.join(unicodedata.normalize('NFC', text).split())
    return normal(first) == normal(second)
