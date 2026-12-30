"""Check implications by propagating two opposite premises through explicit, signed rules.

Only a small language of unconditional implications is supported. An absent
proof remains unknown. In particular, these rules do not infer a poll result
or turn the lack of evidence into a negative fact.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

from .calculation import Calculation, checkpoint


_QUERY = re.compile(r'Is (.{1,100}?) (?:a |the )?(necessary|sufficient) (?:condition|cause) '
                    r'(?:for|of) (.{1,100}?)\?', re.I)
_END = re.compile(r'(?:Reply based on the answer a logician would give\.\s*)?'
                  r'(?:(?:give|provide|return|write|reply with) only (?:the )?(?:final )?answer'
                  r'(?: in the requested format)?|(?:reply|answer) (?:only )?(?:with )?yes or no)?\.?', re.I)
_NOUN = r'(?!(?:do|does|will|not|to|and|is|are|if|no)\b)[a-z]{2,22}'
_ENTITY = r'(?:[A-Z][a-z]{1,24}|(?:[Tt]he |[Aa]n? )' + _NOUN + r'(?: ' + _NOUN + r'){0,2})'
_BARE = re.compile(r'(?:(?:not )?[A-Z][A-Za-z0-9_]{0,28}|[A-Z][A-Za-z0-9_]{0,28} is (?:true|false))')
_RESERVED = re.compile(r'\b(?:always|sometimes|possibly|maybe|usually|might|may|probably|can|could|'
                       r'must|would|otherwise|unless|except|or|then|either|neither|never|only|because|'
                       r'when|while|until|before|after|already|later|earlier|again|also|still|yet|soon)\b', re.I)

# Admit complete word forms for a fixed set of verbs. Stripping arbitrary endings
# would merge different verbs and lose subject/object information.
_FORMS = {
    'press': ('presses', 'pressing'), 'push': ('pushes', 'pushing'), 'pull': ('pulls', 'pulling'),
    'hit': ('hits', 'hitting'), 'strike': ('strikes', 'striking'), 'start': ('starts', 'starting'),
    'spin': ('spins', 'spinning'), 'stop': ('stops', 'stopping'), 'turn': ('turns', 'turning'),
    'fail': ('fails', 'failing'), 'fall': ('falls', 'falling'), 'break': ('breaks', 'breaking'),
    'shatter': ('shatters', 'shattering'), 'rise': ('rises', 'rising'), 'open': ('opens', 'opening'),
    'close': ('closes', 'closing'), 'ring': ('rings', 'ringing'), 'move': ('moves', 'moving'),
    'trigger': ('triggers', 'triggering'), 'activate': ('activates', 'activating'),
    'fire': ('fires', 'firing'), 'heat': ('heats', 'heating'), 'light': ('lights', 'lighting'),
    'overflow': ('overflows', 'overflowing'), 'cool': ('cools', 'cooling'), 'sound': ('sounds', 'sounding'),
    'run': ('runs', 'running'), 'freeze': ('freezes', 'freezing'), 'melt': ('melts', 'melting'),
    'rain': ('rains', 'raining'), 'flash': ('flashes', 'flashing'), 'touch': ('touches', 'touching'),
    'enter': ('enters', 'entering'), 'leave': ('leaves', 'leaving'), 'pass': ('passes', 'passing'),
}
_VERBS = {form: base for base, forms in _FORMS.items() for form in (base, *forms)}
_EVENT = re.compile(r'(?P<subject>' + _ENTITY + r') (?P<aux>does not |do not |not to |to not |not |to |will not |will )?'
                    r'(?P<verb>' + '|'.join(_VERBS) + r')(?P<object> (?:' + _ENTITY + r'))?')


@dataclass(frozen=True)
class Literal:
    name: str
    positive: bool = True

    def opposite(self):
        return Literal(self.name, not self.positive)

    def __str__(self):
        return ('' if self.positive else 'not ') + self.name


def _literal(raw):
    if _RESERVED.search(raw):
        raise ValueError('Not a categorical assertion')
    if _BARE.fullmatch(raw):
        name = raw.removeprefix('not ').split()[0]
        if name.casefold() in {'yes', 'no', 'true', 'false', 'and', 'not', 'the', 'if', 'nothing', 'none'}:
            raise ValueError('Ambiguous event label')
        return Literal(name, not raw.startswith('not ') and not raw.endswith(' is false'))
    match = _EVENT.fullmatch(raw)
    if not match:
        raise ValueError('Unsupported event')
    aux = match['aux'] or ''
    verb = _VERBS[match['verb']]
    if aux and aux != 'not ' and match['verb'] != verb:
        raise ValueError('Inconsistent verb')
    name = match['subject'].casefold() + ' ' + verb + (match['object'] or '').casefold()
    return Literal(name, 'not' not in aux)


def _rule(line):
    if not (match := re.fullmatch(r'(?i:if) ([^,]{1,260})(?:, (?:then )?| then )([^,]{1,100})', line)):
        raise ValueError('Malformed rule')
    inputs = tuple(_literal(s) for s in match[1].split(' and '))
    if len(inputs) > 4 or len({x.name for x in inputs}) != len(inputs):
        raise ValueError('Repeated or excessive inputs')
    return inputs, _literal(match[2])


def _trace(rules, cause, effect):
    """Retain the first acyclic derivation of each fact, checking every competing rule."""
    facts = {cause: ()}
    while True:
        checkpoint()
        count = len(facts)
        for number, (inputs, result) in enumerate(rules, 1):
            if result in facts or not all(x in facts for x in inputs):
                continue
            if result.opposite() in facts:
                raise ValueError('Inconsistent consequences')
            ordered = dict.fromkeys(i for x in inputs for i in facts[x])
            facts[result] = (*ordered, number)
        if count == len(facts):
            break
    for conclusion in (effect, effect.opposite()):
        if conclusion in facts:
            return dict(premise=str(cause), result=str(conclusion), steps=list(facts[conclusion]))
    return None


def infer(text):
    if not 12 < len(text) <= 6400 or text.count('?') != 1 or not re.search(
            r' (?:necessary|sufficient) (?:condition|cause) ', text, re.I):
        return None
    source = ' '.join(text.split()).removeprefix('Question: ')
    head, sep, tail = source.rpartition('. Is ')
    query = 'Is ' + tail
    if not sep or not (match := _QUERY.match(query)) or not _END.fullmatch(query[match.end():].strip()):
        return None
    clauses = head.removeprefix('Rules: ').split('. ')
    if not 1 <= len(clauses) <= 48:
        return None
    try:
        cause, effect = _literal(match[1]), _literal(match[3])
        if cause.name == effect.name:
            return None
        rules = [_rule(line) for line in clauses]
        observed = _trace(rules, cause, effect)
        counter = _trace(rules, cause.opposite(), effect)
    except ValueError:
        return None
    if not (observed or counter):
        return None
    necessary = match[2].casefold() == 'necessary'
    branch, target = (counter, effect.opposite()) if necessary else (observed, effect)
    details = dict(test=match[2].casefold(), outcome=str(effect), rule_count=len(rules))
    if observed:
        details['with'] = observed
    if counter:
        details['without'] = counter
    verdict = None if not branch else 'Yes' if branch['result'] == str(target) else 'No'
    return Calculation('explicit conditional implications', details, verdict)
