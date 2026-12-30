"""Check implications by propagating two opposite premises through explicit, signed rules.

Only a small language of categorical implications is supported. An absent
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
    'launch': ('launches', 'launching'), 'throw': ('throws', 'throwing'), 'roll': ('rolls', 'rolling'),
    'bounce': ('bounces', 'bouncing'), 'swing': ('swings', 'swinging'), 'slide': ('slides', 'sliding'),
    'lock': ('locks', 'locking'), 'unlock': ('unlocks', 'unlocking'), 'drop': ('drops', 'dropping'),
    'tilt': ('tilts', 'tilting'), 'crack': ('cracks', 'cracking'), 'collapse': ('collapses', 'collapsing'),
}
_VERBS = {form: base for base, forms in _FORMS.items() for form in (base, *forms)}
_PAST = {base + ('d' if base.endswith('e') else 'ed'): base for base in _FORMS
         if base not in ('hit', 'strike', 'spin', 'stop', 'fall', 'break', 'rise', 'ring', 'light', 'run',
                         'freeze', 'leave', 'throw', 'swing', 'slide', 'drop')}
_PAST.update(hit='hit', struck='strike', spun='spin', stopped='stop', fallen='fall', broken='break',
             risen='rise', rung='ring', lit='light', run='run', frozen='freeze', left='leave', thrown='throw',
             swung='swing', slid='slide', dropped='drop')
_EVENT = re.compile(r'(?P<subject>' + _ENTITY + r') (?P<aux>does not |do not |not to |to not |not |to |will not |will )?'
                    r'(?P<verb>' + '|'.join(_VERBS) + r')(?P<object> (?:' + _ENTITY + r'))?'
                    r'(?P<aim> (?:at|towards?) (?P<target>' + _ENTITY + r'))?')
_CONDITIONAL = re.compile(r'(?i:if) ([^,]{1,260})(?:, (?:then )?| then )([^,]{1,135})')
_PAST_RULE = re.compile(r'(?i:if) (' + _ENTITY + r') had (not )?([a-z]+)((?: [^,]{1,75})?), (?:then )?'
                        r'(' + _ENTITY + r') would (not )?have ([a-z]+)((?: [^,]{1,75})?)')
_IMPACT = re.compile(r'(.{1,360}), (hitting|striking|touching|pushing) it(?:,)? '
                     r'(?:leading to|causing) its ([a-z]+)')
_ANNOTATION = re.compile(r' \(([A-Z]{2,6})\)(?=,|$| (?:leading to|causing|then) )')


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
    if match['aim'] and (verb not in ('fire', 'launch', 'throw', 'roll') or not match['object']):
        raise ValueError('Unsupported target')
    name = (match['subject'] + ' ' + verb + (match['object'] or '') + (match['aim'] or '')).casefold()
    return Literal(name, 'not' not in aux)


def _rule(line):
    if not (match := _CONDITIONAL.fullmatch(line)):
        raise ValueError('Malformed rule')
    inputs = tuple(_literal(s) for s in match[1].split(' and '))
    if len(inputs) > 4 or len({x.name for x in inputs}) != len(inputs):
        raise ValueError('Repeated or excessive inputs')
    return inputs, _literal(match[2])


def _consequences(line):
    """Translate one sentence. Keep intermediate events inside their original branch."""
    if past := _PAST_RULE.fullmatch(line):
        def normalize(who, sign, verb, patient):
            if verb not in _PAST:
                raise ValueError('Unrecognized past participle')
            return _literal(who + ' ' + (sign or '') + _PAST[verb] + patient)
        yield (normalize(*past.groups()[:4]),), normalize(*past.groups()[4:])
    elif link := _IMPACT.fullmatch(line):
        inputs, initial = _rule(link[1])
        event = _EVENT.fullmatch(_CONDITIONAL.fullmatch(link[1])[2])
        outcome = _VERBS.get(link[3])
        if (not event or not initial.positive or not event['target'] or not event['target'].startswith('the ')
                or not outcome or link[3] != _FORMS[outcome][1]):
            raise ValueError('Unknown impact target or result')
        contact = _literal(f"{event['subject']} {link[2]} {event['target']}")
        result = _literal(event['target']+' '+link[3])
        yield inputs, initial
        yield (*inputs, initial), contact
        yield (*inputs, contact), result
    elif direct := re.fullmatch(r'(.{1,110}?) (?:causes|leads to) (.{1,110})', line):
        yield (_literal(direct[1]),), _literal(direct[2])
    elif stop := re.fullmatch(r'(.{1,110}?) prevents (' + _ENTITY + r') from (.{1,90})', line):
        end = _literal(stop[2]+' '+stop[3])
        if not end.positive or stop[3].split()[0] not in {f[1] for f in _FORMS.values()}:
            raise ValueError('Unclear prevented action')
        yield (_literal(stop[1]),), end.opposite()
    else:
        yield _rule(line)


def _scenario(clauses, query):
    rules, sources, observations = [], [], set()
    labels = set()
    for i, raw in enumerate(clauses, 1):
        checkpoint()
        for label in _ANNOTATION.findall(raw):
            if label in labels:
                raise ValueError('Duplicate annotation')
            labels.add(label)
        line = _ANNOTATION.sub('', raw)
        # A stated fact does not establish a conditional dependency. It can
        # invalidate a proposed reading but cannot be used to prove one.
        if (event := _EVENT.fullmatch(line)) and event['aux'] in (None, 'does not ', 'do not '):
            if event['aux'] is None and event['verb'] != _FORMS[_VERBS[event['verb']]][0]:
                raise ValueError('Expected a finite verb')
            fact = _literal(line)
            if fact.opposite() in observations:
                raise ValueError('Conflicting observations')
            observations.add(fact)
            continue
        for rule in _consequences(line):
            rules.append(rule)
            sources.append(i)
    if labels:
        # Labels are optional annotations, never an undeclared second
        # vocabulary for later clauses or the question itself.
        plain = '. '.join(_ANNOTATION.sub('', line) for line in clauses)+'. '+query
        if re.search(r'\b(?:'+'|'.join(sorted(labels))+r')\b', plain):
            raise ValueError('Ambiguous alias reference')
    return rules, sources, observations


def _trace(rules, cause, effect, observations=()):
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
    if any(fact.opposite() in facts for fact in observations):
        raise ValueError('A stated event contradicts this scenario')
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
        rules, sources, observations = _scenario(clauses, query)
        observed = _trace(rules, cause, effect, observations)
        counter = _trace(rules, cause.opposite(), effect)
    except ValueError:
        return None
    if not (observed or counter):
        return None
    necessary = match[2].casefold() == 'necessary'
    branch, target = (counter, effect.opposite()) if necessary else (observed, effect)
    details = dict(test=match[2].casefold(), outcome=str(effect), rule_count=len(rules))
    if observations or len(clauses) != len(rules):
        details.update(source_sentences=sources, observations=len(observations))
    if observed:
        details['with'] = observed
    if counter:
        details['without'] = counter
    verdict = None if not branch else 'Yes' if branch['result'] == str(target) else 'No'
    return Calculation('explicit conditional implications', details, verdict)
