"""Optional, disclosed readings of real-world premises in a conditional proof."""

import re

from . import places
from .calculation import checkpoint
from .quantities import category


# A capability may follow from having an item. It does not imply that the
# person used it, can carry an arbitrary load or has a particular item in return.
_ORDINARY = 'ordinary use of intact, available objects in their usual conditions'
_CARRIERS = frozenset(('bag', 'basket', 'backpack', 'rucksack', 'tote', 'tote bag', 'shopping bag',
                       'shopping basket', 'grocery bag', 'satchel', 'suitcase', 'knapsack'))
_SMALL = frozenset('fruits fruit books book pencils pencil pens pen notebooks notebook vegetables vegetable'.split())
_DRINKS = frozenset(('tea', 'coffee', 'milk', 'lemonade', 'juice', 'apple juice', 'orange juice',
                     'soda', 'water', 'drinking water', 'mineral water', 'hot chocolate', 'smoothie',
                     'cappuccino', 'latte', 'espresso', 'iced tea', 'iced coffee', 'milkshake'))
_NETWORK = re.compile(r'(?:a device|something) to (?:connect to|access|browse) the internet')
_USAGES = (
    (_NETWORK, ('smartphone', 'tablet computer', 'laptop', 'laptop computer', 'notebook computer')),
    (r'(?:a tool|an instrument|something) to write(?: with)?',
     ('pencil', 'pen', 'crayon', 'fountain pen', 'ballpoint pen', 'marker', 'felt-tip pen')),
    (r'(?:a tool|something) to cut paper(?: with)?', ('pair of scissors', 'paper cutter', 'scissors')),
    (r'(?:a tool|something) to tighten (?:a screw|screws)', ('screwdriver',)),
    (r'(?:a tool|something) to (?:drive|hammer) (?:a nail|nails)', ('hammer', 'claw hammer')),
    (r'(?:something|a light) to (?:illuminate|light up) (?:a|the) (?:dark )?(?:room|path)',
     ('flashlight', 'lantern', 'headlamp')),
    (r'something to keep (?:dry in the rain|the rain off)', ('umbrella', 'raincoat', 'rain poncho')),
    (r'something to (?:tell|check) the time', ('clock', 'watch', 'wristwatch', 'alarm clock')),
    (r'(?:a device|something) to take (?:pictures|photos|photographs)', ('camera', 'digital camera')),
    (r'something to drink', _DRINKS),
    (r'(?:something|a place) to sit(?: on)?', ('chair', 'armchair', 'couch', 'sofa', 'stool', 'bench')),
)
_USE = [(re.compile(pattern), frozenset(words)) for pattern, words in _USAGES]
_ITEM = re.compile(r'have (?:an? |some )?([a-z -]{2,48})')
_PHONES = frozenset(('mobile phone', 'cell phone', 'cellphone'))
_NETWORK_INFO = re.compile(r'\b(?:phones?|cellphones?|networks?|data|internet|offline|service|access|wi-?fi|signal|'
                           r'disabled|broken|disconnected|obsolete|damaged)\b')
_LOST = re.compile(r'have ((?:his|her|their) (keys?|wallet|purse|watch|passport|phone|backpack|glasses|ticket))')
_RETURN = re.compile(r'\b(?:it|them|another|replacements?|spares?|again|return(?:ed)?|recover(?:ed)?|found|retrieve[sd]?)\b')
_PAY = re.compile(r'(?:got|have) a (well-paid|high-paying|low-paying) job')
_JOB_INFO = re.compile(r'\b(?:jobs?|pa(?:y|id)|wages?|salary|employment|fired|quit|resigned|income|earns?|earned|'
                       r'commission|laid off|unemployed|contract|raises?|pension|retired|position)\b')
_PRIMARY = re.compile(r'have an? ([a-z]{2,24}) with a primary colou?r')
_SPECTRUM = re.compile(r'have an? ([a-z]{2,24}) whose colou?r is one of the rainbow colou?rs')
_RAINBOW = frozenset('red orange yellow green blue indigo violet'.split())
_MODEL = re.compile(r'\b(?:rgb|ryb|cmyk?|additive|subtractive|print(?:er|ing)?|light|pigments?|paints?|'
                    r'primaries|colou?r (?:theory|wheel|system|model|space))\b')


def _tools(purpose):
    if m := re.fullmatch(r'(?:a container|something) to carry ([a-z -]{1,75})', purpose):
        goods = m[1].split(' and ')
        if len(goods) <= 3 and all(x in _SMALL or (' ' not in x and category(x) == 'fruits') for x in goods):
            return _CARRIERS
        return None
    return next((words for pattern, words in _USE if pattern.fullmatch(purpose)), None)


def _capable(observations, changes, target):
    if not target.startswith('have ') or not (tools := _tools(target[5:])):
        return None
    network = _NETWORK.fullmatch(target[5:])
    for fact in observations:
        if not fact.positive or not (item := _ITEM.fullmatch(fact.predicate)):
            continue
        if network and any(_NETWORK_INFO.search(x.predicate) for x in (*observations, *changes) if x != fact):
            continue
        if network and item[1] in _PHONES:
            return True, 'a current internet-capable mobile phone with network access'
        if item[1] in tools:
            # Reject modifications, loss and conflicting details rather than
            # attempting to recover the temporal order of several observations.
            noun = item[1].split()[-1]
            if not any(noun in x.predicate.split() for x in (*observations, *changes) if x != fact):
                return True, _ORDINARY
    return None


def _single(observations, changes, subject):
    """Use one unqualified observation. A second mention can change its interpretation."""
    if any(subject.search(f.predicate) for f in changes):
        return None
    relevant = [f for f in observations if subject.search(f.predicate)]
    if len(relevant) == 1 and relevant[0].positive:
        return relevant[0].predicate


def _color(observations, changes, noun, *, primary):
    # Display and concealment affect visibility, not the color of the object.
    # Admit only a possessive with an optional, unambiguous recipient.
    visibility = re.compile(r'(?:display|show|hide) (?:his|her|their|its) ' + noun +
                            r's?(?: (?:from|to) (?:the )?[a-z-]+)?')
    possible = [x for x in changes if not visibility.fullmatch(x.predicate)]
    seen = _single(observations, possible, re.compile(r'\b' + noun + r's?\b'))
    if not seen or not (m := re.fullmatch(r'have an? ' + noun + r' that is ([a-z]+) in colou?r', seen)):
        return None
    # Only the intersection of the conventional RGB and RYB readings.
    if primary:
        if m[1] in ('red', 'blue', 'white', 'black'):
            return m[1] in ('red', 'blue'), 'one described item, ordinary RGB or RYB primary colors'
    elif m[1] in _RAINBOW or m[1] in ('black', 'white'):
        return m[1] in _RAINBOW, 'one described item, conventional seven rainbow colors'
    return None
    return None


def _reading(observations, changes, item, text):
    target = item.predicate
    if target.startswith('be currently in '):
        related = [f for f in observations if f.predicate.startswith('be currently in ')]
        if (not any(f.predicate.startswith('be currently in ') for f in changes)
                and all(f.positive for f in related)):
            value = places.location([f.predicate for f in related], target)
            if value is not None:
                return value, places.SOURCE
        return None
    if lost := _LOST.fullmatch(target):
        if any(_RETURN.search(f.predicate) for f in (*observations, *changes)):
            return None
        seen = _single(observations, changes, re.compile(r'\b' + lost[2].removesuffix('s') + r'(?:es|s)?\b'))
        if seen == 'lost ' + lost[1]:
            return False, 'loss of a personal item still holds, with no recovery or replacement'
        if seen == 'be holding ' + lost[1]:
            return True, 'holding a personal item indicates current possession'
        return None
    if item.positive and target in ('have a high salary', 'have a low salary'):
        seen = _single(observations, changes, _JOB_INFO)
        if seen and (pay := _PAY.fullmatch(seen)) and (pay[1] == 'low-paying') == ('low' in target):
            return True, 'the job is current and pay describes the regular salary'
        return None
    # The color of one item cannot prove the absence of other items.
    if item.positive and (color := _PRIMARY.fullmatch(target) or _SPECTRUM.fullmatch(target)) and not _MODEL.search(text):
        return _color(observations, changes, color[1], primary=color.re is _PRIMARY)
        return None
    return _capable(observations, changes, target)


def prediction(tree, source, text):
    """Reduce a decision tree only if every remaining path gives the same answer."""
    if not places.permitted(text):
        return None
    facts, rules = source[:2]
    determined = {}
    assumptions = set()

    def evaluate(node):
        checkpoint()
        if isinstance(node, str):
            return node
        item, yes, no = node
        if item not in determined:
            observed = [f for f in facts if f.subject == item.subject]
            changes = [r.conclusion for r in rules if r.conclusion.subject in ('*', item.subject)]
            determined[item] = _reading(observed, changes, item, text)
        if determined[item] is not None:
            value, assumption = determined[item]
            assumptions.add(assumption)
            return evaluate(yes if value == item.positive else no)
        first = evaluate(yes)
        return first if first is not None and first == evaluate(no) else None

    verdict = evaluate(tree)
    if verdict and assumptions:
        return dict(assumption=' + '.join(sorted(assumptions)), inductive_prediction=verdict)
    return None
