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
                     'soda', 'water', 'drinking water', 'mineral water', 'hot chocolate', 'smoothie'))
_USAGES = (
    (r'(?:a device|something) to (?:connect to|access|browse) the internet',
     ('smartphone', 'tablet computer', 'laptop', 'laptop computer', 'notebook computer')),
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
)
_USE = [(re.compile(pattern), frozenset(words)) for pattern, words in _USAGES]
_ITEM = re.compile(r'have (?:an? |some )?([a-z -]{2,48})')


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
    for fact in observations:
        if fact.positive and (item := _ITEM.fullmatch(fact.predicate)) and item[1] in tools:
            # Reject modifications, loss and conflicting details rather than
            # attempting to recover the temporal order of several observations.
            noun = item[1].split()[-1]
            if not any(noun in x.predicate.split() for x in (*observations, *changes) if x != fact):
                return True, _ORDINARY
    return None


def _reading(observations, changes, target):
    if target.startswith('be currently in '):
        related = [f for f in observations if f.predicate.startswith('be currently in ')]
        if (not any(f.predicate.startswith('be currently in ') for f in changes)
                and all(f.positive for f in related)):
            value = places.location([f.predicate for f in related], target)
            if value is not None:
                return value, places.SOURCE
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
            determined[item] = _reading(observed, changes, item.predicate)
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
