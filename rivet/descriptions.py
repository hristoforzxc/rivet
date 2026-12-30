"""Controlled English descriptions for attributes from an explicit table vocabulary."""

import re


_MONTHS = 'january february march april may june july august september october november december'.split()
_NATIONALITIES = {'brit': 'british', 'swede': 'swedish', 'dane': 'danish', 'finn': 'finnish',
                  'frenchman': 'french', 'spaniard': 'spanish', 'pole': 'polish', 'dutchman': 'dutch'}


def _plural(word):
    if word.endswith(('s', 'x', 'z', 'sh', 'ch')):
        return word + 'es'
    if word.endswith('y') and len(word) >= 2 and word[-2] not in 'aeiou':
        return word[:-1] + 'ies'
    return word + 's'


def _specific(heading, v):
    """Return phrases appropriate to this role, keeping identical names in separate columns."""
    person = 'the person '
    who = person + 'who '
    if re.search(r'\b(?:child|children)\b', heading):
        for parent in ('mother', 'father', 'parent'):
            yield who + 'is the ' + parent + ' of ' + v
            yield 'the ' + parent + ' of ' + v
        yield person + 'whose child is named ' + v
        yield "the person's child is named " + v
        return
    if 'mother' in heading or 'father' in heading:
        parent = 'mother' if 'mother' in heading else 'father'
        yield person + 'whose ' + parent + "'s name is " + v
        yield person + 'whose ' + parent + ' is ' + v
        return
    if 'name' in heading:
        yield person + 'named ' + v
        return
    if 'hair' in heading:
        yield person + 'with ' + v + ' hair'
        yield who + 'has ' + v + ' hair'
        yield 'the ' + v + ' haired person'
        return
    if 'height' in heading:
        yield who + 'is ' + v
        yield 'the ' + v + ' person'
        yield who + 'has an ' + v + ' height'
        return
    if 'birthday' in heading or 'month' in heading:
        months = {v} | {m for m in _MONTHS if v in (m[:3], m[:4])}
        for m in months:
            yield person + 'whose birthday is in ' + m
            yield person + 'born in ' + m
            yield who + 'was born in ' + m
        return
    if 'nationalit' in heading or 'citizenship' in heading:
        yield 'the ' + v
        for name in (v, _NATIONALITIES.get(v, v)):
            yield 'the ' + name + ' person'
            yield who + 'is ' + name
        return
    if 'education' in heading or 'degree' in heading:
        for article in ('a ', 'an '):
            for suffix in ('', ' diploma', ' degree', "'s degree"):
                yield person + 'with ' + article + v + suffix
        return
    if 'occupation' in heading or 'profession' in heading or 'job' in heading:
        yield 'the ' + v
        for article in ('a ', 'an '):
            yield who + 'is ' + article + v
            yield who + 'works as ' + article + v
        return
    if 'house' in heading or 'architecture' in heading:
        for subject in ('in', 'living in', 'residing in', 'who lives in'):
            for home in ('house', 'style home', 'style house', 'style villa'):
                yield person + subject + ' a ' + v + ' ' + home
        return
    if 'smoothie' in heading:
        yield 'the ' + v + ' smoothie lover'
        for verb in ('drinks', 'likes', 'loves'):
            yield who + verb + ' ' + v + ' smoothies'
        return
    if 'music' in heading or 'book' in heading:
        suffix = ' music' if 'music' in heading else ' books'
        yield who + 'loves ' + v + suffix
        yield who + 'likes ' + v + suffix
        yield who + ('listens to ' if 'music' in heading else 'reads ') + v + suffix
        return
    if 'flower' in heading:
        for name in {v, v.removesuffix('s')}:
            for item in ('a bouquet of @', 'the bouquet of @', 'the boquet of @', 'the vase of @',
                         'the @ bouquet', 'a @ arrangement'):
                yield who + 'loves ' + item.replace('@', name)
        if v.endswith('ies'):
            yield who + 'loves the ' + v[:-3] + 'y bouquet'
        return
    if 'cigar' in heading or 'tobacco' in heading:
        yield 'the ' + v + ' smoker'
        yield person + 'partial to ' + v
        yield who + 'smokes ' + v
        yield who + 'smokes many unique ' + v
        return
    if 'vacation' in heading or 'holiday' in heading:
        for activity in ('enjoys @ retreats', 'enjoys @ trips', 'goes on @ tours', 'loves @ vacations',
                         'prefers @ breaks', 'likes going on ' + _plural(v)):
            yield who + activity.replace('@', v)
        return
    if 'car model' in heading or 'phone' in heading:
        for verb in ('uses', 'owns', 'drives', 'has'):
            for article in ('a ', 'an ', 'the '):
                yield who + verb + ' ' + article + v
        return
    if 'animal' in heading:
        for suffix in ('keeper', 'lover', 'owner', 'enthusiast'):
            yield 'the ' + v + ' ' + suffix
        yield who + 'keeps ' + _plural(v)
        return
    if 'pet' in heading:
        for verb in ('has a', 'owns a', 'keeps a pet', 'has a pet'):
            yield who + verb + ' ' + v
        yield person + 'with a pet ' + v
        yield person + 'with an aquarium of ' + v
        return
    if 'color' in heading or 'colour' in heading:
        yield person + 'whose favorite color is ' + v
        yield person + 'whose favourite colour is ' + v
    if 'hobb' in heading:
        if v.endswith('ing'):
            yield who + v[:-3] + 's as a hobby'
        yield 'the ' + v + ' enthusiast'
        yield 'the ' + v + ' hobbyist'
    if 'lunch' in heading or 'food' in heading:
        yield who + 'loves eating ' + v
        yield who + 'loves the ' + v
        yield who + 'loves the ' + v + ' eater'
        yield who + 'is a ' + v + ' lover'
        yield who + 'eats ' + v
    if 'drink' in heading:
        yield 'the ' + v + ' drinker'
        yield 'the one who only drinks ' + v
        yield who + 'drinks ' + v
    for verb in ('enjoys', 'loves', 'likes', 'prefers'):
        yield who + verb + ' ' + v
    yield 'the ' + v + ' lover'


def descriptions(heading, value):
    if not re.search(r'\b(?:child|children|mother|father)\b', heading):
        yield value
    if len(heading.split()) <= 3:
        yield 'the ' + value + ' ' + heading
        yield heading + ' ' + value
        yield 'the person with ' + heading + ' ' + value
    yield from _specific(heading, value)
