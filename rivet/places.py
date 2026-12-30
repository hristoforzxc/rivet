"""Optional geographic evidence for an otherwise underdetermined closed question."""

import re
import unicodedata


SOURCE = 'Natural Earth v5.1.2 (populated places 10m, countries 50m)'
_ANCHOR = re.compile(r'\b(?:based only on|only (?:from|on|use|the (?:given|stated|supplied|following|listed) facts)|'
                     r'use (?:only|just)|solely|self[- ]contained|closed[- ]world|'
                     r'exclusively|limit yourself to|strictly (?:from|to|based on)|opaque symbols?|'
                     r'(?:facts|text|question|prompt|premises|statements|passage|context|information) alone|'
                     r'(?:external|outside|general|real[- ]world|background|prior|world) '
                     r'(?:knowledge|sources?|information|data|facts|context|references?)|'
                     r'только (?:из|согласно|по|факты|данные|условие|сведения|на основе)|'
                     r'(?:внешн|сторонн|справочн)\w* (?:знани|источник|сведени|данн|факт|информаци)\w*|'
                     r'(?:no|without|ignore|exclude|avoid|forbid|not use) (?:any )?(?:external|outside|real|world|prior)|'
                     r'fictional|imaginary|hypothetical|alternate|alternative history|hypothesize|suppose|assume|'
                     r'counterfactual|pretend|made[- ]up|formerly|historical|as of|today|in (?:1|2)\d{3})\b', re.I)
_NAME = r"[\w'’.-]+(?: [\w'’.-]+){0,7}"
_CAPITAL = re.compile(r'The capital of (?:the )?(' + _NAME + r') is (' + _NAME + r')\.', re.I)
_LOCATION = re.compile('be currently in (?:the )?(' + _NAME + ')')


def permitted(text):
    """Do not silently add a reference frame to a self-contained or fictional world."""
    return not _ANCHOR.search(' '.join(text.split()))


def _normal(value):
    return unicodedata.normalize('NFC', value.casefold())


def capital(statement):
    """Reject an unknown spelling, a contested seat, or a city outside the named country."""
    match = _CAPITAL.fullmatch(statement)
    if not match:
        return None
    from .place_data import CITIES, COUNTRIES
    country = COUNTRIES.get(_normal(match[1]))
    city = CITIES.get(_normal(match[2]))
    if country and city and country == city[0]:
        return city[1]
    return None


def location(observations, goal):
    """Match simultaneous positions against a single unambiguous country or continent."""
    target = _LOCATION.fullmatch(goal)
    if not target or len(observations) != 1:
        return None
    current = _LOCATION.fullmatch(observations[0])
    if not current:
        return None
    from .place_data import CITIES, CONTINENTS, COUNTRIES
    place, area = _normal(current[1]), _normal(target[1])
    origin = COUNTRIES.get(place) or CITIES.get(place, (None,))[0]
    if not origin:
        return None
    if area in COUNTRIES:
        return origin == COUNTRIES[area]
    if area in CONTINENTS.values() and origin in CONTINENTS:
        return CONTINENTS[origin] == area
    return None
