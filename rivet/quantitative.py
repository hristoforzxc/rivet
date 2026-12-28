"""Choose short verification instructions from the question's structure."""

from dataclasses import dataclass
import re

from . import constraints
from .recall import QUOTED


@dataclass(frozen=True)
class Check:
    advice: str
    compute: str = ''
    review: str = ''


_GEOMETRY = re.compile(r'\b(?:circle|triangle|polygon|tangent|inscribed|circumscribed|radius|'
                       r'perpendicular|midpoint|parallel lines|diameter|area of|angle|'
                       r'треугольник\w*|окружност\w*|площади|касательн\w*)\b|\\(?:angle|triangle)\b', re.I)
_COUNT = re.compile(r'\b(?:probability|equally likely|chosen at random|number of (?:ways|possible|distinct)|'
                    r'permutations?|subsets?|combinations?|arrangements?|expected value|'
                    r'вероятност\w*|случайно|способ\w*|перестанов\w*|подмножеств\w*)\b', re.I)
_DISCRETE = re.compile(r'\b(?:divisible|divisors?|integer solutions?|remainder|congruent modulo|'
                       r'positive integers?|greatest common|least common|prime factor\w*|'
                       r'делится|остаток|делител\w*|целочисленн\w*)\b|\\(?:p?mod|gcd)\b', re.I)
_ALGEBRA = re.compile(r'\b(?:polynomial|roots?|real solutions?|sequence|geometric progression|'
                      r'кор(?:ень|ни|ней) уравнения|многочлен\w*)\b|\\(?:frac|sqrt|sum|prod|log)\b', re.I)
_QUANTITY = re.compile(r'\b(?:difference|sum|average|ratio|median|percentage|how many|more than|less than|'
                       r'increase|decrease|higher|lower|increase[ds]? by|decrease[ds]? by|greater than|'
                       r'разниц\w*|средн\w*|сумм\w*|отношени\w*|сколько|процент\w*)\b', re.I)
_PANELS = re.compile(r'\b(?:panels?|subplots?|legends?|series|graphs?|график\w*|легенд\w*)\b', re.I)
_NEGATION = re.compile(r'\b(?:except|incorrect|false|least likely|least accurate|not true|not correct|'
                       r'not necessarily|cannot be|does not|which of [^?\n]{1,100} not|кроме|неверн\w*|'
                       r'наименее вероятн\w*)\b', re.I)
_MULTI = re.compile(r'\b(?:choose all|select all|all that|explain|justify|json|markdown|'
                    r'поясн\w*|объясн\w*|выбери все)\b', re.I)


def guidance(request, skill):
    """Use closed, fixed strings. Question contents never become instructions."""
    if skill not in ('choose', 'read-chart', 'calculate') or not 20 <= len(request) <= 48_000:
        return None
    task = QUOTED.sub('…', request)
    kind = constraints._format(task)
    if skill == 'read-chart':
        if _QUANTITY.search(task):
            review = ''
            if kind in ('integer', 'decimal') and not _MULTI.search(task):
                review = ('Read the source marks again from their tick neighbours and legend. Recompute from '
                          'the unrounded readings, checking subtraction order, denominator and scale. '
                          'Retain the first value unless the figure or arithmetic gives a concrete correction.')
            return Check('Locate each operand separately. Use the axis of its own panel, including log scales '
                         'and shared multipliers. Distinguish tick labels, annotations and data marks. '
                         'For a count, scan in a fixed order and include each qualifying mark exactly once.',
                         review=review)
        if _PANELS.search(task):
            return Check('Map each legend symbol to its curve before comparing panels. Check line styles, '
                         'overlapping marks and any ties. Use the spelling shown in the requested panel.')
        return None
    if skill == 'choose':
        stem = re.split(r'(?m)^\(?[A-ZА-ЯЁ][.):][ \t]+', task, maxsplit=1)[0]
        if (kind == 'letter' and _NEGATION.search(stem) and not _MULTI.search(task)
                and len(constraints.option_labels(task)) >= 4):
            return Check('Restate the polarity of the question. Evaluate each option as a positive claim first, '
                         'then select the requested exception or extreme. Check the letter against that option.',
                         review='Look for a counterexample to the selected option. Check what the prompt negates, '
                                'and compare the strongest alternative. Change the letter only for a specific error.')
        return None
    if kind != 'integer' or len(task) < 115 or _MULTI.search(task):
        return None
    if _GEOMETRY.search(task):
        return Check('Keep track of orientation and point order. Distinguish a line from a ray or segment. '
                     'Reject extraneous intersections by substituting into the original figure conditions.',
                     'Verify with an independent coordinate model or distance identities. Check each possible '
                     'branch and compare the final transformed integer, without rounding coordinates early.')
    if _COUNT.search(task):
        return Check('Define one outcome. Check whether it is ordered and equally likely, and how repeated '
                     'objects and symmetric cases affect the multiplicity.',
                     'Cross-check the count by partitioning on a different event, a small exact recurrence, '
                     'or exhaustive enumeration if feasible. Check totals and reduce fractions before use.')
    if _DISCRETE.search(task):
        return Check('Derive finite bounds first. Check positivity, exceptional small values and whether '
                     'permutations of a solution count separately.',
                     'Check the original conditions using integer operations, with a bounded search, residues '
                     'or a divisor count. Verify every candidate including both endpoints.')
    if _ALGEBRA.search(task):
        return Check('Track domain restrictions before cancelling factors or squaring. Check multiplicities.',
                     'Substitute back into the original expressions and check the requested transformation '
                     'with exact arithmetic. Include boundary cases and rule out extraneous roots.')
    return None
