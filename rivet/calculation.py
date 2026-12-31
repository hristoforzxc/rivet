"""Small, explicit calculations based only on the user's message."""

from contextvars import ContextVar
from dataclasses import dataclass
import json
import re
from time import monotonic


_limit = ContextVar('calculation_budget', default=None)


def checkpoint():
    """Stop optional work without sharing deadlines between concurrent requests."""
    current = _limit.get()
    if current is not None:
        end, cancel = current
        if monotonic() >= end or (cancel is not None and cancel.is_set()):
            raise TimeoutError('Local calculation interrupted')


@dataclass(frozen=True)
class Calculation:
    method: str
    facts: dict
    value: str | None = None

    def message(self):
        data = {'method': self.method, **self.facts}
        if self.value is not None:
            data['result'] = self.value
        return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def option(text, value):
    """Resolve exactly one labelled option with identical text. Never guess a partial match."""
    labels = re.findall(r'(?m)^\(([A-Z])\)[ \t]+([^\r\n]+)$', text)
    hits = [letter for letter, body in labels if body.strip() == value]
    if len(hits) == 1 and len(dict(labels)) == len(labels):
        return '(' + hits[0] + ')'
    return None


def for_prompt(prompt, *, seconds=1.25, cancel=None):
    """Apply the same tool permission and quotation rules as an assisted answer."""
    from . import constraints, evidence

    if evidence.execution_excluded(prompt):
        return None
    return for_request(prompt, constraints.directives(prompt), seconds=seconds, cancel=cancel)


def for_request(prompt, request, *, seconds=1.25, cancel=None):
    """Only complete, explicit code questions may use fenced source as data."""
    if ('~~~' in prompt or '\x60' * 3 in prompt) and len(prompt) <= 33_024:
        from . import python_trace, repair_text
        if python_trace.source(prompt) is not None:
            return python_trace.check(prompt, seconds=seconds, cancel=cancel)
        if pair := repair_text.blocks(prompt):
            return repair_text.check(prompt, pair, seconds=seconds, cancel=cancel)
    return inspect(request, seconds=seconds, cancel=cancel)


_EXPLANATION = re.compile(r'\b(?:explain|explanation|justify|rationale|show (?:your |the )?(?:work|steps)|'
                          r'(?:with|give|show|include|provide|describe|return) (?:the |your |an? )?'
                          r'(?:proof|reason|reasoning|derivation|explanation)|step.by.step|'
                          r'json|(?:(?:as|in|using|use|output|return) (?:a )?)markdown|markdown (?:answer|output|table)|'
                          r'xml|latex|in words|объясн\w*|поясн\w*|обосну\w*|пошагов\w*|словами)\b', re.I)


_PREDICTIONS = {
    'inferred adjective category precedence': 'adjective grammar induction',
    'undivided closed SVG polygons': 'SVG junction inference',
    'numeral patterns': 'mixed radix spelling induction',
    'inflection hypotheses': 'inflection by analogy',
    'compositional translation hypotheses': 'translation by composition',
    'reduce Boolean expressions': 'conditional Boolean evaluation',
    'conditional rule inference': 'contextual rule inference',
}


def prediction(item):
    """Separate a disclosed inductive answer from a strict computation."""
    if item and item.value is None and item.method in _PREDICTIONS and item.facts.get('assumption'):
        if result := item.facts.get('inductive_prediction'):
            return Calculation(_PREDICTIONS[item.method], item.facts, result)
    return item


def direct_result(task, request, item):
    """Replay the local-first choice and check its short-answer contract."""
    from . import constraints

    item = prediction(item)
    rules = constraints.prepare(request)
    request = rules.task
    wording = request
    if item and item.method in ('earliest common time', 'maximum visits with travel', 'direct multi-city itinerary'):
        from .plan_text import CheckedPlan
        if (isinstance(item, CheckedPlan) and '\n'.join(line.strip() for line in task.splitlines()) == request
                and item.matches(request) and not constraints.diagnostics(rules, item.value)):
            return item.value
        return None
    if item and item.method == 'example-guided Python repair':
        from . import repair_text
        if request == constraints.directives(task) and repair_text.matches(task, item):
            return item.value
        return None
    if item and item.method == 'bounded Python trace':
        from . import python_trace
        if (item.value and request == constraints.directives(task) and python_trace.source(task) is not None
                and item.facts.get('input_sha256') == python_trace.digest(task)):
            return item.value
        return None
    if item and item.method == 'unique ordered attribute table':
        # The table parser consumes the complete question, including its output
        # contract. Do not relax the JSON/explanation guard on other checks.
        if (rules.kind == 'json' and item.value and item.facts.get('unique') is True and
                '\n'.join(line.strip() for line in task.splitlines()) == request and
                not constraints.diagnostics(rules, item.value)):
            return item.value
        return None
    if item and item.method == 'mixed radix spelling induction':
        wording = re.sub(r'(?im)^((?:spell|write)(?: out)?) in words(?=\s*:)', r'\1', request)
    if (not item or not item.value or _EXPLANATION.search(wording)
            or '\n'.join(line.strip() for line in task.splitlines()) != request):
        return None
    kind = rules.kind
    if item.method not in ('exact arithmetic', 'exact unit conversion') and kind not in ('integer', 'decimal', 'letter'):
        if not rules.final_only:
            return None
    value = constraints.unwrap(rules, item.value)
    if value and not constraints.diagnostics(rules, value):
        return value
    return None


_SHORT_END = re.compile(r'\b(?:give|return|provide|write) only (?:the )?(?:final )?answer'
                        r'(?: in the requested format)?[.!]?\s*$', re.I)


def for_model(task, rules, item, *, seconds=0.25, cancel=None):
    """Reduce long, closed rule queries only when the same conditional proof survives."""
    if (not item or item.method != 'conditional rule inference' or len(task) < 1500 or not seconds > 0
            or not rules.final_only or not _SHORT_END.search(task) or _EXPLANATION.search(task)
            or '\n'.join(line.strip() for line in task.splitlines()) != rules.task):
        return task, item
    from . import rule_text
    token = _limit.set((monotonic() + min(seconds, 0.25), cancel))
    try:
        checkpoint()
        reduced = rule_text.project(task, item)
        checkpoint()
        if reduced:
            return reduced
    except (ValueError, ArithmeticError, LookupError, RecursionError, TimeoutError):
        pass  # Optional projection. The complete input and evidence are still available.
    finally:
        _limit.reset(token)
    return task, item


def inspect(request, *, seconds=1.25, cancel=None):
    """Stay silent if the input is incomplete, ambiguous or too large for a quick check."""
    if (not isinstance(request, str) or not 3 <= len(request) <= 48_000 or '\0' in request
            or not seconds > 0 or (cancel is not None and cancel.is_set())):
        return None
    token = _limit.set((monotonic() + min(seconds, 1.25), cancel))
    try:
        return _inspect(request.replace('\r\n', '\n'))
    except TimeoutError:
        return None
    finally:
        _limit.reset(token)


def _checks():
    """Load the next group only if none of the earlier checks answered the question."""
    from . import conversion
    yield conversion.measure
    from . import formulas
    yield formulas.direct
    from . import sequences
    yield from (sequences.brackets, sequences.collate, sequences.check_sort, sequences.exchanges,
                formulas.arithmetic, formulas.logic)
    from . import deduction, tables
    yield from (deduction.truth, deduction.positions, tables.aggregate)
    from . import arrangements
    yield arrangements.arrange
    from . import paths, geometry, schedules
    yield from (paths.walk, paths.ring, paths.relatives, geometry.drawing, schedules.meeting)
    from . import collections_log, quantities, dates
    yield from (collections_log.inventory, quantities.holdings, dates.chain)
    from . import causal_rules, precedence, rule_text
    yield from (precedence.adjectives, rule_text.infer, causal_rules.infer)
    from . import analogies, numerals
    yield from (analogies.translate, analogies.masked, numerals.infer)


def _inspect(request):
    from . import plan_text
    checkpoint()
    if item := plan_text.solve(request):
        checkpoint()
        # Bounded, fully parsed plans may contain many travel steps. Other
        # observations retain their smaller budget.
        return item if len(item.message()) <= 6000 else None
    for check in _checks():
        checkpoint()
        try:
            item = check(request)
            if item is not None and len(item.message()) <= 1800:
                checkpoint()
                return item
        except (ValueError, ArithmeticError, RecursionError, LookupError):
            continue
    return None
