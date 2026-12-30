"""Reasoning cues and cross-checks for short answers to contextual questions."""

from collections import Counter
from dataclasses import dataclass
import re

from . import answer_groups, constraints


_CAUSAL = re.compile(
    r'\b(?:(?:necessary|sufficient|contributing|proximate) cause|counterfactual|causality|'
    r'(?:did|was|were|would|does|is) [^?\n]{1,180}\bbecause\b[^?\n]{1,140}\?|'
    r'необходим\w* причин\w*|достаточн\w* причин\w*|причинно-следственн\w*)', re.I)
_POLL = re.compile(r'\b(?:majority of (?:people|respondents)|most (?:people|respondents)|'
                   r'большинств\w* (?:людей|опрошенных))\b', re.I)
_REFERENCE = re.compile(r'\b(?:pronouns?|местоимени\w*)\b', re.I)
_ANTECEDENT = re.compile(r'\b(?:antecedents?|refer(?:s|red)? to|refers? back|ambiguous|'
                         r'относится|относятся|неоднозначн\w*|указывает)\b', re.I)
_HUMOR = re.compile(r'\b(?:funniest|wittiest|most amusing|сам\w* смешн\w*)\b', re.I)
_SIMILAR = re.compile(r'\b(?:(?:more|most) similar|closest in (?:taste|appeal)|сам\w* похож\w*)\b', re.I)
_IRONY = re.compile(r'\b(?:sarcastic|sarcasm|ironic|irony|сарказм\w*|ирони\w*)\b', re.I)
_PROSE = re.compile(r'\b(?:explain|justify|rationale|explanation|show your|why you chose|'
                    r'поясни\w*|объясни\w*|обосну\w*|json|markdown)\b', re.I)
_LABEL = re.compile(r'\(([A-ZА-ЯЁ])\)|([A-ZА-ЯЁ])[.)]?')
_CLOSED = re.compile(r'\b(?:only (?:the |an )?(?:final )?(?:letter|answer|choice|integer)|'
                     r'only with (?:the )?letter|только (?:букву|ответ|целое число))\b', re.I)


def causal(task):
    return bool(_CAUSAL.search(task) or _POLL.search(task) and re.search(r'\bcause[ds]?\b', task, re.I))


_GROUP_CHOICE = re.compile(r'\b(?:sets?|groups?|collections?|bundles?|lists?|similar|alike|'
                           r'набор\w*|групп\w*|списк\w*|похож\w*|сходн\w*)\b', re.I)
_VERBATIM = re.compile(r'\b(?:verbatim|punctuation|length|letters?|characters?|word count|spelling|'
                       r'alphabetical|substrings?|position|capitalization|дословно|знак\w*|'
                       r'букв\w*|символ\w*|написани\w*|алфавит\w*)\b', re.I)


def catalog(task, rules):
    """Factor repeated entries out of long choice lists only after a lossless round trip."""
    if (not 800 <= len(task) <= 48_000 or not rules.final_only or not rules.choice
            or task != rules.task or _PROSE.search(task) or _VERBATIM.search(task)):
        return None
    rows, _ = rules.choice
    if len(rows) < 5 or not _GROUP_CHOICE.search(task[:rows[0].start()]):
        return None
    prefix = task[:rows[0].start()]
    suffix = task[rows[-1].end():]
    lines = [r[2].split(', ') for r in rows]
    if (not 3 <= len(lines[0]) <= 12 or any(len(x) != len(lines[0]) or len(x) != len(set(x)) for x in lines)
            or any(task[a.end():b.start()] != '\n' for a, b in zip(rows, rows[1:]))):
        return None
    counts = Counter(x for line in lines for x in line)
    if (not 4 <= len(counts) <= 24 or min(counts.values()) < 2 or
            any(not 1 <= len(x) <= 120 or x != x.strip() or not any(c.isalpha() for c in x)
                or re.search(r'[,|;{}<>#\[\]\\\x00-\x1f]', x) for x in counts)):
        return None
    # The first option must not automatically receive the smallest numbers.
    items = sorted(counts, key=lambda x: (x.casefold(), x))
    numbers = {x: str(i) for i, x in enumerate(items, 1)}
    index = [' '.join(numbers[x] for x in line) for line in lines]

    def expand(key):
        return ', '.join(items[int(i) - 1] for i in key.split())

    original = '\n'.join(r[1] + ' ' + expand(key) for r, key in zip(rows, index, strict=True))
    if prefix + original + suffix != task:
        return None
    legend = '\n'.join(n + ' = ' + x for x, n in numbers.items())
    table = '\n'.join(r[1] + ' ' + key for r, key in zip(rows, index, strict=True))
    compact = prefix + legend + '\n\n' + table + suffix
    if len(task) - len(compact) >= max(350, len(task) // 3):
        return compact
    return None


@dataclass(frozen=True)
class Reading:
    advice: str
    second: str = ''
    labels: frozenset[str] = frozenset()
    groups: answer_groups.Groups | None = None
    verdicts: frozenset[str] = frozenset()

    def ballot(self, reply):
        """Only compare valid, unambiguous labels. Never feed model prose into instructions."""
        if not self.second or len(reply) > 300:
            return None
        if self.groups:
            if not self.groups.issues(reply):
                return tuple(x.strip() for x in reply.split(','))
            return None
        if self.verdicts:
            value = reply.strip().removesuffix('.').casefold()
            return (value,) if value in self.verdicts else None
        match = _LABEL.fullmatch(reply.strip())
        if match and (label := match[1] or match[2]) in self.labels:
            return (label,)
        return None


def strategy(task, skill, calculation=None):
    if len(task) > 48_000:
        return None
    if (skill == 'trace-state' and calculation is not None and calculation.value is None
            and calculation.method == 'conditional rule inference' and 'cases' in calculation.facts):
        check = bool(_CLOSED.search(task) and not _PROSE.search(task))
        return Reading('Evaluate the remaining premises one by one. Check the initial evidence for each '
                       'named subject. Apply ordinary factual implications only when justified. '
                       'Distinguish absence of support from a proof of the opposite.',
                       'Work backward from the query. Check which rules would prove its opposite and '
                       'whether the preference order defeats them. In the decision tree, verify the '
                       'premises against the actual facts before following a branch.' if check else '',
                       verdicts=frozenset({'proved', 'disproved', 'unknown'}))
    if skill == 'trace-state' and causal(task):
        check = bool(_CLOSED.search(task) and not _PROSE.search(task))
        labels = {'да', 'нет'} if re.search(r'(?i)\bпричин\w*\b', task) else {'yes', 'no'}
        if _POLL.search(task):
            labels.update(re.findall(r'\b(?:ambiguous|неоднозначно)\b', task.casefold()))
            return Reading('Predict the requested human judgment. Compare the ordinary expectation with the '
                           'counterfactual outcome. Consider whether the event enabled the outcome, prevented it, '
                           'or was incidental. Use a split verdict only for genuinely competing readings.',
                           'Find the strongest everyday argument for each answer. Consider normal expectations '
                           'and whether the actor could have changed the outcome. Distinguish an even split '
                           'among respondents from personal uncertainty.' if check else '',
                           verdicts=frozenset(labels))
        return Reading('For necessity, remove the proposed cause and let its consequences change. Check whether '
                       'a backup still produces the exact outcome. For sufficiency, ask whether the proposed '
                       'cause ensures the outcome under the stated conditions. Track negative outcomes explicitly.',
                       'Look for a counterexample. For a necessary condition, can the outcome occur without '
                       'it? For a sufficient condition, can it occur without the outcome? Intervene on the '
                       'specified event alone and recompute dependent events, including omissions and backups.'
                       if check else '', verdicts=frozenset(labels))
    if skill != 'choose':
        return None
    if calculation and calculation.method == 'inferred adjective category precedence':
        return Reading('Separate the choices implied by the examples from those that are merely consistent. '
                       'All selected choices must hold under the same order. For a question about what '
                       'follows from the examples, use the established relations only. For a possibility '
                       'question, consider the compatible extensions. Counts alone do not prove a relation.')
    groups = answer_groups.detect(task)
    if groups:
        advice = groups.guidance()
        if groups.binary and _IRONY.search(task):
            advice += (' Compare the literal reply with the attitude implied by its own context. '
                       'A joke, exaggeration or disagreement alone need not be sarcastic.')
        return Reading(advice, 'Evaluate the items in reverse order. For each selected label, look for a '
                       'specific counterexample in the text. Return the labels in the original question order.',
                       groups=groups)
    labels = frozenset(constraints.option_labels(task))
    if len(labels) < 3:
        return None
    stem = re.split(r'(?m)^\(?[A-ZА-ЯЁ][.):][ \t]+', task, maxsplit=1)[0]
    check = bool(_CLOSED.search(task) and not _PROSE.search(task))
    if _REFERENCE.search(stem) and _ANTECEDENT.search(stem):
        advice = ('Track each person and pronoun across the entire passage. Substitute each proposed assignment '
                  'in every clause. A later name, action or quotation can resolve an earlier ambiguity. '
                  'Distinguish multiple coherent readings from a missing correct option.')
        second = ('Work backward from the last clause to the first. Try to construct two complete coherent '
                  'assignments before deciding whether the reference is ambiguous.')
    elif _HUMOR.search(stem):
        advice = ('Identify the unexpected detail in the scene. Compare which punchline uses it most precisely, '
                  'with a natural speaker and the least explanation.')
        second = ('Discard captions that would work just as well for a different scene. Compare the remaining '
                  'lines by the surprise of the implied story and how naturally the speaker would say them.')
    elif _SIMILAR.search(stem) and re.search(r'\b(?:like|appeal|taste|audience|предпочтени\w*)\b', stem, re.I):
        advice = ('Compare expected audience overlap within each whole set. Consider tone, reception and '
                  'viewing habits as well as genre. Look at the titles that differ between close alternatives.')
        second = ('Find the most discordant item in each group. Compare the groups with the least conflict '
                  'in audience preferences, allowing for different genres.')
    else:
        return None
    return Reading(advice, second if check else '', labels)


def infeasible(task, computation, reply):
    """Detect contradictions shared by all remaining interpretations. Never rank feasible answers."""
    if computation.value is not None or len(reply) > 128 or not _CLOSED.search(task) or _PROSE.search(task):
        return False
    facts = computation.facts
    if computation.method == 'reduce Boolean expressions' and facts.get('unique_true_given'):
        label = _LABEL.fullmatch(reply.strip())
        allowed = facts.get('possible_sole_true')
        if label and allowed:
            selected = label[1] or label[2]
            return selected in facts['truth'] and selected not in allowed
    if computation.method != 'inferred adjective category precedence':
        return False
    # The union of individually possible choices may span several extensions.
    # A request for that union is different from a single assignment.
    if re.search(r'\b(?:could|can|might|possible|possibly|any|some|guaranteed|necessarily|entailed|provably)\b',
                 task, re.I):
        return False
    counts = facts.get('total_orders_by_answer_set')
    selected = reply.strip()
    if (not counts or not re.fullmatch('[A-Z]{1,26}', selected)
            or not set(selected) <= constraints.option_labels(task) or len(set(selected)) != len(selected)):
        return False
    return all(set(selected) != set(labels) for labels in counts)


def conflict(task, computed, reply):
    """Compare answers only when they use the same compact vocabulary or numeric format."""
    if not computed or not _CLOSED.search(task) or _PROSE.search(task):
        return False
    a, b = computed.strip(), reply.strip()
    if len(a) > 128 or len(b) > 128 or a.casefold() == b.casefold():
        return False
    x, y = _LABEL.fullmatch(a), _LABEL.fullmatch(b)
    if x and y:
        labels = constraints.option_labels(task)
        left, right = x[1] or x[2], y[1] or y[2]
        return left != right and {left, right} <= labels
    if all(re.fullmatch(r'[+-]?[0-9]+', value) for value in (a, b)):
        return int(a) != int(b)
    for vocabulary in ({'yes', 'no', 'unknown'}, {'proved', 'disproved', 'unknown'}, {'true', 'false'}):
        if {a.lower(), b.lower()} <= vocabulary:
            return True
    return False
