"""Bounded forward chaining over signed facts, explicit priorities and unresolved premises."""

from collections import defaultdict
from dataclasses import dataclass

from .calculation import checkpoint
from .domains import truth_masks


@dataclass(frozen=True)
class Fact:
    subject: str
    predicate: str
    positive: bool = True

    def opposite(self):
        return Fact(self.subject, self.predicate, not self.positive)

    def bind(self, name):
        return self if self.subject != '*' else Fact(name, self.predicate, self.positive)


@dataclass(frozen=True)
class Rule:
    number: int
    requires: tuple[Fact, ...]
    conclusion: Fact

    def instances(self, names):
        if any(x.subject == '*' for x in self.requires):
            for name in sorted(names):
                yield Rule(self.number, tuple(x.bind(name) for x in self.requires), self.conclusion.bind(name))
        elif self.conclusion.subject == '*':
            raise ValueError('Unbound conclusion')
        else:
            yield self


def _relevant(facts, clauses, question, conditions):
    """Prune impossible antecedents first, then keep only proofs and counterproofs."""
    names = {x.subject for x in facts | conditions | {question}}
    names.update(r.conclusion.subject for r in clauses)
    names.discard('*')
    if len(names) * len(clauses) > 8192 or len(facts) > 1024:
        raise ValueError('Grounding limit')
    pending = [item for rule in clauses for item in rule.instances(names)]
    possible = facts | conditions
    by_head = defaultdict(list)
    while pending:
        checkpoint()
        after = []
        for rule in pending:
            if all(x in possible for x in rule.requires):
                by_head[rule.conclusion].append(rule)
                possible.add(rule.conclusion)
            else:
                after.append(rule)
        if len(after) == len(pending):
            break
        pending = after
    stack, seen, relevant = [question], set(), []
    while stack:
        checkpoint()
        x = stack.pop()
        if x in seen:
            continue
        for sign in (x, x.opposite()):
            seen.add(sign)
            for rule in by_head[sign]:
                stack.extend(rule.requires)
                relevant.append(rule)
    return relevant, seen & conditions


def _close(initial, rules, priorities, full):
    """Recompute support at every round so a late priority can retract derived facts."""
    current = initial
    for _ in range(2 * len(rules) + 3):
        checkpoint()
        available = defaultdict(dict)
        for rule in rules:
            mask = full
            for premise in rule.requires:
                mask &= current.get(premise, 0)
            if mask:
                votes = available[rule.conclusion]
                votes[rule.number] = votes.get(rule.number, 0) | mask
        after = initial.copy()
        for head, support in available.items():
            opposite = head.opposite()
            for index, mask in support.items():
                mask &= ~initial.get(opposite, 0)
                for other, competing in available.get(opposite, {}).items():
                    if (index, other) not in priorities:
                        mask &= ~competing
                if mask:
                    after[head] = after.get(head, 0) | mask
        if current == after:
            return after
        current = after
    raise ValueError('Unstable rule dependencies')


def resolve(facts, rules, priorities, question, conditions=(), used=None):
    """Compute a verdict and optionally record every viable proof and counterproof rule."""
    facts, conditions = set(facts), set(conditions)
    numbers = {r.number for r in rules}
    if len(numbers) != len(rules) or len(rules) > 128 or any(not r.requires for r in rules):
        raise ValueError('Invalid rules')
    if any(a == b or a not in numbers or b not in numbers or (b, a) in priorities for a, b in priorities):
        raise ValueError('Invalid priorities')
    given = facts | conditions
    if question.subject == '*' or any(x.subject == '*' or x.opposite() in given for x in given):
        raise ValueError('Inconsistent or unbound facts')
    if conditions & facts or any(r.conclusion in conditions for r in rules):
        raise ValueError('External conditions must be independent inputs')
    live, unknown = _relevant(facts, rules, question, conditions)
    if len(unknown) > 14 or len(live) > 512:
        raise ValueError('Too many relevant conditions')
    variables = sorted(unknown, key=lambda x: (x.subject, x.predicate, x.positive))
    full, initial = truth_masks(variables)
    initial.update(dict.fromkeys(facts, full))
    proof = _close(initial, live, priorities, full)
    yes, no = proof.get(question, 0), proof.get(question.opposite(), 0)
    if yes & no:
        raise ValueError('Competing proofs')

    def decision(a, b, count):
        checkpoint()
        width = 1 << count
        if not (a or b):
            return 'unknown'
        if a == (1 << width) - 1:
            return 'proved'
        if b == (1 << width) - 1:
            return 'disproved'
        half = width // 2
        left = (a & ((1 << half) - 1), b & ((1 << half) - 1))
        right = (a >> half, b >> half)
        low = decision(*left, count - 1)
        if left == right:
            return low
        return (variables[count - 1], decision(*right, count - 1), low)

    result = decision(yes, no, len(variables))
    if used is not None:
        used.update(r.number for r in live)
    return result
