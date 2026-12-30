"""Bounded expression reader. No Python syntax, dynamic calls or code execution."""

from fractions import Fraction
from math import comb, factorial, gcd, isqrt, lcm
import operator
import re

from .calculation import Calculation, checkpoint
from .domains import truth_masks


_NUMBERS = dict(zip('zero one two three four five six seven eight nine ten eleven twelve'.split(), range(13)))
_OP = r'[+*/:;~!?@&%#<>^=\[\]⊗⊕×÷−-]'
_TOKEN = re.compile(r'[0-9]+(?:\.[0-9]+)?|[A-Za-z][A-Za-z0-9_]*|[(),]|' + _OP + '+')
_CMP = {'==': operator.eq, '!=': operator.ne, '>': operator.gt, '<': operator.lt,
        '>=': operator.ge, '<=': operator.le}
_ARITH = {'+': operator.add, '-': operator.sub, '*': operator.mul, '/': Fraction, '%': operator.mod}
_NAMES = {'max', 'min', 'abs', 'gcd', 'lcm', 'comb', 'factorial', 'prime'}
_PRECEDENCE = {'or': 1, 'and': 2, **{k: 3 for k in _CMP}, '+': 4, '-': 4, '*': 5, '/': 5, '%': 5}


class _Reader:
    def __init__(self, source, operators, *, chains=False):
        self.operators = operators
        self.chains = chains
        self.tokens = []
        if len(source) > 6000:
            raise ValueError
        last = 0
        source = source.replace('×', '*').replace('÷', '/').replace('−', '-')
        for match in _TOKEN.finditer(source):
            if len(match[0]) > 48 or source[last:match.start()].strip():
                raise ValueError('Unexpected text')
            if not operators and re.fullmatch(r'[+*/-][+-]', match[0]):
                self.tokens.extend(match[0])
            else:
                self.tokens.append(match[0])
            last = match.end()
        if source[last:].strip() or not 1 <= len(self.tokens) <= 2000:
            raise ValueError
        self.tokens.append('')
        self.pos = 0

    def take(self, expected=None):
        token = self.tokens[self.pos]
        if not token or expected is not None and token != expected:
            raise ValueError('Missing token')
        self.pos += 1
        return token

    def operations(self, token):
        if token in _PRECEDENCE or token in self.operators:
            return (token,)
        if not self.chains or not token or not re.fullmatch(_OP+'+', token):
            return ()
        ops = []
        while token:
            op = next((o for o in self.operators if token.startswith(o)), None)
            if op is None:
                if token[0] not in _ARITH:
                    raise ValueError('Unknown operator')
                op = token[0]
            ops.append(op)
            token = token[len(op):]
        return tuple(ops)

    def expression(self, minimum=1, depth=0):
        if depth > 96:
            raise ValueError
        token = self.take()
        if token == '(':
            node = self.expression(1, depth+1)
            self.take(')')
        elif token in ('-', '+', 'not'):
            node = ('unary', token, self.expression(3 if token == 'not' else 6, depth+1))
        elif token in _NAMES:
            self.take('(')
            args = [self.expression(1, depth+1)]
            while self.tokens[self.pos] == ',':
                self.take(',')
                args.append(self.expression(1, depth+1))
            self.take(')')
            node = ('call', token, args)
        elif token.isdigit():
            node = int(token)
        elif token[0].isdigit():
            node = Fraction(token)
        elif token.isidentifier():
            node = _NUMBERS.get(token, token)
        else:
            raise ValueError
        compared = False
        while ops := self.operations(self.tokens[self.pos]):
            level = _PRECEDENCE.get(ops[0], 4)
            if level < minimum:
                break
            if level == 3 and compared:
                raise ValueError('Chained comparison')
            compared |= level == 3
            self.take()
            right = self.expression(level+1, depth+1)
            node = ('binary', ops, node, right)
        return node

    def read(self):
        node = self.expression()
        if self.tokens[self.pos]:
            raise ValueError('Trailing tokens')
        return node


def _number(value):
    if type(value) not in (int, Fraction) or max(value.numerator.bit_length(), value.denominator.bit_length()) > 1024:
        raise ValueError('Expected bounded number')
    return value


def _call(name, values):
    items = [_number(v) for v in values]
    if name in ('min', 'max'):
        return (min if name == 'min' else max)(items)
    if name == 'abs' and len(items) == 1:
        return abs(items[0])
    if all(type(n) is int for n in items):
        if name == 'gcd' and len(items) == 2:
            return gcd(*items)
        if name == 'lcm' and len(items) == 2:
            return _number(lcm(*items))
        if name == 'factorial' and len(items) == 1 and 0 <= items[0] <= 170:
            return _number(factorial(items[0]))
        if name == 'comb' and len(items) == 2 and 0 <= items[1] <= items[0] <= 1024:
            return _number(comb(*items))
        if name == 'prime' and len(items) == 1:
            n = items[0]
            if n < 2:
                return False
            # A small exact divisor is sufficient to reject a large intermediate.
            # With no such witness, keep the original limit on exhaustive checks.
            if n > 10**9:
                if n.bit_length() <= 63 and any(n % i == 0 for i in range(2, 33)):
                    return False
                raise ValueError('Prime check exceeds the arithmetic budget')
            checkpoint()
            return all(n % i for i in range(2, isqrt(n)+1))
    raise ValueError('Invalid arguments')


def _logical(value):
    if type(value) not in (bool, str):
        raise ValueError('Expected proposition')
    return value


def _negate(value):
    _logical(value)
    if type(value) is bool:
        return not value
    return value[4:] if value.startswith('not ') else 'not ' + value


def _combine(op, left, right):
    # An unverified premise remains symbolic. A decisive operand can eliminate it.
    _logical(left)
    _logical(right)
    decisive = op == 'or'
    if left is decisive or right is decisive:
        return decisive
    if left is not decisive and type(left) is bool:
        return right
    if type(right) is bool or left == right:
        return left
    if left == _negate(right):
        return decisive
    if len(left)+len(right) > 1200:
        raise ValueError
    return f'({left} {op} {right})'


class _Evaluator:
    def __init__(self):
        self.rules = {}
        self.steps = 0
        self.prime_checks = 0

    def read(self, source, chains=False):
        return _Reader(source, sorted(self.rules, key=len, reverse=True), chains=chains).read()

    def run(self, node, values, depth=0):
        self.steps += 1
        if self.steps > 24000 or depth > 100:
            raise ValueError('Calculation limit')
        if type(node) in (int, Fraction):
            return node
        if isinstance(node, str):
            if node not in values:
                raise ValueError('Unknown variable')
            return values[node]
        kind, token, arg = node[:3]
        if kind == 'call':
            if token == 'prime':
                self.prime_checks += 1
                if self.prime_checks > 200:
                    raise ValueError
            return _call(token, [self.run(a, values, depth+1) for a in arg])
        a = self.run(arg, values, depth+1)
        if kind == 'unary':
            if token == 'not':
                return _negate(a)
            return -_number(a) if token == '-' else _number(a)
        b = self.run(node[3], values, depth+1)
        for op in token:
            if op in ('and', 'or'):
                a = _combine(op, a, b)
            elif op in _CMP:
                a = _CMP[op](_number(a), _number(b))
            elif op in _ARITH:
                a = _number(_ARITH[op](_number(a), _number(b)))
            else:
                cond, yes, no = self.rules[op]
                args = {'a': _number(a), 'b': _number(b)}
                flag = self.run(cond, args, depth+1)
                if type(flag) is not bool:
                    raise ValueError
                a = _number(self.run(yes if flag else no, args, depth+1))
        return a


_DIRECT = re.compile(r'(?:(?P<verb>compute|calculate|evaluate|what is|вычисли(?:те)?|посчитай(?:те)?|сколько будет)'
                     r'[ :]+)?(?P<expr>[0-9a-z(), .*/+−×÷-]{3,800}?)[?.]?\s*', re.I)
_GROUPED = re.compile(r'[+]?[0-9]+(?:[-/][0-9]+)+')


def _looks_like_id(expr, verb):
    """Avoid interpreting compact dates, year ranges and phone numbers as calculations."""
    if not _GROUPED.fullmatch(expr):
        return False
    parts = re.split(r'[-/]', expr.lstrip('+'))
    sizes = tuple(map(len, parts))
    if len(parts) >= 3:
        # No separator spaces. A calculation verb can disambiguate short operands.
        return not verb or max(sizes) >= 4 or expr.startswith('+') or sum(sizes) >= 7
    if sizes in ((3, 4), (4, 4), (2, 4), (4, 2), (1, 4), (4, 1)):
        return not verb
    return expr.startswith('+') and '-' in expr


def direct(text):
    """Accept a complete arithmetic request only. Fractions preserve decimal inputs exactly."""
    if not 3 <= len(text) <= 900 or not (m := _DIRECT.fullmatch(text)):
        return None
    expr = m['expr'].strip()
    if (not re.search(r'\d', expr) or not re.search(r'[()+*/×÷−-]', expr)
            or _looks_like_id(expr, m['verb'])):
        return None
    ev = _Evaluator()
    result = _number(ev.run(ev.read(expr), {}))
    return Calculation('exact arithmetic', {'numerator': str(result.numerator),
                                            'denominator': str(result.denominator)}, str(result))


_DEFINITION = re.compile(r'\$?a\s+(' + _OP + r'{1,4})\s+b\$?\s+(?:equals|is defined as|=)\s+'
                         r'\$([^$\n]{1,150})\$ if (.{1,200}?)'
                         r'(?: and \$([^$\n]{1,150})\$ otherwise|;\s*otherwise,\s*(?:it equals )?\$([^$\n]{1,150})\$)'
                         r'(?:, where gcd stands for greatest common divisor)?\.?')
_LET = re.compile(r'(?:Let\s+)?([A-Z][A-Za-z0-9_]{0,20})\s*=\s*(.+)')
_QUERY = re.compile(r'(?:Compute|Calculate|Evaluate|Find)\s+([^.?\n]{1,240})(?:[.?].*)?', re.I)
_CHAIN = re.compile(r'\(a\s+op1\s+b\)\s+op2\s+b\b|apply (?:the )?operators from left to right with the same right operand', re.I)


def arithmetic(text):
    if 'a ' not in text or ' b' not in text or ' if ' not in text or 'otherwise' not in text or '$' not in text:
        return None
    ev = _Evaluator()
    values, result = {}, None
    chains = bool(_CHAIN.search(text))
    for line in text.splitlines():
        if len(line) > 6000:
            return None
        rule = _DEFINITION.fullmatch(line)
        if rule:
            op, yes, cond, no, alternative = rule.groups()
            if values or op in ev.rules or op in _PRECEDENCE or len(ev.rules) >= 16:
                return None
            cond = cond.replace('$', '').replace('either a or b is prime', '(prime(a) or prime(b))')
            cond = re.sub(r'\|([^|]{1,80})\|', r'abs(\1)', cond)
            ev.rules[op] = (ev.read(cond), ev.read(yes), ev.read(no or alternative))
        elif let := _LET.fullmatch(line):
            if not ev.rules or let[1] in values or len(values) == 16 or result is not None:
                return None
            expr = ev.read(let[2].removesuffix('.').strip('$'), chains)
            values[let[1]] = _number(ev.run(expr, values))
        elif query := _QUERY.fullmatch(line):
            if result is not None or not ev.rules:
                return None
            result = _number(ev.run(ev.read(query[1].strip('$'), chains), values))
        elif line.startswith(('$a ', 'Let ')):
            return None
    if result is not None:
        return Calculation('conditional arithmetic', {'operators': list(ev.rules), 'reuse_right_operand': chains,
                           'variables': {k: str(v) for k, v in values.items()}}, str(result))
    return None


_COMPARE = {'is less than or equal to': '<=', 'is greater than or equal to': '>=',
            'is less than': '<', 'is greater than': '>', 'is equal to': '=='}
_SENTENCE = re.compile(r'\(([A-Z][\w \'’,-]{3,180}\.)\)')


def _possibilities(truth, unique, fixed=None):
    """Ask which choices can be the sole true one under a *shared* assignment.

    Simplified formulae contain only generated proposition labels and connectives.
    A bit in a truth table represents one valuation, never a probability estimate.
    """
    labels = sorted(set(re.findall(r'\bP\d+\b', ' '.join(v for v in truth.values() if type(v) is str))))
    if len(labels) > 14:
        return None
    full, masks = truth_masks(labels)

    def table(node):
        if isinstance(node, str):
            return masks[node]
        kind, op, first, *rest = node
        if kind == 'unary' and op == 'not':
            return full ^ table(first)
        if kind == 'binary' and op in (('and',), ('or',)):
            a, b = table(first), table(rest[0])
            return a & b if op == ('and',) else a | b
        raise ValueError('Expected a Boolean formula')

    seen = multiple = 0
    by_label = {}
    for name, expr in truth.items():
        checkpoint()
        if type(expr) is bool:
            mask = full if expr else 0
        else:
            mask = table(_Reader(expr, ()).read())
            if mask in (0, full):
                truth[name] = bool(mask)
        by_label[name] = mask
        multiple |= mask & seen
        seen |= mask
    valid = seen & ~multiple if unique else full
    for label, state in (fixed or {}).items():
        valid &= masks[label] if state else full ^ masks[label]
    return [k for k, mask in by_label.items() if mask & valid]


def logic(text):
    if not re.search(r'(?i)\b(?:true|false|boolean)\b', text):
        return None
    options = re.findall(r'(?m)^\(([A-Z])\)[ \t]+([^\n]{1,6000})$', text)
    if not 2 <= len(options) == len(dict(options)) <= 20 or len(options) != len(re.findall(r'(?m)^\([A-Z]\)', text)):
        return None
    ev = _Evaluator()
    premises = {}
    values = {'True': True, 'False': False, 'true': True, 'false': False}
    truth = {}

    def premise(match):
        label = premises.setdefault(match[1], 'P' + str(len(premises)+1))
        values[label] = label
        return '(' + label + ')'

    for name, expr in options:
        if re.search(r'\bP\d+\b', expr):
            return None
        expr = _SENTENCE.sub(premise, expr)
        for phrase, op in _COMPARE.items():
            expr = expr.replace(phrase, op)
        truth[name] = _logical(ev.run(ev.read(expr), values))
    unique = bool(re.search(r'(?<!not )\b(?:only|exactly) one (?:of them )?(?:evaluates to|is) true\b', text, re.I))
    possible = _possibilities(truth, unique)
    facts = {'truth': truth, 'unique_true_given': unique}
    if unique and possible is not None:
        facts['possible_sole_true'] = possible
    value = '(' + possible[0] + ')' if unique and possible and len(possible) == 1 else None
    used = set(re.findall(r'\bP\d+\b', str(truth)))
    facts['unknown'] = {label: phrase for phrase, label in premises.items() if label in used}
    if value is None and unique and possible and len(possible) > 1 and facts['unknown']:
        from . import places
        if places.permitted(text):
            certain = {k: flag for k, s in facts['unknown'].items() if (flag := places.capital(s)) is not None}
            # Keep the purely symbolic answer intact. Only the opt-in prediction
            # path may use this extra assumption about what the statements mean.
            if certain and len(choices := _possibilities(truth.copy(), unique, certain)) == 1:
                facts.update(assumption=places.SOURCE, geographic_evidence=certain,
                             inductive_prediction='(' + choices[0] + ')')
    return Calculation('reduce Boolean expressions', facts, value)
