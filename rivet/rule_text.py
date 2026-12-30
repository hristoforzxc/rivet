"""Parse numbered English implications without turning missing premises into negations."""

from decimal import Decimal
from fractions import Fraction
import re

from .calculation import Calculation, checkpoint
from .conversion import unit_scale
from .quantities import category
from .rulebook import Fact, Rule, resolve


# Only paraphrases that preserve both argument roles and the polarity of an action.
_SAME = (
    ('a photograph of', 'a photo of'),
    ('one of the pieces in its possession', 'one of its pieces'),
    ('one of the weapons of', 'a weapon from'),
    ('one castle for', 'a castle for'),
    ('the castle that belongs to', 'the castle of'),
    ('a square that belongs to', 'a square of'),
    ('the houses that are occupied by', 'the houses occupied by'),
    ('the company whose owner is', 'the company owned by'),
    ('the wall constructed by', 'the wall built by'),
    ('the companionship of', 'the company of'),
    ('the cards that she has', 'her cards'),
    ('the king (i.e. the most important piece)', 'the king'),
    ('inside the pool located besides', 'in the pool next to'),
    ('close to the green fields', 'near the green fields'),
    ('something that is supposed to be a secret to', 'a secret to'),
    ('some $$$ to', 'money to'),
    ('to persuade', 'to convince'),
)
_MODIFIER = re.compile(r'^(?:(?:also |unquestionably |definitely |surely |, surely, )|'
                       r'(?:will|does|should)(?:, without hesitation,|, surely,)? |is going to )+')
_PARTICLE = re.compile(r'(?:,? too|,? undoubtedly|,? without a doubt| unavoidably| with no doubts| for sure|'
                       r' \(this may or may not be problematic\))$')
_SINGULAR = {'has': 'have', 'is': 'be', 'does': 'do', 'goes': 'go', 'was': 'was'}


def _action(phrase):
    phrase = _MODIFIER.sub('', _PARTICLE.sub('', phrase))
    if sale := re.fullmatch(r'(?:(did not) (?:buy|purchase)|(?:bought|purchased)) (.+)', phrase):
        if re.fullmatch(r'(?:an?|the|some) [\w -]{1,60}', sale[2]) and not re.search(
                r'\b(?:unless|either|except|perhaps|maybe|or|nor|never|not|whenever|then|if|and)\b', sale[2]):
            return 'purchased ' + sale[2], not sale[1]
    negative = re.match(r'(?:not |never |is not going to )', phrase)
    if negative:
        phrase = phrase[negative.end():]
    elif phrase.startswith('is not '):
        negative = True
        phrase = 'is ' + phrase[7:]
    if place := re.fullmatch(r'(?:is|be) in ([\w -]{1,64}) at the moment', phrase):
        phrase = 'be currently in ' + place[1]
    if re.fullmatch(r'has \w+ friends? that (?:is|are) \w+ and \w+ friends? that (?:is|are) not', phrase):
        return 'have ' + phrase[4:], not negative
    if not phrase or re.search(r'\b(?:unless|either|except|perhaps|maybe|or|nor|never|not|whenever|then|if)\b', phrase):
        raise ValueError('Unsupported qualification')
    verb, gap, obj = phrase.partition(' ')
    if not re.fullmatch(r'[a-z]{2,32}', verb):
        raise ValueError('Invalid action')
    if verb in _SINGULAR:
        verb = _SINGULAR[verb]
    elif verb.endswith('ies'):
        verb = verb[:-3] + 'y'
    elif verb.endswith(('ches', 'shes', 'sses', 'xes', 'zzes')):
        verb = verb[:-2]
    elif verb.endswith('s') and not verb.endswith('ss'):
        verb = verb[:-1]
    return verb + gap + obj, not negative


def _split(text, names, default=None):
    text = text.removeprefix('that ').removeprefix('the ')
    if re.match(r'(?:perhaps|maybe|not|unless|never|either|possibly|if)\b', text):
        raise ValueError('Ambiguous subject')
    if text.startswith(('something ', 'someone ', 'anyone ')):
        return '*', text.partition(' ')[2]
    if text.startswith(('it ', 'they ')) and default:
        return default, text.partition(' ')[2]
    if text.startswith(('it ', 'they ')):
        raise ValueError('Unbound pronoun')
    if text.startswith('"') and (m := re.fullmatch(r'"([\w -]{1,48})" (.+)', text)):
        return m[1], m[2]
    for name in names:
        if text.startswith(name + ' '):
            return name, text[len(name)+1:]
    who, gap, phrase = text.partition(' ')
    if not gap or not re.fullmatch(r"[\w'-]{1,48}", who):
        raise ValueError('Missing subject')
    return who, phrase


def _sentence(text, names, default=None):
    who, predicate = _split(text, names, default)
    return Fact(who, *_action(predicate))


# Different surface forms map to the same two strings: antecedent(s), conclusion.
_IMPLICATIONS = tuple(map(re.compile, (
    r'if (.+?),? then(?:, (?:inevitably|necessarily|therefore),)? (.+)',
    r'from observing that (.+?), one can conclude (?:the following: |that )(.+)',
    r'there exists an? (?:animal|person|object) which (.+?)\? then,? (.+)',
    r'if you are positive that (?:you saw )?(.+?), you can be certain that (.+)',
    r'if you see that (.+?), what can you certainly conclude\? you can conclude that (.+)',
    r'are you certain that (.+?)\? then you can also be certain that (.+)',
    r'be careful when (.+?) because in this case (.+)',
)))
_VARIABLE = re.compile(r'^(?:an? (?:animal|person|object)|one (?:animal|person|object)|'
                       r'one of the (?:animals|people|objects)|something|someone|anyone) ')
_ANY = re.compile(r'^(?:at least one (?:animal|person|object)|there is evidence that one '
                  r'(?:animal|person|object), no matter which one,) ')
_AND = re.compile(r' (?:and(?: also(?: at the same time)?| additionally)?|but) (?:it |2\) |secondly )?')


def _parts(line):
    if match := re.fullmatch(r'(?:regarding|here is an important piece of information about) the (.+?)[,:] '
                             r'if it (.+?),? then (?:we can conclude that )?it (.+)', line):
        name, body, head = match.groups()
        return 'the ' + name + ' ' + body, 'the ' + name + ' ' + head
    if match := re.fullmatch(r'(.+?) if it \(the (.+?)\) (.+)', line):
        if not match[1].startswith('the ' + match[2] + ' '):
            raise ValueError('Ambiguous pronoun')
        return 'the ' + match[2] + ' ' + match[3], match[1]
    if match := re.fullmatch(r'for the (.+?), if (?:the belief is that |you have two pieces of evidence 1\) )'
                             r'(.+?), then you can add (?:that )?(.+) to your conclusions', line):
        return match[2], match[3].strip('"')
    if match := re.fullmatch(r'in order to conclude that (.+?), two pieces of evidence are required: firstly (.+)', line):
        return match[2], match[1]
    if line.startswith('the living creature that '):
        left, sep, right = line.partition(' will ')
        if sep:
            return 'something ' + left.removeprefix('the living creature that '), 'it will ' + right
    if match := re.fullmatch(r'(.+?)(?:, in the case where | whenever )(.+)', line):
        return match[2], match[1]
    line = line.removeprefix('one of the rules of the game is that ').removeprefix('this is a basic rule: ')
    for pattern in _IMPLICATIONS:
        if match := pattern.fullmatch(line):
            body, head = match.groups()
            if line.startswith('there exists '):
                body = 'at least one object ' + body
            if head.startswith('the conclusion that ') and head.endswith(' follows immediately and effectively'):
                head = head.removeprefix('the conclusion that ').removesuffix(' follows immediately and effectively').strip('"')
            return body, head
    raise ValueError('Unrecognized implication')


def _clause(number, line, names):
    body, head = _parts(line)
    head = re.sub(r'^(?:the same animal|that animal|this animal|that person|the same person) ', 'it ', head)
    if variable := _ANY.match(body) or _VARIABLE.match(body):
        predicates = _AND.split(body[variable.end():])
        requires = tuple(Fact('*', *_action(x)) for x in predicates)
        then = _sentence(head, names, '*')
    else:
        parts = re.split(r' (?:and|but|however) (?:2\) |secondly )?(?=(?:the |that )(?![\w -]+ combined$))', body)
        requires = tuple(_sentence(x, names) for x in parts)
        then = _sentence(head, names, requires[0].subject if len(parts) == 1 else None)
    if len(requires) > 6 or (len(requires) > 1 and head.startswith('it ') and requires[0].subject != '*'):
        raise ValueError('Ambiguous compound implication')
    return Rule(number, requires, then)


_RULE = re.compile(r'\brule\s*(\d{1,4}): ')
_PREFERENCE = re.compile(r'rule\s*(\d{1,4}) is preferred over rule\s*(\d{1,4})\.')


def _parse(text, *, positions=None):
    first = _RULE.search(text)
    if not first:
        raise ValueError('No numbered implications')
    start, tail = text[:first.start()].strip(), text[first.start():]
    match = re.fullmatch(r'(?:.*?\b(?:current state|initial facts|facts)(?: of the game)?(?: is as follows\.|:)) '
                         r'(.+?) (?:and the rules of the game are as follows\.|rules:)', start)
    if not match:
        raise ValueError('No initial facts')
    state = match[1]
    rules, sep, query = tail.partition(' a rule is only applicable if ')
    if sep:
        query = query.partition('truth value of the statement, ')[2]
    else:
        rules, sep, query = tail.partition(' query: ')
    if not sep or not query.startswith('does ') or '?' not in query:
        raise ValueError('No proposition')
    query = query[5:].split('?', 1)[0]
    labels = _RULE.split(rules)[1:]
    if not labels or len(labels) > 256:
        raise ValueError('Rule limit')
    preferences = set()
    if pref := _PREFERENCE.search(labels[-1]):
        labels[-1], priorities = labels[-1][:pref.start()], labels[-1][pref.start():]
        if _PREFERENCE.sub('', priorities).strip():
            raise ValueError('Unknown preference')
        preferences = {(int(a), int(b)) for a, b in _PREFERENCE.findall(priorities)}
    names = set(re.findall(r'\(the ([\w-]+ [\w-]+)\)', text))
    names.update(re.findall(r'\bthe ([\w-]+ (?!definitely |unquestionably )[\w-]+)(?= (?:will |does |is named |has a card |is currently ))', text))
    # An object repeated as a multi-word subject can disambiguate the action boundary.
    names.update(re.findall(r'\b(?:of|to|with|at|for|by|from) the ([\w-]+ [\w-]+)(?=[.,?])', text))
    names.update(re.findall(r'(?:regarding|information about) the ([\w-]+ [\w-]+)[,:] if it', text))
    names = sorted(names, key=lambda x: (-len(x), x))
    facts = set()
    for number, sentence in enumerate(state.removesuffix('.').split('. '), 1):
        action, *rest = re.split(r', (?:and )?', sentence)
        item = _sentence(action, names)
        facts.add(item)
        if positions is not None:
            positions.setdefault(item.subject, []).append(number)
        for extra in rest:
            facts.add(Fact(item.subject, *_action(extra)))
    clauses = []
    for index, line in zip(labels[::2], labels[1::2]):
        checkpoint()
        if not line.strip().endswith('.') or len(line) > 600:
            raise ValueError('Incomplete implication')
        clauses.append(_clause(int(index), line.strip()[:-1], names))
    return facts, clauses, preferences, _sentence(query, names)


_NUMBERS = ('zero one two three four five six seven eight nine ten eleven twelve '
            'thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty').split()
_VALUE = {name: n for n, name in enumerate(_NUMBERS)}


def _number(value):
    return int(value) if value.isdecimal() and len(value) <= 6 else _VALUE.get(value)


def _only(facts, who, pattern):
    hits = [m[1] for x in facts if x.subject == who and x.positive and (m := re.fullmatch(pattern, x.predicate))]
    return hits[0] if len(hits) == 1 else None


def _age(raw):
    """Keep elapsed days and calendar months on separate axes."""
    if raw and (match := re.fullmatch(r'(\w+)( and a half)? (year|month|week|day)s?', raw)):
        value = _number(match[1])
        if value is not None:
            n = value + (0.5 if match[2] else 0)
            if match[3] in ('year', 'month'):
                return 'month', n * (12 if match[3] == 'year' else 1)
            return 'day', n * (7 if match[3] == 'week' else 1)
    return None


def _compare_age(actual, target, relation):
    if actual[0] == target[0]:
        return actual[1] > target[1] if relation == 'more' else actual[1] < target[1]
    days, months = (actual[1], target[1]) if actual[0] == 'day' else (target[1], actual[1])
    if days < 28 * months or days > 31 * months:
        older = (days > 31 * months) == (actual[0] == 'day')
        return older == (relation == 'more')
    return None


def _fits(facts, who, name, box):
    sides = sorted(Decimal(x) for x in box.split(' x '))
    if min(sides) <= 0:
        return None
    size = r'(\d{1,6}(?:\.\d{1,6})?) inches'
    if len(sides) == 3:
        diameter = _only(facts, who, rf'have a {name} with a diameter of ' + size)
        radius = _only(facts, who, rf'have a {name} with a radius of ' + size)
        if bool(diameter) ^ bool(radius):
            width = Decimal(diameter) if diameter else Decimal(radius) * 2
            if width > 0:
                return width <= sides[0]
    if len(sides) == 2:
        flat = _only(facts, who, rf'have a (\d{{1,6}} x \d{{1,6}}) inches {name}')
        if flat:
            dims = sorted(Decimal(n) for n in flat.split(' x '))
            if min(dims) > 0 and all(a <= b for a, b in zip(dims, sides)):
                return True
            if dims[0] > sides[0] or sum(x*x for x in dims) > sum(s*s for s in sides):
                return False
    return None


_RELATIONS = {'more than': '>', 'greater than': '>', 'over': '>', 'fewer than': '<',
              'less than': '<', 'under': '<', 'at most': '<=', 'no more than': '<=',
              'at least': '>=', 'no fewer than': '>=', 'exactly': '='}
_BOUND = '(?:' + '|'.join(sorted(_RELATIONS, key=len, reverse=True)) + ')'
_COUNT = re.compile(r'have (?:(' + _BOUND + r') )?(\w+) ([a-z]{2,30})')
_SIZE = re.compile(r'(weigh|last|measure|be) (?:(' + _BOUND + r') )?'
                   r'(\d{1,12}(?:[./]\d{1,8})?) ([a-z]{1,24})( long| tall| wide| high| deep| old)?')


def _interval(op, n, *, discrete=False):
    """(Lower, closed, upper, closed). All supported quantities are nonnegative."""
    if op == '=':
        return n, True, n, True
    if op in ('>', '>='):
        return n + int(discrete and op == '>'), discrete or op == '>=', None, False
    return 0, True, n - int(discrete and op == '<'), discrete or op == '<='


def _intersect(left, right):
    a, ac, b, bc = left
    c, cc, d, dc = right
    if c > a or c == a and not cc:
        a, ac = c, cc
    if d is not None and (b is None or d < b or d == b and not dc):
        b, bc = d, dc
    if b is not None and (a > b or a == b and not (ac and bc)):
        return None
    return a, ac, b, bc


_IRREGULAR = {'people': 'person', 'men': 'man', 'women': 'woman', 'teeth': 'tooth', 'feet': 'foot',
              'mice': 'mouse', 'geese': 'goose', 'children': 'child', 'buses': 'bus', 'leaves': 'leaf'}
_PRESERVE = {'news', 'series', 'species', 'axes', 'bases', 'gas', 'lens', 'dice'}


def _noun(word):
    """Use a small set of reversible inflections. Leave ambiguous plurals intact."""
    if word in _IRREGULAR:
        return _IRREGULAR[word]
    if word in _PRESERVE or word.endswith(('ss', 'us', 'is')):
        return word
    if word.endswith(('ches', 'shes', 'sses', 'xes', 'zzes')):
        return word[:-2]
    if len(word) > 3 and word.endswith('ies'):
        return word[:-3] + 'y'
    return word.removesuffix('s')


def _measure(predicate):
    """Map one explicit count or physical measurement to its own semantic axis."""
    if m := _COUNT.fullmatch(predicate):
        n = 0 if m[2] == 'no' and not m[1] else _number(m[2])
        if n is not None:
            return ('count', _noun(m[3])), _RELATIONS.get(m[1], '='), n
    if (m := _SIZE.fullmatch(predicate)) and (scale_info := unit_scale(m[4])):
        verb, relation, number, unit, suffix = m.groups()
        dimension, scale = scale_info
        expected = {'weigh': 'mass', 'last': 'time'}.get(verb)
        if expected and (suffix or dimension != expected):
            return None
        if verb == 'be' and not suffix:
            return None
        if suffix and dimension not in ({'time'} if suffix == ' old' else
                                        {'time', 'length'} if suffix == ' long' else {'length'}):
            return None
        return (verb, suffix, dimension), _RELATIONS.get(relation, '='), Fraction(number) * scale
    return None


_INVERSE = {'<': ('>=',), '<=': ('>',), '>': ('<=',), '>=': ('<',), '=': ('<', '>')}


def _observations(facts):
    """Index each subject and dimension once, before literal fact matching can skip it."""
    bounds = {}
    for fact in facts:
        checkpoint()
        if (known := _measure(fact.predicate)) is None:
            continue
        axis, op, n = known
        key = fact.subject, axis
        prior = bounds.get(key, ((0, True, None, False),))
        # Negating equality makes two disjoint regions. Keep the hole, including
        # both endpoints on a discrete axis, irrespective of premise order.
        choices = (op,) if fact.positive else _INVERSE[op]
        regions = [_interval(x, n, discrete=axis[0] == 'count') for x in choices]
        current = tuple(span for old in prior for region in regions if (span := _intersect(old, region)))
        if not current:
            raise ValueError('Inconsistent measurement bounds')
        if len(current) > 128:
            raise ValueError('Too many disjoint measurement intervals')
        bounds[key] = current
    return bounds


def _compare_bounds(bounds, who, predicate):
    if (goal := _measure(predicate)) is None:
        return None
    key, op, n = goal
    if regions := bounds.get((who, key)):
        target = _interval(op, n, discrete=key[0] == 'count')
        common = tuple(_intersect(region, target) for region in regions)
        if not any(common):
            return False
        if common == regions:
            return True
    return None


_INITIALS = re.compile(r"have a name whose first letter is the same as the first letter of the ([\w -]+)'s name")
_WEALTH = re.compile(r'have more money than the ([\w-]+(?: [\w-]+)?)(?: and the ([\w-]+(?: [\w-]+)?) combined)?')


def _comparison(facts, item, bounds):
    """Evaluate comparisons without rounding uncertain dates to a fixed month length."""
    who, predicate = item.subject, item.predicate
    if (decision := _compare_bounds(bounds, who, predicate)) is not None:
        return decision
    if m := re.fullmatch(r'be (more|less) than (.+) old', predicate):
        ages = [_only(facts, who, pattern) for pattern in (r'be (.+) old', r'was born (.+) ago')]
        ages = {_age(age) for age in ages if age}
        target = _age(m[2])
        if target is not None and len(ages) == 1 and None not in ages:
            return _compare_age(ages.pop(), target, m[1])
    side = r'\d{1,6}(?:\.\d{1,6})?'
    if m := re.fullmatch(rf'have a (\w+) that fits in a ({side}(?: x {side}){{1,2}}) inches box', predicate):
        return _fits(facts, who, m[1], m[2])
    if m := _INITIALS.fullmatch(predicate):
        names = [_only(facts, x, r'be named (\w+)') for x in (who, m[1])]
        if all(names):
            return names[0][0] == names[1][0]
    if m := re.fullmatch(r'have a (\w+) whose color starts with the letter "(\w)"', predicate):
        color = _only(facts, who, rf'have a {m[1]} that is (\w+) in color')
        if color:
            return color.startswith(m[2])
    if m := _WEALTH.fullmatch(predicate):
        owners = [who] + [value for value in m.groups() if value]
        amounts = [_only(facts, name, r'have (\d{1,10}) dollars?') for name in owners]
        if all(amounts) and len(set(owners)) == len(owners):
            return int(amounts[0]) > sum(map(int, amounts[1:]))
    if m := re.fullmatch(r'have (more|fewer|less) than (\w+) (\w+)', predicate):
        noun = re.escape(_noun(m[3])) + 's?'
        n = _number(m[2])
        pair = _only(facts, who, rf'have (\w+ {noun} that (?:is|are) \w+ and \w+ {noun} that (?:is|are) not)')
        if n is not None and pair and (who, ('count', _noun(m[3]))) not in bounds:
            counts = [_number(side.split()[0]) for side in pair.split(' and ')]
            if None not in counts:
                return sum(counts) > n if m[1] == 'more' else sum(counts) < n
    return None


_OCCUPATIONS = {
    'education': ('teacher', 'schoolteacher', 'teaching assistant', 'teacher assistant', 'math teacher',
                  'elementary school teacher', 'high school teacher', 'school principal', 'university professor'),
    'agriculture': ('farmer', 'farm worker', 'agricultural worker', 'dairy farmer', 'agronomist'),
    'healthcare': ('doctor', 'physician', 'surgeon', 'nurse', 'pediatrician', 'dentist', 'physiotherapist'),
    'computer science and engineering': ('software engineer', 'software developer', 'programmer',
                                         'computer engineer', 'computer scientist', 'web developer'),
}
_SECTOR = {name: sector for sector, names in _OCCUPATIONS.items() for name in names}
_GREENS = {'arugula', 'chard', 'kale', 'spinach', 'lettuce', 'romaine lettuce', 'watercress', 'bok choy',
           'swiss chard', 'collard greens', 'mustard greens', 'baby spinach'}
_GROUPS = {'musical instruments': 'a musical instrument', 'fruits': 'a fruit', 'cars': 'a car',
           'animals/insects': 'an animal', 'mobiles': 'a phone'}


def _generalize(predicate):
    """One-way implications from positive assertions, never their converses."""
    if role := re.fullmatch(r'be an? ([a-z ]{2,48})', predicate):
        if field := _SECTOR.get(role[1]):
            yield 'work in ' + field
    elif item := re.fullmatch(r'have (?:an?|some) ([a-z -]{2,48})', predicate):
        noun = item[1]
        if noun in _GREENS:
            yield 'have a leafy green vegetable'
        # A bare noun is sufficient here. A modifier can change the meaning
        # entirely (a picture of a violin, a toy piano, a stuffed animal).
        if ' ' not in noun and noun not in {'date', 'seal', 'organ', 'keyboard', 'horn', 'mouse', 'bat'}:
            if kind := category(noun):
                yield 'have ' + _GROUPS[kind]
    elif action := re.fullmatch(r'assassinated (the [a-z -]{1,48})', predicate):
        yield 'killed ' + action[1]
    elif re.fullmatch(r'reduced (?:his|her|their) work hours recently', predicate):
        yield 'work fewer hours than before'


def _general_facts(facts, rules, question):
    wanted = {premise.predicate for rule in rules for premise in rule.requires} | {question.predicate}
    extra = set()
    for fact in facts:
        checkpoint()
        if fact.positive:
            extra.update(Fact(fact.subject, implied) for implied in _generalize(fact.predicate) if implied in wanted)
    return extra


_TOPICS = (
    (r'be currently in .+', r'^(?:(?:be|was|remain|work|study|walk|stand|sit|run|sleep) '
                           r'(?:(?:currently|now|still|already|physically|temporarily|presently|located) )*'
                           r'(?:in|at|near|from|inside|outside|abroad)|have been|live|stay|visit|travel|reside|'
                           r'arrive|move|fly|drive|return|go|leave|land|depart)\b'),
    (r'work in .+', r'^(?:be an? |work |teach\b)|\b(?:job|employed|occupation|career|profession)\b'),
    (r'work (?:more|fewer|less) hours .+', r'\b(?:work|hours?|shift|overtime|schedule|part-time|full-time)\b'),
    (r'own .+', r'\b(?:own|have|possess|bought|purchased|received|inherited|acquired|property|belongs?)\b'),
    (r'have a (?:high|low) salary', r'\b(?:salary|pay|paid|earn|earned|wages?|income|job|dollars?|euros?)\b'),
    (r'have (?:more|less) money than .+', r'\b(?:money|cash|earn|savings?|wealth|coins?|bills?|dollars?|euros?|'
                                         r'pounds?|yen|pesos?|rupees?)\b|\d|[$€£¥]'),
    (r'have a name whose first letter .+', r'\b(?:name|named|called|known as|go by|initials?)\b'),
)


def _support_pattern(predicate):
    if result := _measure(predicate):
        if result[0][0] != 'count':
            return None
        noun = result[0][1]
    elif m := re.fullmatch(r'purchased (?:an?|the|some) (?:[\w-]+ ){0,6}([\w-]+)', predicate):
        return re.compile(r'\b(?:bought|purchased|paid for|ordered|spent|acquired|bidding|bid for)\b.*\b'
                          + re.escape(m[1]) + r's?\b')
    elif m := re.fullmatch(r'have an? (\w+) (?:that fits in a [\d. x]+ inches box|whose colou?r .+|with a primary colou?r)',
                           predicate):
        noun = m[1]
    else:
        return next((re.compile(topic) for pattern, topic in _TOPICS if re.fullmatch(pattern, predicate)), None)
    return re.compile(r'\b' + re.escape(noun) + r's?\b')


def _missing_support(facts, conclusions, item):
    """Under an explicit evidence requirement, silence blocks a proof of either sign.

    A related observation merely keeps a premise open for interpretation. It
    cannot by itself prove it. Include potential consequences for this owner.
    """
    mention = _support_pattern(item.predicate)
    if mention is None:
        return False

    def relevant(predicate):
        if not mention.search(predicate):
            return False
        if item.predicate.startswith('work in '):
            # A known occupational title supports its own field. In a proof
            # requiring evidence it supplies no premise of either sign about
            # another field. Unknown titles may still need interpretation.
            target = item.predicate[8:]
            role = re.fullmatch(r'be an? ([a-z ]{2,48})', predicate)
            if role and role[1] in _SECTOR:
                return _SECTOR[role[1]] == target or target not in _OCCUPATIONS
            if predicate.startswith('work in ') and predicate[8:] in _OCCUPATIONS:
                return predicate[8:] == target or target not in _OCCUPATIONS
            if re.fullmatch(r'work (?:fewer|more|less) hours than before', predicate):
                return False
        if item.predicate.startswith('own '):
            # A tally of friends or cash is not evidence of other property.
            if re.fullmatch(r'have \w+ (?:friends?|dollars?|euros?|pounds?)', predicate):
                return bool(re.search(r'\b(?:cash|money|friends?|dollars?|euros?|pounds?|currency)\b', item.predicate))
            if obj := re.fullmatch(r'have an? (\w+) that is \w+ in colou?r', predicate):
                return bool(set(item.predicate.split()) & {obj[1], 'something', 'property', 'item', 'object'})
        return True

    owners = {item.subject}
    if match := _INITIALS.fullmatch(item.predicate) or _WEALTH.fullmatch(item.predicate):
        owners.update(who for who in match.groups() if who)
    return any(not (any(f.subject == who and relevant(f.predicate) for f in facts)
                    or any(f.subject in (who, '*') and relevant(f.predicate) for f in conclusions))
               for who in owners)


def _leaves(facts, rules, question, *, require_support=False):
    """Separate measurements and unresolved contextual premises from ordinary play actions."""
    external = {}
    facts.update(_general_facts(facts, rules, question))
    bounds = _observations(facts)
    conclusions = {c.conclusion for c in rules}
    heads = {(c.subject, c.predicate) for c in conclusions}
    measurements = set()
    # Directly comparable attributes are single valued. Do not generalize
    # failed existential tests (one oversized item does not rule out another).
    if _INITIALS.fullmatch(question.predicate) or _WEALTH.fullmatch(question.predicate):
        direct = _comparison(facts, question, bounds)
    else:
        direct = _compare_bounds(bounds, question.subject, question.predicate)
    if direct is not None:
        measurements.add(Fact(question.subject, question.predicate, direct))
    names = {x.subject for x in facts}
    grounded = set()
    for c in rules:
        for item in c.requires:
            checkpoint()
            if (item in facts or item.opposite() in facts
                    or item.predicate.split()[0] not in {'be', 'have', 'work', 'own', 'took', 'created',
                                                       'purchased', 'killed', 'weigh', 'last', 'measure'}):
                continue
            if item.subject == '*':
                if item not in grounded and _measure(item.predicate):
                    grounded.add(item)
                    if len(grounded) * len(names) > 2048:
                        raise ValueError('Measurement grounding limit')
                    for name in names:
                        checkpoint()
                        bound = item.bind(name)
                        if bound not in facts and bound.opposite() not in facts:
                            if _compare_bounds(bounds, name, item.predicate) == item.positive:
                                measurements.add(bound)
                continue
            result = _comparison(facts, item, bounds)
            if result is None:
                # A rule for this owner can supply the premise. A rule about a
                # different owner cannot erase a missing or measured premise.
                if (item.subject, item.predicate) in heads or ('*', item.predicate) in heads:
                    continue
                if not require_support or not _missing_support(facts, conclusions, item):
                    external.setdefault(item, []).append(c.number)
            elif result == item.positive:
                measurements.add(item)
    facts.update(measurements)
    return external


def _render(tree, external, rules, positions):
    if isinstance(tree, str):
        return tree
    item, yes, no = tree
    related = sorted(set(external[item]))
    branch = {'premise_of_rules': related}
    first = rules[related[0]]
    if len(first.requires) > 1:
        branch['premise_in_first_rule'] = first.requires.index(item) + 1
    # Refer back to the input by number. Do not duplicate user text or count
    # any of the facts inferred during evaluation as an original observation.
    if item.subject in positions:
        branch['initial_sentences_about_subject'] = positions[item.subject][:12]
    if not item.positive:
        branch['needs_explicit_negative_support'] = True
    branch['if_provable'] = _render(yes, external, rules, positions)
    branch['otherwise'] = _render(no, external, rules, positions)
    return branch


def _proof(text, used=None):
    text = ' '.join(text.casefold().split())
    if not all(re.search(rf'\b{word}\b', text) for word in ('proved', 'disproved', 'unknown')):
        raise ValueError('Missing verdict labels')
    for before, after in _SAME:
        text = text.replace(before, after)
    positions = {}
    facts, rules, priorities, question = _parse(text, positions=positions)
    source = frozenset(facts), rules, priorities, question
    require_support = bool(re.search(r'\b(?:all (?:of )?(?:its |the )?(?:antecedents|premises) '
                                     r'(?:can|must) be (?:proved|proven)|use only the stated facts)\b', text))
    external = _leaves(facts, rules, question, require_support=require_support)
    decision = resolve(facts, rules, priorities, question, external, used)
    details = {'rules': len(rules), 'priorities': len(priorities)}
    if not isinstance(decision, str):
        details['instruction'] = ('Check each indicated premise against the initial facts. Count sentences '
                                  'from 1 after the facts heading. Verify both the subject and the predicate. '
                                  'Follow if_provable only with support. Missing evidence does not prove a negative.')
        details['cases'] = _render(decision, external, {r.number: r for r in rules}, positions)
        from . import rule_context
        if hint := rule_context.prediction(decision, source, text):
            details.update(hint)
        return source, decision, Calculation('conditional rule inference', details)
    return source, decision, Calculation('prioritized rule inference', details, decision)


def infer(text):
    if not re.search(r'\brule\s*\d{1,4}:', text, re.I) or not re.search(r'\bdoes\b', text, re.I):
        return None
    return _proof(text)[2]


_LABEL = re.compile(r'\brule\s*(\d{1,4}):\s+', re.I)
_AFTER_RULES = re.compile(r'\s+(?:a rule is only applicable if\b|query:)', re.I)
_PRIORITY = re.compile(_PREFERENCE.pattern, re.I)
_ADDITIONAL = re.compile(r'\b(?:count|list|describe|identify|enumerate|summarize|preserve|copy|repeat|include|'
                         r'omit|ignore|retain|quote|display|print|how many|number of|verbatim|without removing)\b', re.I)
_EXTRA_SENTENCE = re.compile(r'(?<!\bi\.e)(?<!\be\.g)\.(?:\s|$)|[!;{}<>]|\n[ \t]*\n|'
                             r'\?(?!\s+(?:then\b|you can conclude\b))', re.I)


def project(text, original):
    """Keep every viable grounded proof and counterproof. Re-prove before use."""
    if _ADDITIONAL.search(text):
        return None
    keep = set()
    source, tree, item = _proof(text, keep)
    facts, rules, priorities, question = source
    if original != item or isinstance(tree, str):
        return None
    sections = list(_LABEL.finditer(text))
    if not keep or len(keep) == len(rules) or [int(m[1]) for m in sections] != [r.number for r in rules]:
        return None
    end = _AFTER_RULES.search(text, sections[-1].end())
    if not end:
        return None
    edges = list(_PRIORITY.finditer(text, sections[-1].end(), end.start()))
    if {(int(m[1]), int(m[2])) for m in edges} != priorities:
        return None
    stop = edges[0].start() if edges else end.start()
    pieces = [text[:sections[0].start()].rstrip()]
    for i, label in enumerate(sections):
        next_rule = sections[i + 1].start() if i + 1 < len(sections) else stop
        raw = text[label.start():next_rule].rstrip()
        if int(label[1]) in keep:
            pieces.append(raw)
        elif _EXTRA_SENTENCE.search(raw[:-1]):
            return None
    edges_kept = {(a, b) for a, b in priorities if a in keep and b in keep}
    pieces.extend(m[0] for m in edges if (int(m[1]), int(m[2])) in edges_kept)
    short = ' '.join(pieces) + text[end.start():]
    if len(text) - len(short) < max(500, len(text) // 5):
        return None
    # Removing disconnected words can still change subject boundaries, lexical
    # implications or supporting evidence. Compare the actual signed facts
    # and all conditional branches, not just the final short-answer label.
    replay, decision, reduced = _proof(short)
    if replay != (facts, [r for r in rules if r.number in keep], edges_kept, question) or decision != tree:
        return None
    # An unused rule can still invalidate a contextual assumption, for instance
    # by changing a person's location. Projection must preserve that uncertainty.
    for key in ('assumption', 'inductive_prediction'):
        if item.facts.get(key) != reduced.facts.get(key):
            return None
    return short, reduced
