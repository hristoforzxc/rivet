"""Detect separate response slots only when their labels and delimiter are explicit."""

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Groups:
    options: tuple[str, ...]
    binary: bool = False
    independent: bool = False

    def guidance(self):
        count = len(self.options)
        if self.binary:
            scope = 'independently' if self.independent else 'under the stated joint constraints'
            return (f'Classify each of the {count} numbered items {scope}. Check the polarity '
                    'of 0 and 1 against the given definitions. Return one digit per item in order, '
                    'separated by commas. Examples illustrate format only.')
        return (f'Answer each of the {count} questions separately. Reset the option letters for each '
                'question. Test each choice against that question alone, including exceptions. '
                'Concatenate selected letters in display order within a group and separate groups '
                'by commas. Examples illustrate format only.')

    def issues(self, response):
        parts = [part.strip() for part in response.split(',')]
        if len(parts) != len(self.options):
            return [f'expected {len(self.options)} comma-separated groups, got {len(parts)}']
        for i, (part, allowed) in enumerate(zip(parts, self.options), 1):
            if self.binary and part not in ('0', '1'):
                return [f'group {i} needs a single binary label']
            if not part or len(part) > len(allowed) or len(set(part)) != len(part) or set(part) - set(allowed):
                return [f'group {i} needs distinct concatenated choices from {allowed}']
        return []

    def reconcile(self, readings, reviewed):
        """Keep two matching independent labels. Leave disputed positions to the reviewer."""
        if not self.independent or self.issues(reviewed):
            return reviewed
        left, right = readings
        if self.issues(','.join(left)) or self.issues(','.join(right)):
            return reviewed
        fields = iter(zip(left, right, strict=True))

        def resolve(match):
            a, b = next(fields)
            return a if a == b else match[0]

        # Preserve spaces, newlines and delimiters of the requested presentation.
        return re.sub(r'[^,\s]+', resolve, reviewed)


_QUESTION = re.compile(r'^(main |sub[- ]?)?(?:question|q)\s*([0-9]{0,3}):\s*(.+)$', re.I | re.M)
_CHOICE = re.compile(r'(?<!\S)\(?([A-Z])[.)]\s+(?=\S)')
_ITEM = re.compile(r'^([\w-]{1,24})[ \t]+([1-9][0-9]{0,2}):[ \t]+\S', re.M)
_EXTRA = re.compile(r'\b(?:explain|explanation|justification|rationale|reasoning|json|semicolon|markdown)\b', re.I)
_COUPLED = re.compile(r'\b(?:exactly|precisely|only one|(?:at |no )(?:least|most|more|fewer)|total|overall|'
                      r'combined|together|different labels|distinct labels|mutually|balance[ds]?|'
                      r'previous|preceding|following item|dependent|depend[\w]* on|across (?:all |the )?items|'
                      r'(?:once|twice) each|each (?:label|digit) (?:once|twice)|one of (?:these|the))\b', re.I)


def _questions(task):
    task = re.sub(r'(?i)\*\*((?:(?:main |sub[- ]?)?question|q)[ \t]*[0-9]{0,3}:)\*\*', r'\n\1', task)
    options = []
    for match in _QUESTION.finditer(task):
        prefix, index, row = match.groups()
        expected = len(options) if prefix and prefix.lower().startswith('sub') else len(options) + 1
        if not index and (options or not prefix or prefix.lower() != 'main '):
            return None
        if index and int(index) != expected:
            return None
        labels = ''.join(_CHOICE.findall(row))
        if not 2 <= len(labels) <= 26 or labels != 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'[:len(labels)]:
            return None
        options.append(labels)
    if 2 <= len(options) <= 48:
        return Groups(tuple(options))
    return None


def _classifications(task, directions):
    columns = {}
    for title, index in _ITEM.findall(task):
        column = columns.setdefault(title.casefold(), [])
        if int(index) != len(column) + 1:
            return None
        column.append(index)
    counts = {len(col) for col in columns.values()}
    if len(counts) == 1 and 2 <= (size := counts.pop()) <= 64:
        return Groups(('01',) * size, binary=True, independent=not _COUPLED.search(directions))
    return None


def detect(task):
    if not 50 <= len(task) <= 48_000 or '\n' not in task:
        return None
    lower = task.lower()
    if 'comma' not in lower:
        return None
    directions = '\n'.join(line for line in task.splitlines() if not _ITEM.match(line) and not _QUESTION.match(line))
    if _EXTRA.search(directions):
        return None
    if ('concatenat' in directions.lower() and 'each question' in directions.lower()
            and re.search(r'\b(?:separate[^.\n]{0,80}\bcomma|comma[- ]separated)\b', directions, re.I)):
        return _questions(task)
    if (re.search(r'\bcomma[- ]separated (?:set of |list of )?(?:binary )?labels?\b', directions, re.I)
            and re.search(r'\b(?:label|classify) each\b', directions, re.I)
            and re.search(r'''(?<!\w)["']?([01])["']? (?:or|and) ["']?(?!\1)[01]\b''', directions, re.I)):
        return _classifications(task, directions)
    return None
