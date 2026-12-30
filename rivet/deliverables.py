"""Small, literal contracts attached directly to user-declared output paths."""

from dataclasses import dataclass
import json
import re


_PREFIX = re.compile(r'^\s*(?:[-–—:,]\s*|(?:as|with|containing|как|с)\s+)?(?:a |an )?', re.I)
_ARRAY = re.compile(
    r'(?:(non[ -]?empty|непустой)\s+)?(?:json[ -])?(?:array|list|массив|список)'
    r'(?:\s+(?:of|with|containing|из)\s+(?:(?:exactly |ровно )?([0-9]{1,7})\s+)?'
    r'((?:[a-zа-яё]+[ -])?(?:objects?|strings?|entries|entry|items?|records?|объект(?:а|ов)?|строк(?:а|и)?|элемент(?:а|ов)?)))?', re.I)
_EXACT = re.compile(r'(?:exactly|ровно)\s+([0-9]{1,7})\s+'
                    r'(lines?|строк(?:и|а)?|entries|entry|items?|records?|запис(?:ь|и|ей)|элемент(?:а|ов)?)', re.I)


@dataclass(frozen=True)
class Shape:
    array: bool = False
    nonempty: bool = False
    count: int | None = None
    items: str = ''
    lines: bool = False

    def issue(self, text):
        if self.lines:
            # JSON string contents can contain Unicode line separators. Only physical lines count.
            n = text.count('\n') + int(bool(text) and not text.endswith('\n'))
        else:
            try:
                value = json.loads(text)
            except (ValueError, RecursionError):
                return 'invalid JSON'
            if self.array and not isinstance(value, list):
                return 'expected a JSON array'
            if not isinstance(value, (list, dict)):
                return 'expected a JSON collection'
            n = len(value)
            if self.nonempty and not n:
                return 'array is empty'
            if self.items:
                kind = {'object': dict, 'string': str}[self.items]
                for pos, entry in enumerate(value, 1):
                    if not isinstance(entry, kind):
                        return f'item {pos} must be a JSON {self.items}'
        if self.count is not None and n != self.count:
            unit = 'lines' if self.lines else 'entries'
            return f'expected {self.count} {unit}, found {n}'
        return ''


def parse(path, description):
    """Decline ambiguous clauses, including alternatives, qualifiers and other files."""
    clause = re.split(r'(?<=[.!?])\s+', description.strip(), maxsplit=1)[0].rstrip(' .')
    if not clause or len(clause) > 180:
        return None
    body = _PREFIX.sub('', clause).casefold()
    suffix = path.lower().rsplit('.', 1)[-1]
    if suffix == 'json' and (m := _ARRAY.fullmatch(body)):
        unit = m[3].split()[-1] if m[3] else ''
        kind = ('object' if unit.startswith(('object', 'объект')) else
                'string' if unit.startswith(('string', 'строк')) else '')
        return Shape(True, bool(m[1]), int(m[2]) if m[2] else None, kind)
    if m := _EXACT.fullmatch(body):
        lines = m[2].startswith(('line', 'строк'))
        if (lines and suffix in ('txt', 'jsonl', 'ndjson', 'md')) or (not lines and suffix == 'json'):
            return Shape(count=int(m[1]), lines=lines)
    return None


def issues(workspace, shapes):
    found = []
    for path, shape in shapes.items():
        if not workspace.staged(path):
            continue
        try:
            note = shape.issue(workspace.read(path))
        except (ValueError, OSError):
            note = 'the staged output could not be rechecked'
        if note:
            found.append(f'{path}: {note}')
    return found


_RECORDS = re.compile(r'(?:json )?(?:array|list) of ([a-z]{2,24}) objects'
                      r'(?: \((?:same |see |use )?(?:the )?(?:schema|format)(?: as)?(?: above| below)?\))?', re.I)
_ORDER = re.compile(r'one ([a-z]{2,24}) (name|id) per line(?:,? (?:in (?:execution|application) order|'
                    r'(?:giving |in )the order (?:in which [a-z]+ are (?:applied|run|executed)|'
                    r'they should (?:run|be (?:applied|executed)))))?', re.I)


@dataclass(frozen=True)
class NameOrder:
    table: str
    order: str
    field: str
    entity: str

    def resolve(self, workspace):
        """Resolve only declared references. Do not assume the JSON array is already sorted."""
        if not all(workspace.staged(p) for p in (self.table, self.order)):
            return None, ''
        try:
            rows = json.loads(workspace.read(self.table))
            lines = workspace.read(self.order).split('\n')
        except (OSError, ValueError, RecursionError):
            return None, 'could not read the saved records and order'
        if not isinstance(rows, list):
            return None, f'{self.table}: expected an array of objects'
        by_key = {}
        for index, row in enumerate(rows, 1):
            key = row.get(self.field) if isinstance(row, dict) else None
            valid_key = isinstance(key, str) or self.field == 'id' and type(key) is int
            if not valid_key or not str(key).strip() or str(key).strip() != str(key) or '\n' in str(key):
                return None, f'{self.table}: missing or invalid {self.field} at item {index}'
            if str(key) in by_key:
                return None, f'{self.table}: duplicate {self.field} at item {index}'
            by_key[str(key)] = row
        ordered = []
        for number, line in enumerate(lines, 1):
            name = line.strip()
            if not name or name.startswith('#') and name not in by_key:
                continue
            if name not in by_key:
                return None, f'{self.order}: line {number} does not refer to a {self.field} in {self.table}'
            ordered.append(by_key[name])
        if by_key and not ordered:
            return None, f'{self.order}: no steps for {len(by_key)} saved records'
        return ordered, ''


def link(descriptions):
    """Bind a pair only when both descriptions specify the same kind of record."""
    tables, orders = [], []
    for path, tail in descriptions.items():
        body = _PREFIX.sub('', tail.strip().rstrip('.')).casefold()
        if path.lower().endswith('.json') and (m := _RECORDS.fullmatch(body)):
            tables.append((path, m[1]))
        if path.lower().endswith('.txt') and (m := _ORDER.fullmatch(body)):
            orders.append((path, m[1], m[2]))
    matches = [NameOrder(table, order, field, kind) for table, kind in tables
               for order, other, field in orders if kind == other]
    return matches[0] if len(matches) == 1 else None
