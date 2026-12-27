"""Offline ARC-AGI-2 public subset diagnostic. See data/arc/PROVENANCE.txt."""

from hashlib import sha256
import json
from pathlib import Path


_DATA = Path(__file__).with_name('data') / 'arc'
_MANIFEST_SHA256 = '8ff61a4088631726770d6c1d8afcb4b4d794dbbdc0899a773726f0d6f1635617'
_PROMPT = (
    'Read puzzle.json and infer the grid transformation from the train input/output pairs. '
    'Apply it to every test input. Write answer.json in the project root as a JSON array '
    'of predicted output grids in test order. Include exactly one grid per input, with '
    'the outer array even for a single input. Each grid is a rectangular array of rows, '
    '1 to 30 rows and 1 to 30 columns, containing integers from 0 to 9. '
    'No extra attempts, keys or commentary. All grid dimensions and cells must match exactly.'
)

# Workspace.check prepends the submitted directory to the isolated interpreter's
# search path. Remove it before importing json or any of its dependencies.
_JUDGE = '''\
import os, sys
sys.path[:] = [p for p in sys.path if p and p != os.getcwd()]
import json
with open('answer.json', encoding='utf-8') as stream:
    answer = json.load(stream)
expected = {expected}
# List equality checks shape and order, but Python equates True, 1 and 1.0.
if answer != expected or any(type(cell) is not int for grid in answer for row in grid for cell in row):
    raise AssertionError('Incorrect prediction')
'''


def _verified(path: Path, digest: str) -> bytes:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f'{path.name}: SHA-256 mismatch')
    return raw


def _valid_grid(grid) -> bool:
    if not isinstance(grid, list) or not 1 <= len(grid) <= 30 or not isinstance(grid[0], list):
        return False
    width = len(grid[0])
    return 1 <= width <= 30 and all(
        isinstance(row, list) and len(row) == width
        and all(type(cell) is int and 0 <= cell <= 9 for cell in row)
        for row in grid
    )


def _validate(record: dict) -> None:
    if not isinstance(record, dict) or set(record) != {'train', 'test'}:
        raise ValueError('Expected ARC train and test splits')
    for split, examples in record.items():
        if not isinstance(examples, list) or not examples:
            raise ValueError(f'Expected nonempty ARC {split} examples')
        for index, pair in enumerate(examples):
            if (not isinstance(pair, dict) or set(pair) != {'input', 'output'}
                    or not all(map(_valid_grid, pair.values()))):
                raise ValueError(f'Invalid ARC {split} example {index}')


def tasks() -> list[dict]:
    """Load the pinned prefix. Only prompt and files belong in candidate requests."""
    manifest = json.loads(_verified(_DATA / 'manifest.json', _MANIFEST_SHA256))
    _verified(_DATA / 'LICENSE', manifest['license_sha256'])
    result = []
    for entry in manifest['puzzles']:
        name = entry['id']
        raw = _verified(_DATA / 'evaluation' / f'{name}.json', entry['sha256'])
        record = json.loads(raw)
        _validate(record)
        puzzle = {'train': record['train'], 'test': [{'input': pair['input']} for pair in record['test']]}
        expected = [pair['output'] for pair in record['test']]
        result.append({
            'id': f'arc-{name}',
            'suite': 'arc',
            'prompt': _PROMPT,
            'files': {'puzzle.json': json.dumps(puzzle, separators=(',', ':')) + '\n'},
            'tests': _JUDGE.format(expected=expected),
        })
    return result
