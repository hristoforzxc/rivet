"""Pinned public question sets. Only prompt and image may be passed to a participant."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import redirect_stdout
import csv
from dataclasses import dataclass, field
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import warnings
from types import ModuleType
from urllib.request import urlopen
from zipfile import ZipFile


SOURCES = json.loads(Path(__file__).with_name('question-sources.json').read_bytes())
COUNTS = {'bbeh': 23, 'mmlu': 14, 'aime': 12, 'charxiv': 8, 'aa': 12, 'ifeval': 18}
SEED = 'rivet-1'


def _check(name, data):
    spec = SOURCES[name]
    if len(data) != spec['size'] or sha256(data).hexdigest() != spec['sha256']:
        raise ValueError(f'Source digest mismatch: {name}')
    return data


def fetch(root: Path):
    """Download files explicitly, verifying the checked-in digest before installation."""
    root.mkdir(exist_ok=True, parents=True)
    for name, spec in SOURCES.items():
        path = root / name
        if path.exists():
            _check(name, path.read_bytes())
            continue
        with urlopen(spec['url'], timeout=120) as response:
            data = _check(name, response.read(spec['size'] + 1))
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as handle:
            handle.write(data)
        try:
            os.link(handle.name, path)
        finally:
            Path(handle.name).unlink(missing_ok=True)


def _module(root, file, module_name):
    # No imports from the data directory. Execute only bytes matching the published pin.
    source = _check(file, (root / file).read_bytes())
    module = ModuleType(module_name)
    module.__file__ = str(root / file)
    with warnings.catch_warnings(), redirect_stdout(io.StringIO()):  # Upstream BBEH prints example grades at import.
        warnings.filterwarnings('ignore', category=SyntaxWarning, message='invalid escape sequence.*')
        exec(compile(source, module.__file__, 'exec', dont_inherit=True), module.__dict__)
    return module


def _ifeval(root: Path):
    import nltk
    from langdetect import DetectorFactory

    DetectorFactory.seed = 0
    data = _check('punkt_tab.zip', (root / 'punkt_tab.zip').read_bytes())
    cache = root / '.nltk'
    with ZipFile(io.BytesIO(data)) as z:
        for file in ('collocations.tab', 'sent_starters.txt', 'abbrev_types.txt', 'ortho_context.tab'):
            rel = 'punkt_tab/english/' + file
            path = cache / 'tokenizers' / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            raw = z.read(rel)
            if not path.exists() or path.read_bytes() != raw:
                path.write_bytes(raw)
    nltk.data.path[:] = [str(cache.resolve())]
    package = 'instruction_following_eval'
    parent = ModuleType(package)
    parent.__path__ = []
    names = ['instructions_util', 'instructions', 'instructions_registry', 'evaluation_lib']
    original = {key: sys.modules.get(key) for key in [package] + [package+'.'+n for n in names]}
    try:
        sys.modules[package] = parent
        for name in names:
            key = package + '.' + name
            mod = _module(root, f'ifeval-{name}.py.txt', key)
            setattr(parent, name, mod)
            sys.modules[key] = mod
        return parent.evaluation_lib
    finally:
        for key, value in original.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value


@dataclass(frozen=True)
class Question:
    suite: str
    id: str
    stratum: str
    prompt: str = field(repr=False)
    reference: object = field(repr=False)
    image: bytes | None = field(default=None, repr=False)
    raw_question: str = field(default='', repr=False)

    def fingerprint(self):
        return dict(id=self.id, suite=self.suite, stratum=self.stratum,
                    text_sha256=sha256(self.prompt.encode()).hexdigest(),
                    image_sha256=sha256(self.image).hexdigest() if self.image else None)


def _pick(rows, per_group, seed=SEED):
    groups = defaultdict(list)
    for q in rows:
        groups[q.stratum].append(q)
    if any(len(group) < per_group for group in groups.values()):
        raise ValueError('Insufficient rows in stratum')
    for group in groups.values():
        group.sort(key=lambda q: sha256((seed + '/' + q.id).encode()).digest())
    return [groups[key][i] for i in range(per_group) for key in sorted(groups)]


def _template(text, name):
    match = re.search(name + r' = """(.*?)"""', text, re.DOTALL)
    if not match:
        raise ValueError(f'Missing {name} template')
    return match[1].strip()


class Questions:
    """Grading stays in the controller. No labels, checks or task IDs enter client prompts."""

    def __init__(self, root: Path):
        self.root = root.resolve()
        for name in SOURCES:
            _check(name, (root / name).read_bytes())
        self.bbeh = _module(root, 'bbeh-evaluate.py.txt', 'bbeh_score')
        self.chart = _module(root, 'charxiv-constants.py.txt', 'chart_templates')
        self.ifeval = _ifeval(root)
        doc = (root / 'AA-Omniscience-Public-v1.1.md').read_text(encoding='utf-8')
        self.aa_prompt = _template(doc, 'OMNISCIENCE_ANSWER_PROMPT')
        self.aa_grader = _template(doc, 'OMNISCIENCE_GRADER_TEMPLATE')

    def _bbeh(self):
        for i, item in enumerate(json.loads((self.root / 'bbeh.json').read_bytes())):
            if item['mini']:
                prompt = item['input'].strip() + '\n\nGive only the final answer in the requested format.'
                yield Question('bbeh', f'bbeh-{i}', item['task'], prompt, item['target'])

    def _mmlu(self):
        import duckdb
        relation = duckdb.read_parquet(str(self.root / 'MMLU-Pro.parquet'))
        for i, question, options, answer, category in relation.project(
                'question_id, question, options, answer, category').fetchall():
            labels = [chr(65 + j) + '. ' + text for j, text in enumerate(options)]
            prompt = question + '\n\n' + '\n'.join(labels) + '\n\nReply only with the letter of the correct option.'
            yield Question('mmlu', f'mmlu-{i}', category, prompt, answer)

    def _aime(self):
        for part in ('i', 'ii'):
            lines = (self.root / f'aime-{part}.jsonl').read_text(encoding='utf-8').splitlines()
            for i, line in enumerate(lines):
                item = json.loads(line)
                prompt = item['question'] + '\n\nReturn only the final integer, from 0 to 999.'
                yield Question('aime', f'aime-{part}-{i+1}', f'{part}-{i//5+1}', prompt, int(item['answer'].removesuffix(r'^\circ')))

    def _charxiv(self):
        import duckdb
        relation = duckdb.read_parquet(str(self.root / 'charxiv.parquet'))
        for file, question, target, kind, image in relation.project(
                'figure_path, reasoning_q, reasoning_a, reasoning_a_type, image.bytes').fetchall():
            template = self.chart.REASONING_RESP_INST[kind]
            digits = len(target.partition('.')[2])
            precision = (f'* Your final answer must be a number with {digits} decimal places.'
                         if digits else '* Your final answer must be an exact integer.')
            prompt = template.format(question, precision).strip()
            yield Question('charxiv', 'charxiv-' + Path(file).stem, str(kind), prompt, target, image, question)

    def _aa(self):
        with (self.root / 'aa-public.csv').open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                prompt = self.aa_prompt.format(domain=row['domain'], subtopic=row['subtopic'])
                yield Question('aa', 'aa-' + row['question_id'], row['domain'],
                               prompt + '\n\n' + row['question'], row['answer'], raw_question=row['question'])

    def _instructions(self):
        for line in (self.root / 'ifeval-official.jsonl').read_text(encoding='utf-8').splitlines():
            item = json.loads(line)
            yield Question('ifeval', 'ifeval-' + str(item['key']), 'strict', item['prompt'], item)

    def sample(self, *, seed=SEED):
        selection = {'bbeh': _pick(self._bbeh(), 1, seed), 'mmlu': _pick(self._mmlu(), 1, seed),
                     'aime': _pick(self._aime(), 2, seed), 'charxiv': _pick(self._charxiv(), 2, seed),
                     'aa': _pick(self._aa(), 2, seed), 'ifeval': _pick(self._instructions(), 18, seed)}
        all_ids = {q.id for rows in selection.values() for q in rows}
        if {k: len(v) for k, v in selection.items()} != COUNTS or len(all_ids) != sum(COUNTS.values()):
            raise ValueError('Unexpected selection size or duplicate question')
        return selection

    def judge_prompt(self, q: Question, reply: str):
        if q.suite == 'aa':
            return self.aa_grader.format(question=q.raw_question, target=q.reference, predicted_answer=reply)
        if q.suite == 'charxiv':
            template = self.chart.REASONING_GRADING_INST[int(q.stratum)]
            return (self.chart.REASONING_GRADING_PREFIX + template.replace('<|question|>', q.raw_question)
                    .replace('<|ground_truth|>', q.reference).replace('<|response|>', reply))
        raise ValueError('This question has a deterministic grader')

    def grade(self, q: Question, reply: str, verdict=None):
        text = reply.strip()
        if not text:
            raise ValueError('A missing reply must be recorded as a client failure')
        if q.suite == 'aa':
            if verdict not in ('A', 'B', 'C', 'D'):
                raise ValueError('Invalid AA judge verdict')
            return dict(passed=verdict == 'A', grade=verdict, points={'A': 1, 'B': -1, 'C': 0, 'D': 0}[verdict])
        if q.suite == 'charxiv':
            if type(verdict) is not int or verdict not in (0, 1):
                raise ValueError('Invalid CharXiv judge verdict')
            passed = bool(verdict)
        elif q.suite == 'bbeh':
            passed = self.bbeh.evaluate_correctness(text, q.reference)
        elif q.suite == 'mmlu':
            passed = text.upper() == q.reference
        elif q.suite == 'aime':
            passed = bool(re.fullmatch('[0-9]{1,3}', text)) and int(text) == q.reference
        elif q.suite == 'ifeval':
            example = self.ifeval.InputExample(**q.reference)
            strict = self.ifeval.test_instruction_following_strict(example, {q.prompt: reply})
            passed = strict.follow_all_instructions
            return dict(passed=passed, points=int(passed), checks=strict.follow_instruction_list)
        else:
            raise ValueError('Unknown suite')
        return dict(passed=passed, points=int(passed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('fetch', 'audit'))
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    if args.action == 'fetch':
        fetch(args.root)
    rows = Questions(args.root).sample()
    print(json.dumps({key: [q.fingerprint() for q in group] for key, group in rows.items()}, indent=2))


if __name__ == '__main__':
    main()
