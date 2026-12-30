"""Reconstruct the exact panel, tasks, limits and counterbalanced order from local inputs."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import platform
import shutil
import sys
import tempfile

from rivet import provider
from . import coding_eval, panel_clients as clients, questions, study, terminal_verifier as terminal
from .questions import Question


ROOT = Path(__file__).resolve().parents[1]
SEED = questions.SEED
# Limits apply to every participant, including CLI startup and finalization, before grading.
LIMITS = {
    'lcb': ('project', 10, 240), 'terminal': ('project', 16, 480),
    'bbeh': ('compute', 5, 180), 'aime': ('compute', 5, 210),
    'mmlu': ('closed', 2, 90), 'charxiv': ('closed', 2, 120),
    'aa': ('closed', 2, 90), 'ifeval': ('closed', 2, 150),
}
JUDGED = ('charxiv', 'aa')
# Separate protocol. Never add a ninth suite to the archived eight-suite panel.
LOGIC_LIMITS = ('compute', 5, 180)
TRACE_LIMITS = ('compute', 5, 180)
PLAN_LIMITS = ('compute', 5, 180)


def task_limits(suite):
    if suite == 'logic':
        return LOGIC_LIMITS
    if suite == 'trace':
        return TRACE_LIMITS
    if suite == 'plan':
        return PLAN_LIMITS
    return LIMITS[suite]


JUDGE = dict(model=provider.MODEL, seconds=90, output=2048, attempts=5, tools=False,
             label='blinded response, adapted judge model, exact duplicate cache')
PRICES = dict(input=5.0, cached=0.25, output=20.0, unit='USD per million tokens')
PRODUCTS = clients.PRODUCTS
FOLDERS = ('reservations', 'attempts', 'scores', 'judges', 'judge-starts')


def now():
    return datetime.now(timezone.utc).isoformat()


def _client_order(index):
    # Odd-sized Williams design. In each 10 rows all five clients take every position
    # twice and every ordered pair occurs twice as adjacent competitors.
    row = [PRODUCTS[(i + index) % 5] for i in (0, 1, 4, 2, 3)]
    return list(reversed(row)) if index % 10 >= 5 else row


def schedule(groups):
    """Keep each complete block near its peers in time, interleaving suites proportionally."""
    slots = []
    offset = 0
    points = []
    for suite, group in groups.items():
        for i, question in enumerate(group):
            points.append((Fraction(i, len(group)), suite, question.id, _client_order(i + offset)))
        offset += len(group)
    for _, suite, name, products in sorted(points):
        for product in products:
            slots.append(dict(key=f'{name}.{product}', task=name, suite=suite, product=product))
    if len(slots) != len({s['key'].casefold() for s in slots}):
        raise ValueError('Task IDs must be unique')
    return slots


class Inventory:
    """References and graders live here, outside every contestant's working directory."""

    def __init__(self, data, count=24, seed=SEED):
        if count not in (6, 12, 18, 24):
            raise ValueError('Select a complete set of platform and difficulty strata')
        self.data = Path(data).resolve(strict=True)
        self.lcb = self.data / 'coding-source/test6.jsonl'
        self.tasks = self.data / 'public-sources/tb4/tasks'
        self.runtime = self.data / 'linux-runner'
        self.questions = questions.Questions(self.data / 'public-sources')
        groups = self.questions.sample(seed=seed)
        manifest = coding_eval.audit(self.lcb, count, seed)
        assignments = coding_eval.jobs(self.lcb, count, seed)
        groups['lcb'] = []
        for job, item in zip(assignments, manifest, strict=True):
            if job['id'] != item['id'] or sha256(job['prompt'].encode()).hexdigest() != item['prompt_sha256']:
                raise ValueError('Coding task mismatch')
            groups['lcb'].append(Question('lcb', job['id'], item['platform'] + '/' + item['difficulty'],
                                           job['prompt'], None))
        groups['terminal'] = []
        pins = {}
        for name in terminal.TASKS:
            pins[name] = terminal.source_digests(self.tasks, name)
            with tempfile.TemporaryDirectory() as d:
                prompt = terminal.prepare(self.tasks, name, Path(d))
            groups['terminal'].append(Question('terminal', name, name, prompt, None))
        self.groups = groups
        self.rows = {q.id: q for group in groups.values() for q in group}
        self.count = count
        self.seed = seed
        self.inputs = dict(questions=questions.SOURCES, terminal=pins,
                           coding=dict(url=coding_eval.URL, sha256=coding_eval.SHA256, manifest=manifest))

    def protocol(self, root=ROOT):
        return dict(schema=1, kind='rivet-eight-suite-panel', seed=self.seed, coding_count=self.count,
                    model=provider.MODEL, endpoint=provider.DEFAULT_BASE_URL + '/responses', sent_effort=None,
                    stream=True, store=False, parallel_contestants=1, output=provider.OUTPUT_TOKENS,
                    limits={suite: dict(mode=mode, calls=calls, seconds=seconds)
                            for suite, (mode, calls, seconds) in LIMITS.items()},
                    max_attempts=6, retry_block_tasks=8, attempts_per_block=3,
                    judge=JUDGE, prices=PRICES, suites={s: len(group) for s, group in self.groups.items()},
                    admission='one transport retry per call, including empty queue refusals, same deadline',
                    primary='equal-weight mean of seven binary pass rates, AA index reported separately',
                    unit='one first non-infrastructure result per task and client',
                    sources=sources(root), inputs=self.inputs, questions=[q.fingerprint() for q in self.rows.values()],
                    platform=sys.platform, python=platform.python_version(),
                    python_sha256=clients.native._sha(Path(sys.executable)),
                    dependencies={dep: version(dep) for dep in ('nltk', 'duckdb', 'absl-py', 'immutabledict',
                                                                  'langdetect', 'regex', 'joblib', 'six')},
                    slots=schedule(self.groups))


def sources(root):
    files = []
    for package in ('rivet', 'bench'):
        files.extend((root / package).glob('*.py'))
    files.extend((root / 'rivet/skills').glob('*/SKILL.md'))
    files.append(root / 'bench/question-sources.json')
    if any(p.is_symlink() or not p.is_file() for p in files):
        raise ValueError('Expected regular source files')
    return {p.relative_to(root).as_posix(): clients.native._sha(p) for p in sorted(files)}


def freeze(root, inventory):
    plan = inventory.protocol()
    plan.update(clients=clients.identity(), created=now())
    if set(PRODUCTS) != set(plan['clients']):
        raise ValueError('Unexpected client inventory')
    plan = study._seal(plan)
    root.mkdir(parents=True, exist_ok=False)
    for folder in FOLDERS:
        (root / folder).mkdir()
    for rel in plan['sources']:
        path = root / 'frozen' / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, path)
    if sources(root / 'frozen') != plan['sources']:
        raise ValueError('Sources changed during freeze')
    study._write(root / 'plan.json', plan)
    return plan


def load(root, data, *, live=False):
    plan = study._read(root / 'plan.json')
    inv = Inventory(data, plan['coding_count'], plan['seed'])
    current = inv.protocol()
    if (any(plan.get(k) != v for k, v in current.items()) or sources(root / 'frozen') != plan['sources']
            or set(plan['clients']) != set(PRODUCTS)):
        raise ValueError('Plan, software or sources changed. Run the sealed copy from frozen/.')
    if live and plan['clients'] != clients.identity():
        raise ValueError('Installed participant changed since freeze')
    if Counter(s['task'] for s in plan['slots']) != {q: len(PRODUCTS) for q in inv.rows}:
        raise ValueError('Incomplete schedule')
    return plan, inv
