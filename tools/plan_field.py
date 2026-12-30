"""Five clients on the Natural Plan reserve. Only the run command contacts a model."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import sys

from bench import native, panel_clients, panel_plan, questions, study
from rivet import plan_text, provider
from . import panel_data, plan_split as split, plan_trial as trial, reasoning_eval as evaluation
from . import reasoning_field as field, reasoning_pair as pair
from .scorecard import require


SPLIT = trial.DATA / 'planning-compare.json'
CLIENTS = field.CLIENTS
SEED = 'rivet-natural-plan-reserve-v1/'
FORMS = dict(zip(split.SETS, ('slot', 'tour', 'trip'), strict=True))
PER_SUITE = 10


def pick(plan):
    """Cover every problem size once, then fill to ten per suite by the same hash ordering."""
    groups = []
    for suite in split.SETS:
        candidates = [q for q in plan['questions'][suite] if q['group'] == 'reserve']
        ranked = sorted(candidates, key=lambda q: sha256((SEED + q['sha256']).encode()).digest())
        first = {}
        for q in ranked:
            first.setdefault(q['size'], q)
        require(first.keys() == split.STRATA[suite].keys(), 'Unrepresented size')
        extra = [q for q in ranked if q != first[q['size']]]
        chosen = list(first.values()) + extra[:PER_SUITE - len(first)]
        groups.append([dict(q, suite=suite) for q in ranked if q in chosen])
    rows = [q for triplet in zip(*groups, strict=True) for q in triplet]
    require(len(rows) == len({q['sha256'] for q in rows}) == 3 * PER_SUITE, 'Unexpected draw size')
    return rows


def _base():
    plan = study._read(split.FILE)
    require(plan['id'] == trial.PLAN and split.FILE.read_bytes() == study._bytes(plan) + b'\n', 'Bad source plan')
    return plan


def select(folder, rows):
    prompts = {s: split.questions(folder, s) for s in split.SETS}
    tasks = []
    for q in rows:
        suite, key = q['suite'], q['task']
        size, prompt = prompts[suite][key]
        require(q['group'] == 'reserve' and size == q['size'] and sha256(prompt.encode()).hexdigest() == q['sha256'],
                'Different reserve question')
        # The zero-shot prompts do not specify the grammar used by the three
        # evaluation scripts. Give every client exactly the same output contract.
        prompt += '\n\n' + plan_text.FORMATS[FORMS[suite]]
        tasks.append(questions.Question('plan', 'np-' + q['sha256'][:20], suite, prompt, key))
    require(len(tasks) == len({q.id for q in tasks}), 'Duplicate planning ID')
    return tasks


def draw(folder):
    require(study._bytes(split.verify(folder)) == study._bytes(_base()), 'Different source')
    rows = pick(_base())
    return study._seal(dict(schema=1, kind='natural-plan-client-sample', source=trial.PLAN, seed=SEED,
                            selection='Rank reserve by SHA-256(seed + prompt hash). First per size, then fill in rank order.',
                            order='Interleave suites. Williams rows per suite, offsets 0, 3 and 6.',
                            selected=rows, formats=plan_text.FORMATS, questions=[q.fingerprint() for q in select(folder, rows)],
                            per_suite=PER_SUITE, products=list(CLIENTS), model='gpt-6.2-sol', mode='compute', calls=5,
                            seconds=180, allow_offline=True, metric='Original pinned text scorers. Unparseable replies, '
                            'replies over 10,000 characters, client failures and timeouts receive zero. No format repair.',
                            primary='Fraction correct on all questions scored for all five clients, pooled across suites.',
                            inference='Four two-sided exact McNemar tests, Holm adjusted, only for full coverage.',
                            secondary='Per-suite counts, local answers, median time, mean time, cost per task and per solution.',
                            policy='First non-infrastructure attempt. Same format suffix per suite, no examples. '
                            'No retries based on answers. Separate from the unmodified zero-shot offline census.'))


def sample():
    spec = study._read(SPLIT)
    require(SPLIT.read_bytes() == study._bytes(spec) + b'\n' and spec['selected'] == pick(_base()) and
            spec['source'] == trial.PLAN and spec['seed'] == SEED and spec['per_suite'] == PER_SUITE and
            spec['formats'] == plan_text.FORMATS and spec['allow_offline'] is True and
            tuple(spec['products']) == CLIENTS and spec['model'] == provider.MODEL and
            panel_plan.PLAN_LIMITS == tuple(spec[k] for k in ('mode', 'calls', 'seconds')),
            'Inconsistent client sample')
    for q, row in zip(spec['questions'], spec['selected'], strict=True):
        require(q == dict(id='np-' + row['sha256'][:20], suite='plan', stratum=row['suite'],
                          text_sha256=q['text_sha256'], image_sha256=None) and trial.is_hash(q['text_sha256']),
                'Unexpected question fingerprint')
    return spec


def specification(engine):
    trial.sampling(engine)
    spec = sample()
    require(engine['sources']['tools/plan_field.py'] == evaluation._sha(Path(__file__)) and
            engine['sources']['benchmarks/017/planning-compare.json'] == evaluation._sha(SPLIT),
            'Client protocol not bound to engine')
    rows = spec['questions']
    slots = [dict(key=q['id'] + '.' + product, task=q['id'], product=product, suite='plan', allow_offline=True)
             for i, q in enumerate(rows) for product in panel_plan._client_order(i // 3 + 3 * (i % 3))]
    return dict(schema=1, kind='rivet-five-client-planning', engine=engine['id'], sampling=spec['id'],
                inputs=_base()['sources'], model=provider.MODEL, endpoint=provider.DEFAULT_BASE_URL + '/responses',
                sent_effort=None, stream=True, store=False, output=provider.OUTPUT_TOKENS, parallel_contestants=1,
                limits={'plan': {k: spec[k] for k in ('mode', 'calls', 'seconds')}}, prices=panel_plan.PRICES,
                max_attempts=6, retry_block_tasks=8, attempts_per_block=3, primary=spec['primary'],
                inference=spec['inference'], efficiency=spec['secondary'], policy=spec['policy'], metric=spec['metric'],
                suites={'plan': len(rows)}, questions=rows, slots=slots)


class Grade:
    def __init__(self, folder):
        self.folder = folder.resolve()

    def grade(self, question, reply):
        require(question.suite == 'plan' and question.stratum in split.SETS, 'Not a planning question')
        key = question.reference
        result = subprocess.run([sys.executable, '-B', '-X', 'utf8', '-m', 'tools.plan_grade', str(self.folder),
                                 question.stratum, '--primary-only'], cwd=evaluation.ROOT,
                                input=study._bytes({key: reply}), stdout=subprocess.PIPE, check=True, timeout=45)
        grades = json.loads(result.stdout)
        require(set(grades) == {key} and type(grades[key]) is bool, 'Invalid grade')
        return dict(passed=grades[key], points=int(grades[key]))


class Inventory:
    def __init__(self, data):
        self.engine = evaluation.check_lock(trial.LOCK)
        self.spec = specification(self.engine)
        require(draw(data) == sample(), 'Questions or comparison protocol changed')
        rows = select(data, sample()['selected'])
        require([q.fingerprint() for q in rows] == self.spec['questions'], 'Mismatched prompt')
        self.rows = {r.id: r for r in rows}
        self.questions = Grade(data)

    def protocol(self):
        return dict(**self.spec, platform=sys.platform, python=platform.python_version(),
                    python_sha256=native._sha(Path(sys.executable)))


def validate_plan(plan):
    engine = study._read(trial.LOCK)
    return pair.validate_runtime(plan, specification(engine), engine, five_clients=True)


def freeze(root, data):
    return pair.freeze_study(root, data, Inventory, validate_plan, identity=panel_clients.identity, lock=trial.LOCK)


def load(root, data, *, live=False):
    return pair.load_study(root, data, Inventory, validate_plan, live=live, identity=panel_clients.identity,
                           lock=trial.LOCK)


def read_public(path):
    try:
        ledger = panel_data._read(path, schedule=validate_plan)
        require(not ledger.calls and set(ledger.accepted) == set(ledger.grades), 'Missing grades or extra judges')
        return ledger
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError('Invalid planning ledger') from exc


def summary(ledger):
    return field.compare_clients(ledger, 'plan')


def export(journal, dest, *, partial=False):
    return pair.publish(journal, dest, read_public, summary, partial=partial)


def main(argv=None):
    return pair.command(sys.modules[__name__], argv)


if __name__ == '__main__':
    raise SystemExit(main())
