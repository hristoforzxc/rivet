"""Select a fixed subset by prompt hash only, then compare the five clients on Python return values."""

from __future__ import annotations

from hashlib import sha256
import platform
import sys
from pathlib import Path

from bench import native, panel_clients, panel_plan, questions, study
from rivet import provider
from . import panel_data, reasoning_eval as evaluation, reasoning_field as field, reasoning_pair as pair
from . import trace_protocol as trace, trace_trial as trial
from .scorecard import require

CLIENTS = field.CLIENTS
SPLIT = trial.DATA / 'trace-compare.json'
PER_SOURCE = 20
SEED = 'rivet-typed-python-comparison-v1/'


def draw():
    """Take the first occurrence of each exact prompt and rank by a seeded digest. No labels or predictions."""
    plan = study._read(trace.PATH)
    require(plan['id'] == trial.PLAN and trace.PATH.read_bytes() == study._bytes(plan) + b'\n',
            'Unexpected Python inventory')
    by_suite = {key: {} for key in ('crux', 'execution')}
    for item in plan['questions']:
        by_suite[item['suite']].setdefault(item['sha256'], item)
    groups = []
    for name, rows in by_suite.items():
        require(len(rows) == plan['sources'][name]['distinct'], 'Distinct prompt count changed')
        order = sorted(rows, key=lambda h: sha256((SEED + h).encode()).digest())
        groups.append([rows[h] for h in order[:PER_SOURCE]])
    tasks = [q for pair in zip(*groups, strict=True) for q in pair]
    require(len(tasks) == len(set(q['sha256'] for q in tasks)) == 2 * PER_SOURCE, 'Overlapping samples')
    return study._seal(dict(schema=1, kind='python-client-sample', source=plan['id'], seed=SEED, per_suite=PER_SOURCE,
                            selection='First instance per prompt. Ascending SHA-256 of seed + prompt hash per release.',
                            order='Interleave releases. Williams order per release, offset the second by five rows.',
                            questions=tasks, products=list(CLIENTS), model='gpt-6.2-sol', mode='compute', calls=5,
                            seconds=180, allow_offline=True, metric=plan['grading'],
                            primary='Fraction correct on the combined set of questions scored for all five clients.',
                            inference='Four exact two-sided McNemar tests with Holm adjustment for the complete trial.',
                            secondary='Per-release counts, proportion local, median seconds, cost per task and solution.',
                            policy='First non-infrastructure attempt. Keep timeouts. No answer-based retries. '
                                   'This sample overlaps the local census and is not an independent replication.'))


def sample():
    plan = draw()
    require(SPLIT.read_bytes() == study._bytes(plan) + b'\n', 'Wrong Python client sample')
    return plan


def specification(engine):
    trial.sampling(engine)
    declared = sample()
    require(engine['sources']['tools/trace_field.py'] == evaluation._sha(Path(__file__)) and
            engine['sources']['benchmarks/016/trace-compare.json'] == evaluation._sha(SPLIT) and
            panel_plan.TRACE_LIMITS == tuple(declared[k] for k in ('mode', 'calls', 'seconds')) and
            tuple(declared['products']) == CLIENTS and declared['model'] == provider.MODEL,
            'Different client comparison or budget')
    rows = [dict(id=q['id'], suite='trace', stratum=q['suite'], text_sha256=q['sha256'], image_sha256=None)
            for q in declared['questions']]
    slots = [dict(key=q['id'] + '.' + product, task=q['id'], product=product, suite='trace', allow_offline=True)
             for i, q in enumerate(rows) for product in panel_plan._client_order(i // 2 + 5 * (i % 2))]
    return dict(schema=1, kind='rivet-five-client-python', engine=engine['id'], sampling=declared['id'],
                inputs=trace.SOURCES, model=provider.MODEL, endpoint=provider.DEFAULT_BASE_URL + '/responses',
                sent_effort=None, stream=True, store=False, output=provider.OUTPUT_TOKENS, parallel_contestants=1,
                limits={'trace': {k: declared[k] for k in ('mode', 'calls', 'seconds')}}, prices=panel_plan.PRICES,
                max_attempts=6, retry_block_tasks=8, attempts_per_block=3, primary=declared['primary'],
                inference=declared['inference'], efficiency=declared['secondary'], policy=declared['policy'],
                metric=declared['metric'], suites={'trace': len(rows)}, questions=rows, slots=slots)


class TypedResults:
    @staticmethod
    def grade(question, reply):
        require(question.suite == 'trace', 'Not a Python return-value task')
        passed = trace.grade(reply, question.reference)
        return dict(passed=passed, points=int(passed))


def select(folder, specs):
    trace.check(folder)
    rows = {r.id: r for r in trace.inventory(folder, labels=True)}
    tasks = []
    for spec in specs:
        q = rows[spec['id']]
        tasks.append(questions.Question('trace', q.id, q.suite, q.prompt, q.reference))
    require([q.fingerprint() for q in tasks] == specs, 'Different Python prompt or release')
    return tasks


class Inventory:
    def __init__(self, data):
        self.engine = evaluation.check_lock(trial.LOCK)
        self.spec = specification(self.engine)
        self.rows = {r.id: r for r in select(data, self.spec['questions'])}
        self.questions = TypedResults()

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
        raise ValueError('Invalid return-value ledger') from exc


def summary(ledger):
    return field.compare_clients(ledger, 'trace')


def export(journal, dest, *, partial=False):
    return pair.publish(journal, dest, read_public, summary, partial=partial)


def main(argv=None):
    return pair.command(sys.modules[__name__], argv)


if __name__ == '__main__':
    raise SystemExit(main())
