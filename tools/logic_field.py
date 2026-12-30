"""Run the five clients on 50 predeclared grids. Only the run command contacts Hollow."""

from __future__ import annotations

from pathlib import Path
import platform
import sys

from bench import native, panel_clients, panel_plan, study
from rivet import provider
from . import logic_split as split, logic_trial as trial, panel_data
from . import reasoning_eval as evaluation, reasoning_field as field, reasoning_pair as pair
from .scorecard import require

CLIENTS = field.CLIENTS


def questions(plan):
    return [dict(id=task, stratum=split.SIZES[i % len(split.SIZES)], suite='logic',
                 text_sha256=plan['questions'][task], image_sha256=None)
            for i, task in enumerate(plan['groups']['clients'])]


def specification(engine):
    trial.verify_engine(engine)
    sample = trial.sampling()
    spec = sample['clients']
    rows = questions(sample)
    require(engine['sources']['tools/logic_field.py'] == evaluation._sha(Path(__file__)) and
            len(rows) == spec['tasks'] == 50 and tuple(spec['products']) == field.CLIENTS and
            spec['model'] == provider.MODEL and spec['allow_offline'] is True and
            panel_plan.LOGIC_LIMITS == (spec['mode'], spec['calls'], spec['seconds']),
            'Expected all five clients on the same model and budget')
    slots = [dict(key=q['id'] + '.' + product, task=q['id'], product=product, suite='logic', allow_offline=True)
             for i, q in enumerate(rows) for product in panel_plan._client_order(i)]
    return dict(schema=1, kind='rivet-five-client-grid', engine=engine['id'], sampling=sample['id'],
                inputs=sample['sources'], model=spec['model'], endpoint=provider.DEFAULT_BASE_URL + '/responses',
                sent_effort=None, stream=True, store=False, output=provider.OUTPUT_TOKENS, parallel_contestants=1,
                limits={'logic': {k: spec[k] for k in ('mode', 'calls', 'seconds')}}, prices=panel_plan.PRICES,
                max_attempts=6, retry_block_tasks=8, attempts_per_block=3, primary=spec['primary'],
                inference=spec['inference'], efficiency=spec['secondary'], policy=spec['sampling'],
                metric=sample['metric'], suites={'logic': len(rows)}, questions=rows, slots=slots)


class ExactRows:
    @staticmethod
    def grade(question, reply):
        require(question.suite == 'logic', 'Expected a grid question')
        passed = split.grade(reply, question.reference)
        return dict(passed=passed, points=int(passed))


class Inventory:
    def __init__(self, data):
        self.engine = evaluation.check_lock(trial.LOCK)
        self.spec = specification(self.engine)
        rows = split.select(data, 'clients')
        require([q.fingerprint() for q in rows] == self.spec['questions'], 'Grid questions changed')
        self.rows = {q.id: q for q in rows}
        self.questions = ExactRows()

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
        require(not ledger.calls and set(ledger.accepted) == set(ledger.grades), 'Unexpected judges or missing grades')
        return ledger
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError('Invalid grid ledger') from exc


def summary(ledger):
    return field.compare_clients(ledger, 'logic')


def export(journal, dest, *, partial=False):
    return pair.publish(journal, dest, read_public, summary, partial=partial)


def main(argv=None):
    return pair.command(sys.modules[__name__], argv)


if __name__ == '__main__':
    raise SystemExit(main())
