"""The four comparable five-client runs, fixed before three of the runs begin."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from bench import study
from .panel_data import CLIENTS, canonical, digest
from .scorecard import require


ROOT = Path(__file__).resolve().parents[1]
TRIALS = {
    'field': ('015/field/plan.json', 'b15f46aa9780d6380d6aaaf24a01318d329ec889d22d272a0024914390fda9df'),
    'logic': ('016/logic-plan.json', '342f1280ffef3211e8b142e1ea6da66e2b9179cc9f54e3c56d0e38ea09373368'),
    'trace': ('016/trace-field-plan.json', '172d9b9dc3bf04a05af3c85223059ef4842f8749c0386ba9e52f4392c5ab56b0'),
    'plan': ('017/field-plan.json', '8ba240cf5f7851558a32479e78e3f2bd9c3c3784906f1ab2ba4ea74bd4e4189b'),
}
# The two Python releases have independent sources and one interleaved client schedule.
# Natural Plan has one source and three task types. It contributes only once to the mean.
SIZES = {'bbeh': 46, 'logic': 50, 'crux': 20, 'execution': 20, 'plan': 30}
NAMES = {'bbeh': 'BBEH', 'logic': 'ZebraLogic', 'crux': 'CRUXEval-O',
         'execution': 'LiveCodeBench Execution v2', 'plan': 'Natural Plan'}
VERSIONS = dict(field='0.15.0', logic='0.16.0', trace='0.16.0', plan='0.17.0')
SHARED = ('model', 'endpoint', 'sent_effort', 'stream', 'store', 'output', 'parallel_contestants', 'prices',
          'max_attempts', 'retry_block_tasks', 'attempts_per_block', 'python', 'python_sha256', 'platform')


def category(q):
    return q['stratum'] if q['suite'] == 'trace' else q['suite']


def check(plans):
    require(list(plans) == list(TRIALS), 'Unexpected set or order of trials')
    baseline = plans['field']
    ids, prompts = set(), set()
    sizes = Counter()
    for name, plan in plans.items():
        require(all(canonical(baseline[k]) == canonical(plan[k]) for k in SHARED), 'Different runtime or limits')
        require(set(plan['clients']) == set(CLIENTS) and plan['clients']['rivet']['version'] == VERSIONS[name]
                and all(plan['clients'][k] == baseline['clients'][k] for k in CLIENTS if k != 'rivet'),
                'The client builds changed')
        suite = 'bbeh' if name == 'field' else name
        require(plan['limits'] == {suite: dict(mode='compute', calls=5, seconds=180)} and
                all(s['allow_offline'] is True for s in plan['slots']), 'Different task policy')
        expected = Counter()
        for q in plan['questions']:
            require(q['suite'] == suite and q['image_sha256'] is None and q['id'] not in ids and
                    q['text_sha256'] not in prompts, 'Repeated task or different suite')
            ids.add(q['id'])
            prompts.add(q['text_sha256'])
            sizes[category(q)] += 1
            expected.update((q['id'], client, suite, q['id'] + '.' + client) for client in CLIENTS)
        actual = Counter((s['task'], s['product'], s['suite'], s['key']) for s in plan['slots'])
        require(actual == expected, 'Not one slot per client and task')
        require(plan['id'] == TRIALS[name][1] and study._seal({k: v for k, v in plan.items() if k != 'id'}) == plan,
                'Plan differs from the scheduled run')
    require(sizes == SIZES, 'Unexpected number of tasks')
    return plans


def load(root=ROOT):
    plans = {}
    for name, (path, _) in TRIALS.items():
        src = root / 'benchmarks' / path
        plan = study._read(src)
        require(canonical(plan) + b'\n' == src.read_bytes(), 'Wrong file encoding or duplicate fields')
        plans[name] = plan
    return check(plans)


def summary(plans):
    return dict(plans={k: p['id'] for k, p in plans.items()}, questions=sum(SIZES.values()),
                slots=sum(len(p['slots']) for p in plans.values()), groups=SIZES, versions=VERSIONS,
                model=plans['field']['model'], primary='equal weight per group, matched tasks only',
                status='exploratory, BBEH results known when grouped')


if __name__ == '__main__':
    verified = summary(load())
    print(canonical(verified).decode())
    print(digest(verified))
