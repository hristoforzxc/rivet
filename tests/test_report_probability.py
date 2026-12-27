"""Synthetic report checks. No corpus, cached submissions, profile or networking."""

import unittest

from bench import metrics
from tools import arc_compare, holdout


def _rows(slots):
    # This models the minimal fields consumed by both reporting functions.
    event = dict(model='gpt-6.2-sol', sent_effort=None, effort=None, max_output_tokens=8192,
                 attempts=[dict(http=200)], completed=True, usage=dict(input_tokens=2, output_tokens=1),
                 failure=None, reason='')
    api = dict(events=[event], calls=1, input=2, output=1, failure=None, reason='')
    return [dict(key=s['key'], attempt=1, status='pass' if s['product'] == 'rivet' else 'fail',
                 hits=[s['product'] == 'rivet'], elapsed=1, api=api) for s in slots]


def _plan(kind, slots):
    return dict(id='synthetic', kind=kind, slots=slots, tasks={s['task']: '' for s in slots},
                peers={'freehand': {'version': '0.1.5'}, 'opencode': {'version': '2.4.5'}},
                calls=10, seconds=240, output=8192, model='gpt-6.2-sol', observed_effort_required=None)


class ReportProbabilityTests(unittest.TestCase):
    def _check(self, module, plan, peer_label, n):
        summary = module.summarize(plan, _rows(plan['slots']))
        true_p = metrics._mcnemar(n, 0)
        self.assertEqual(true_p, 2 ** (1 - n))
        self.assertEqual(summary['pairs']['freehand']['p'], true_p)
        report = module.markdown(plan, summary)
        prefix = f'| {peer_label} | {n} | 0 | 0 |'
        row, = [line for line in report.splitlines() if line.startswith(prefix)]
        p = float(row.split('|')[-2].strip().replace(',', '.'))
        self.assertGreater(p, 0, row)
        self.assertAlmostEqual(p, true_p, delta=true_p / 1000, msg=row)

    def test_replication_report_keeps_small_probability_nonzero(self):
        ids = tuple(f'{suite}-{i}' for i in range(8) for suite in ('humaneval', 'mbpp'))
        plan = _plan('replication', holdout._schedule(ids))
        plan.update(selection={'per_suite': 8}, versions={'baseline': '0.9.0', 'rivet': '0.11.0'})
        self._check(holdout, plan, 'freehand', 16)

    def test_arc_report_retains_significant_digits(self):
        ids = tuple(f'synthetic-{i}' for i in range(8))
        products = ['rivet', 'freehand', 'opencode']
        plan = _plan('arc-agi-2-public-8', arc_compare._schedule(ids, products))
        plan.update(inputs={t: 1 for t in ids}, products=products, rivet_only=False, rivet='0.11.0')
        self._check(arc_compare, plan, 'FreeHand', 8)


if __name__ == '__main__':
    unittest.main()
