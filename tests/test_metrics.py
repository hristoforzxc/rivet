import json
import unittest

from bench import metrics


def study(*suites, kind='pilot'):
    slots, rows = [], []
    for suite, tasks, repeats in suites:
        for task in range(tasks):
            for repeat in range(repeats):
                for product in ('rivet', 'freehand', 'opencode'):
                    key = str(len(slots))
                    slots.append(dict(key=key, suite=suite, task=f'{suite}-{task}',
                                      repeat=repeat, product=product))
                    rows.append(dict(key=key, attempt=1, reason='', elapsed=task + 1.0,
                                     status='pass' if product == 'rivet' else 'fail',
                                     api=dict(input=0, output=0, calls=0, events=[])))
    return dict(kind=kind, id='abc', slots=slots), rows


class MetricsTests(unittest.TestCase):
    def test_effort_tracks_upstream_completion_even_when_validation_rejects_it(self):
        plan, rows = study(('mbpp', 1, 1))
        cases = [
            (dict(completed=True, failure='protocol', reason='response_effort', effort='high'), {'high': 1}),
            (dict(completed=True, failure='protocol', reason='invalid_usage', effort='medium'), {'medium': 1}),
            (dict(completed=False, failure='budget', reason='max_output_tokens', effort='medium'), {}),
            (dict(completed=False, effort='low'), {}),
            (dict(failure='protocol', reason='response_effort', effort='low'), {'low': 1}),
            (dict(failure='protocol', reason='response_failed', effort='medium'), {}),
        ]
        for event, expected in cases:
            with self.subTest(event=event):
                rows[0].update(status='infra', reason='rejected')
                rows[0]['api'].update(calls=1, events=[event])
                summary = metrics.summarize(plan, rows)
                self.assertEqual(summary['totals']['effort'], expected)
                self.assertEqual(summary['costs']['rivet']['effort'], expected)
                self.assertEqual(summary['suites']['mbpp']['matched'], 0)

    def test_unmatched_and_infra_costs_but_only_matched_quality_and_latency(self):
        plan, rows = study(('mbpp', 3, 1))
        rows[1]['status'], rows[2]['status'] = 'budget', 'client'
        rows[3].update(status='fail', attempt=2, elapsed=6.0)
        rows[6].update(elapsed=100.0, api=dict(input=7, output=2, calls=1, events=[
            dict(failure=None, effort='medium', attempts=[{'http': 200}])]))
        rows[8].update(status='infra', reason='timeout')
        rows.append(dict(key='3', status='infra', reason='timeout', attempt=1, elapsed=50.0,
                         api=dict(input=30, output=8, calls=2, events=[
                             dict(failure=None, requested_effort='high', effort='medium',
                                  attempts=[{'http': 503}, {'http': 200}]),
                             dict(failure='timeout', effort='low', attempts=[{'http': None}])])))
        result = metrics.summarize(plan, rows)
        self.assertEqual((result['valid'], result['planned'], result['infra']), (8, 9, 2))
        self.assertEqual(result['infra_by_reason'], {'timeout': 2})
        self.assertFalse(result['complete'])
        self.assertEqual(result['totals']['effort'], {'medium': 2})
        self.assertEqual(result['totals']['seconds'], 169)
        cost = result['costs']['rivet']
        self.assertEqual((cost['input'], cost['output'], cost['calls']), (37, 10, 3))
        self.assertEqual((cost['retries'], cost['reruns'], cost['seconds']), (1, 1, 157))
        suite = result['suites']['mbpp']
        self.assertEqual(suite['matched'], 2)
        rivet = suite['products']['rivet']
        self.assertEqual((rivet['passed'], rivet['median'], rivet['p95']), (1, 3.5, 6))
        self.assertEqual((rivet['cost']['seconds'], rivet['cost']['input']), (7, 0))
        for pair in suite['pairs'].values():
            self.assertEqual((pair['wins'], pair['losses'], pair['ties']), (1, 0, 1))
        self.assertIn('timeout', metrics.markdown(result))

    def test_exact_public_pairing_excludes_ties_and_handles_no_discordance(self):
        plan, rows = study(('humaneval', 20, 1))
        for i in range(20):
            rows[i * 3]['status'] = rows[i * 3 + 2]['status'] = 'pass' if i < 6 else 'fail'
        rows[19]['status'] = 'pass'
        suite = metrics.summarize(plan, rows)['suites']['humaneval']
        self.assertEqual(suite['products']['rivet']['p95'], 19)
        pair = suite['pairs']['freehand']
        self.assertEqual((pair['wins'], pair['losses'], pair['ties']), (6, 1, 13))
        self.assertEqual((pair['delta'], pair['delta_pp'], pair['p']), (5, 25, 0.125))
        self.assertEqual(suite['pairs']['opencode']['p'], 1)

    def test_no_observations_produces_no_estimates(self):
        plan, _ = study(('humaneval', 1, 1))
        result = metrics.summarize(plan, [])
        self.assertFalse(result['lead'])
        suite = result['suites']['humaneval']
        self.assertIsNone(suite['products']['rivet']['median'])
        self.assertIsNone(suite['pairs']['freehand']['p'])
        self.assertIn('Пилот', metrics.markdown(json.loads(json.dumps(result, allow_nan=False))))

    def test_lead_requires_full_coverage_and_strict_advantage_over_each_peer(self):
        plan, rows = study(('workshop', 8, 4), ('humaneval', 164, 1), ('mbpp', 427, 1), kind='full')
        result = metrics.summarize(plan, rows)
        self.assertTrue(result['complete'])
        self.assertTrue(result['lead'])
        self.assertEqual(result['planned'], 1869)
        self.assertIsNone(result['suites']['workshop']['pairs']['opencode']['p'])
        self.assertIn('Мак-Немара', metrics.markdown(result))
        self.assertFalse(metrics.summarize(dict(plan, kind='pilot'), rows)['lead'])
        self.assertFalse(metrics.summarize(plan, rows[:-1])['lead'])
        self.assertFalse(metrics.summarize(dict(plan, slots=plan['slots'][:-3]), rows[:-3])['lead'])
        for row in rows[2:96:3]:
            row['status'] = 'pass'
        self.assertFalse(metrics.summarize(plan, rows)['lead'])

    def test_repeat_counts_cannot_substitute_for_distinct_tasks(self):
        plan, rows = study(('workshop', 16, 2), ('humaneval', 82, 2), ('mbpp', 427, 1), kind='full')
        result = metrics.summarize(plan, rows)
        self.assertTrue(result['complete'])
        self.assertFalse(result['lead'])
        self.assertIsNone(result['suites']['humaneval']['pairs']['freehand']['p'])

    def test_rejects_unknown_attempt_and_ambiguous_matches(self):
        plan, rows = study(('workshop', 1, 1))
        with self.assertRaises(ValueError):
            metrics.summarize(plan, rows + [dict(rows[0], key='unknown', status='infra')])
        with self.assertRaises(ValueError):
            metrics.summarize(plan, rows + [dict(rows[0], status='fail', attempt=2)])
        plan['slots'][1]['product'] = 'rivet'
        with self.assertRaises(ValueError):
            metrics.summarize(plan, rows)
