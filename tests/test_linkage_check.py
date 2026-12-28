"""Independent scoring checks for the generated record linkage experiment."""

from collections import defaultdict
from itertools import combinations
from random import Random
from unittest import TestCase

from tools import linkage_check as simulation


def pairs(assignments):
    groups = defaultdict(list)
    for name, labels in sorted(assignments.items()):
        for i, cluster in enumerate(labels):
            groups[cluster].append((name, i))
    return {pair for members in groups.values() for pair in combinations(members, 2)}


class SimulationTests(TestCase):
    def test_contingency_counts_every_implied_pair_including_intrasource_errors(self):
        rng = Random(4178)
        for _ in range(80):
            truth = {name: rng.sample(range(10), 7) for name in ('a', 'b', 'c')}
            pred = {name: [rng.randrange(10) for _ in rows] for name, rows in truth.items()}
            p, q = pairs(pred), pairs(truth)
            m, n, k = len(p), len(q), len(p & q)
            self.assertEqual(simulation.metrics(pred, truth), dict(truth=n, predicted=m, matched=k,
                             precision=round(k/m, 6), recall=round(k/n, 6), f1=round(2*k/(m+n), 6)))
        self.assertIsNone(simulation.metrics({'a': [1]}, {'a': [2]})['f1'])
        for pred in ({}, {'a': [1, 2]}, {'a': [], 'b': [1]}):
            with self.assertRaises(ValueError):
                simulation.metrics(pred, {'a': [1]})

    def test_simulation_is_repeatable_and_includes_all_conditions(self):
        report = simulation.evaluate(count=30, seed=24)
        self.assertEqual(report, simulation.evaluate(count=30, seed=24))
        self.assertEqual(tuple(report['cases']), simulation.CASES)
        self.assertEqual(len({c['data_sha256'] for c in report['cases'].values()}), len(simulation.CASES))
        for case in report['cases'].values():
            self.assertEqual(len({case[k]['truth'] for k in ('name_date', 'exact_union', 'rivet')}), 1)
        for name in ('name_date', 'exact_union', 'rivet'):
            self.assertEqual(report['cases']['clean'][name]['f1'], 1)

    def test_bad_simulation_configuration_is_rejected(self):
        for settings in [('unknown', 30), ('clean', 0), ('shared', 8001), ('sparse', 100.0)]:
            with self.assertRaises(ValueError):
                simulation.generate(*settings, seed=1)
