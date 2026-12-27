"""Synthetic checks for choosing between programs with perfect training fits."""
import unittest
from copy import deepcopy
from time import perf_counter_ns

from rivet.grid_ranking import _structure, ordered, paired_colors, simple_fit
from rivet.grid_search import _Scene, _Search, search
from test_grid_search import grid, problem


class Ranking(unittest.TestCase):
    def test_complete_observed_color_exchanges_and_leave_other_colors_alone(self):
        data = problem([('1138/2228', '2248/1118'), ('831/281', '842/182')],
                       ['4321', '19/48', '4321'])
        original = deepcopy(data)
        for palette in (list(range(10)), [7, 4, 1, 5, 0, 9, 8, 2, 6, 3]):
            def recolor(g):
                return [[palette[c] for c in row] for row in g]
            task = {k: [{name: recolor(g) for name, g in pair.items()} for pair in pairs]
                    for k, pairs in data.items()}
            before = deepcopy(task)
            result = search(task, timeout_ms=1200)
            self.assertEqual(task, before)
            self.assertEqual(result['status'], 'ambiguous')
            expected = [recolor(grid(s)) for s in ('3412', '29/38', '3412')]
            self.assertEqual(result['candidates'][0]['predictions'], expected)
            self.assertIn([recolor(grid(s)) for s in ('4412', '29/48', '4412')],
                          [c['predictions'] for c in result['candidates']])
        self.assertEqual(data, original)

    def test_exchange_requires_evidence_and_consistency(self):
        for src, dst in [('12', '34'), ('123', '231'), ('1234', '2144'),
                         ('1234', '2155'), ('1231', '2145'), ('12', '21'), ('12', '2/1')]:
            with self.subTest(src=src, dst=dst):
                self.assertIsNone(paired_colors([grid(src)], [grid(dst)]))

    def test_inconsistent_output_size_does_not_trigger_the_exchange(self):
        self.assertIsNone(paired_colors([grid('123'), grid('4')], [grid('214'), grid('44')]))

    def test_repaint_one_class_and_preserve_unseen_colors(self):
        for targets, expected in [(('09003/09900', '50009/00999'), '00005/99400/99008'),
                                  (('01009/01100', '90002/00222'), '00009/22900/22009')]:
            data = problem([('01003/01100', targets[0]), ('50002/00222', targets[1])],
                           ['00005/22400/22008'])
            result = search(data, timeout_ms=1200)
            self.assertEqual(result['candidates'][0]['predictions'], [grid(expected)])

    def test_palette_evidence_counts_distinct_examples_only(self):
        def complexity(examples):
            engine = _Search(problem(examples, ['21']), 10, perf_counter_ns()+10**9)
            engine.scenes = [_Scene(a, 0) for a in engine.inputs]
            engine.offer('identity', 0, lambda s: s.g, recolor=True)
            return engine.result(1, False)['candidates'][0]['complexity']
        scarce = [('1111', '2222'), ('345', '345')]
        self.assertEqual(complexity(scarce), complexity(scarce + [scarce[0]]))
        self.assertGreater(complexity(scarce), complexity(scarce + [('13', '23')]))

    def test_structural_evidence_requires_a_single_transition(self):
        a = grid('000/000/000')
        self.assertEqual(_structure(a, grid('220/220/000')), {'solid rectangle', 'contiguous repaint'})
        self.assertEqual(_structure(a, grid('220/020/000')), {'contiguous repaint'})
        for rows in ('000/000/000', '100/002/000', '100/010/000', '110/220/000'):
            self.assertFalse(_structure(a, grid(rows)))
        self.assertFalse(_structure(a, grid('200/000/000'), require_evidence=True))
        self.assertEqual(_structure(a, grid('200/000/000')), {'contiguous repaint'})

    def test_both_tile_axes_are_checked_separately(self):
        a = grid('12/34')
        self.assertEqual(_structure(a, grid('1212/3434/1212/3434')),
                         {'repeated columns', 'repeated rows'})
        self.assertEqual(_structure(a, grid('1212/3456/1212/3456')), {'repeated rows'})
        self.assertEqual(_structure(a, grid('1212/3434/5656/7878')), {'repeated columns'})
        self.assertFalse(_structure(a, grid('121/343/121')))

    def test_only_shared_geometry_affects_order_and_no_fit_is_discarded(self):
        def forecast(s):
            return (tuple(map(bytes, grid(s))),)
        inputs = [grid(s) for s in ['00/00', '00/00/00', '000/000']]
        answers = [grid('77/77'), grid('00/77/77')]
        strip, box = forecast('777/000'), forecast('077/077')
        groups = {strip: ((2, 5, 'strip'), 9), box: ((6, 3, 'box'), 1)}
        self.assertEqual([key for key, _ in ordered(inputs, answers, groups, perf_counter_ns)], [box, strip])
        answers[1] = grid('77/00/00')
        self.assertEqual([key for key, _ in ordered(inputs, answers, groups, perf_counter_ns)], [strip, box])
        self.assertTrue(simple_fit(groups))
        self.assertFalse(simple_fit({box: groups[box]}))
        self.assertFalse(simple_fit({}))

    def test_expired_ranking_retains_full_candidates_as_truncated(self):
        engine = _Search(problem([('1', '2'), ('3', '4')], ['5']), 10, 0)
        engine.groups = {((bytes([v]),),): ((v, 1, str(v)), 1) for v in (2, 3)}
        result = engine.result(2, False)
        self.assertEqual(result['status'], 'truncated')
        self.assertEqual([c['predictions'] for c in result['candidates']], [[[[2]]], [[[3]]]])

