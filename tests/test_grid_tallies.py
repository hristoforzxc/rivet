"""Synthetic tests for compact chart generation and topology."""
from copy import deepcopy
from time import perf_counter_ns
import unittest

from rivet import grid_tallies as tallies
from rivet.grid_search import _Scene, _Search, _transpose
from test_grid_search import grid, problem


class TallyTests(unittest.TestCase):
    def test_only_a_continuous_path_connects_equal_endpoints(self):
        for g, result in [('110011/112211', [[2]]), ('110011/112011', [[0]]),
                          ('112011/110211', [[0]]), ('11022011022/11022011022', None)]:
            self.assertEqual(tallies._bridge(_Scene(grid(g), 0)), result)
            self.assertEqual(tallies._bridge(_Scene(_transpose(grid(g)), 0)), result)

    def test_classification_by_connectivity_rejects_unseen_classes(self):
        examples = [('220/000/000', '7'), ('000/003/003', '7'),
                    ('202/000/000', '6'), ('000/003/030', '6')]
        for g, status in [('004/004/000', 'unique'), ('400/040/004', 'none')]:
            data = problem(examples, [g])
            original = deepcopy(data)
            engine = _Search(data, 20, perf_counter_ns()+10**9)
            engine.scenes = [_Scene(image, 0) for image in engine.inputs]
            pairs = list(zip(engine.scenes, engine.answers))
            tallies.infer_tallies(engine, pairs, [(1, 1)]*len(pairs))
            result = engine.result(4, False)
            self.assertEqual(result['status'], status)
            if status == 'unique':
                self.assertEqual(result['candidates'][0]['predictions'], [[[7]]])
            self.assertEqual(data, original)

    def test_chart_orders_frames_by_their_mark_count(self):
        g = _Scene(grid('3333022222/3113022122/3333022222'), 0)
        self.assertEqual(tallies._interior_chart(g), grid('20/33'))
        for line in ('3103022122', '3113022422', '3113000102'):
            g = _Scene(grid('3333022222/'+line+'/3333022222'), 0)
            self.assertIsNone(tallies._interior_chart(g))

    def test_pack_interior_areas_one_outline_per_row(self):
        s = _Scene(grid('22220333/20020303/20020333/22220000'), 0)
        self.assertEqual(tallies._interior_chart(s, (3,3)), grid('222/200/300'))
        self.assertIsNone(tallies._interior_chart(s, (2,3)))
        opened = _Scene(grid('22020333/20020303/20020333/22220000'), 0)
        self.assertIsNone(tallies._interior_chart(opened, (3,3)))

    def test_snake_places_each_point_in_column_order(self):
        s = _Scene(grid('20090/05800'), 0)
        self.assertEqual(tallies._ordered_points(s, (2,3)), grid('258/009'))
        self.assertIsNone(tallies._ordered_points(_Scene(grid('20090/25800'), 0), (2,3)))
        self.assertIsNone(tallies._ordered_points(_Scene(grid('25793'), 0), (2,2)))

    def test_measure_empty_part_of_a_container(self):
        s = _Scene(grid('5005/5005/5005/5005/5335/5555'), 0)
        self.assertEqual(tallies._empty_level(s, (2,3)), grid('333/003'))
        for g in ('5005/5305/5335/5555', '0005/5005/5335/5555', '5005/5005/5335/5505'):
            self.assertIsNone(tallies._empty_level(_Scene(grid(g), 0), (2,3)))
