"""Synthetic tests with fresh grid sizes and palettes."""
from copy import deepcopy
import unittest

from rivet.grid_search import search
from test_grid_search import grid, problem


class Cases(unittest.TestCase):
    def predict(self, examples, src, expected):
        data = problem(examples, [src])
        old = deepcopy(data)
        result = search(data, timeout_ms=1200)
        self.assertEqual(data, old)
        self.assertIn(result['status'], ('unique','ambiguous'), result)
        self.assertIn([grid(expected)], [c['predictions'] for c in result['candidates']], result)

    def test_count_solid_squares_of_requested_color(self):
        self.predict([('22033/22033/00000/00200','4000'),
                      ('22220/22220/03000','4400'),
                      ('022022/022022/300000/220003/220003','4440')],
                     '32233/02200/00000/22000/22000', '4400')

    def test_indicator_uses_checkerboard_order(self):
        self.predict([('070/000','500/000/000'), ('707/000','505/000/000'),
                      ('077/070','505/050/000')], '7707/0007', '505/050/500')

    def test_fixed_width_snake(self):
        self.predict([('3355/5000','999/099'), ('0055/0000','990/000'),
                      ('2000/2250','999/009')], '022/050', '999/000')

    def test_diagonal_from_number_of_components(self):
        self.predict([('20002/22000','20/02'), ('030003/030000/000330','300/030/003')],
                     '6060/6000/0006/6600','6000/0600/0060/0006')

    def test_largest_tied_columns_sorted_by_position(self):
        self.predict([('0030/2030/0030','3/3/3'), ('5004/5504/0004','54/54/54')],
                     '4000300/4077300/4070300', '473/473/473')

    def test_fill_grid_with_color_of_largest_rectangle(self):
        self.predict([('330222/330202/000222','22/22'), ('77000/77006/77006','77/77')],
                     '555000/505088/555088', '55/55')

    def test_symmetry_picks_object_without_regard_to_location(self):
        self.predict([('3304440/0300400','444/040'), ('2220666/2020060/2000000','666/060')],
                     '990777/090707/090000', '777/707')

    def test_read_the_center_of_a_monochrome_ring(self):
        self.predict([('200003/005550/005250/005550','2'),
                      ('33340/39300/33300','9')], '08000/01110/01410/01110', '4')

    def test_repeated_hollow_contour_with_ink_inside(self):
        self.predict([('033330/032230/030030/033330/002000','220/000'),
                      ('0444400/0450400/0444405','500/000')],
                     '777770/781070/708070/777770', '881/000')

    def test_object_color_mode_and_shape_ties_are_rejected(self):
        from rivet.grid_counts import _largest_bars, _symmetric
        from rivet.grid_search import _Scene
        self.assertIsNone(_largest_bars(_Scene(grid('02/03'),0)))
        self.assertIsNone(_symmetric(_Scene(grid('00550/66000'),0), 4, False))

    def test_most_repeated_colored_shape_can_touch_another_color(self):
        self.predict([('10100220/01000200/00000000/10100000/01000033','101/010'),
                      ('00009900/66009000/06000000/00000022/66000022/06000000','66/06')],
                     '3007700/0337700/0000000/3004400/0330040', '300/033')

    def test_enclosing_color_of_a_hole_with_thick_walls(self):
        self.predict([('8822222/8822222/0022022/0022222/0022222','2'),
                      ('4444000/4004077/4444077','4')],
                     '77770888/77770808/77770888', '8')

    def test_prefer_geometric_size_for_rectangular_contours(self):
        self.predict([('11102222/10102002/11102222','22/22'),
                      ('77770444/70070404/70070444/77770000','77/77')],
                     '6666609999999/6000609000009/6000609999999/6000600000000/6666600000000', '66/66')
