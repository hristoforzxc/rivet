"""Layout rules must work on new positions, shapes and colors."""
from copy import deepcopy
import unittest

from rivet.grid_search import search
from test_grid_search import grid, problem


class LayoutTests(unittest.TestCase):
    def predict(self, pairs, src, wanted):
        data = problem(pairs, [src])
        before = deepcopy(data)
        result = search(data, timeout_ms=1200)
        self.assertEqual(before, data)
        self.assertIn(result['status'], ('unique', 'ambiguous'), result)
        self.assertIn([grid(wanted)], [c['predictions'] for c in result['candidates']], result)

    def test_replace_each_mark_by_same_small_two_color_tile(self):
        self.predict([('20/02', '3400/4300/0034/0043'), ('050', '003400/004300')],
                     '702/000', '340034/430043/000000/000000')

    def test_tile_with_relative_colors_and_varying_height(self):
        self.predict([('200/002', '220000/200000/000022/000020'), ('04/40', '0044/0040/4400/4000')],
                     '79', '7799/7090')

    def test_self_tiling_at_rarest_color(self):
        self.predict([('47/77','4700/7700/0000/0000'), ('11/31','0000/0000/1100/3100'),
                      ('92/99','0092/0099/0000/0000')], '66/65', '0000/0000/0066/0065')

    def test_self_tile_uses_the_complement_mask(self):
        self.predict([('20/02','0002/0020/0200/2000'),
                      ('33/30','0000/0000/0000/0003')], '07/77', '7000/0000/0000/0000')

    def test_histogram_orders_by_frequency_and_generalizes_to_more_colors(self):
        self.predict([('221/233/220','231/230/200/200/200'), ('48/88','84/80/80')],
                     '6677/9607/7665', '6795/6700/6700/6700/6000')

    def test_color_of_each_uniform_foreground_block(self):
        self.predict([('2007/0200/0033/1000','27/13'), ('0080/0408/1000/0000','48/10')],
                     '0509/5000/4000/0400', '59/40')

    def test_count_all_marks_as_an_indicator_strip(self):
        self.predict([('010/001','22000'), ('330/303','22220'), ('070','20000')],
                     '880/090', '22200')

    def test_count_foreground_using_a_variable_length_output(self):
        self.predict([('0011/0100','111'), ('303/003/300','3333')], '080/000', '8')

    def test_constant_corner_crop(self):
        self.predict([('012/345/678','45/78'), ('3456/7890/4321','90/21')],
                     '90217/13674/76195/24126', '95/26')

    def test_classify_by_axis_of_symmetry(self):
        self.predict([('010/101/000','6'), ('301/000/301','9'), ('220/010/000','9'),
                      ('707/777/000','6')], '0110/5225', '6')

    def test_read_colors_in_scan_order_including_background(self):
        self.predict([('550/550/002','5/0/2'), ('700/000/331','7/0/3/1')],
                     '0000/8878/7227', '0/8/7/2')

    def test_pick_largest_hollow_figure_color(self):
        self.predict([('333010/303011/333000','3'), ('2204444/2204004/0004444','4')],
                     '66608555/60608555/66608555', '6')

    def test_self_tile_fixed_symbol_with_different_frequencies(self):
        self.predict([('22/31','2222/3131/0000/0000'), ('72/77','0072/0077/0000/0000'),
                      ('02/02','0002/0002/0002/0002')], '20/82', '2000/8200/0020/0082')
