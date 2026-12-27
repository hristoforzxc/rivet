"""Synthetic transformations with unseen palettes, positions and layouts."""
from copy import deepcopy
import unittest

from rivet.grid_search import search
from test_grid_search import grid, problem


class RelationalRules(unittest.TestCase):
    def check_predictions(self, examples, tests, wanted):
        data = problem(examples, tests)
        before = deepcopy(data)
        result = search(data, timeout_ms=1200)
        self.assertEqual(data, before)
        self.assertIn(result['status'], ('ambiguous', 'unique'), result)
        self.assertIn(list(map(grid, wanted)), [x['predictions'] for x in result['candidates']], result)

    def test_recolor_objects_by_aspect_across_unseen_sizes(self):
        self.check_predictions([
            ('220020200/000020000/000020000', '660010900/000010000/000010000'),
            ('030033303/030000000/000000000', '010066609/010000000/000000000'),
        ], ['70007777077/70000000077/70000000000/70000000000'],
           ['10006666099/10000000099/10000000000/10000000000'])

    def test_paint_by_object_area_instead_of_relative_rank(self):
        self.check_predictions([
            ('10110111/00000000', '30440555/00000000'),
            ('22202020/00002000', '55504030/00004000'),
        ], ['00070/70770/70000', '60880'], ['00050/40550/40000', '30440'])

    def test_repaint_the_main_object_with_the_color_of_a_unique_dot(self):
        self.check_predictions([
            ('11002/01000/00000', '22000/02000/00000'),
            ('00000/30044/00044', '00000/00033/00033'),
            ('77000/70000/00008', '88000/80000/00000'),
        ], ['00009/02200/02000', '00004/55500/00500'], ['00000/09900/09000', '00000/44400/00400'])

    def test_two_tone_stamp_around_separated_marks_clips_at_edges(self):
        self.check_predictions([
            ('0000000/0100010/0000000', '0200020/0110011/0000000'),
            ('00000/00300/00000/03000', '00200/00330/02000/03300'),
        ], ['70000/00000/00009'], ['77000/00002/00009'])

    def test_conflicting_examples_do_not_publish_a_rule(self):
        data = problem([('0340/0000', '0430/0000'), ('0340/0000', '0400/0000')], ['780/000'])
        self.assertEqual(search(data)['candidates'], [])

    def test_rotated_quadrants_preserve_relative_layout_and_new_colors(self):
        self.check_predictions([
            ('12/34', '1231/3442/2443/1321'),
            ('51/78', '5175/7881/1887/5715'),
        ], ['89/76'], ['8978/7669/9667/8798'])

    def test_scale_each_cell_by_number_of_distinct_colors(self):
        self.check_predictions([
            ('11/12', '1111/1111/1122/1122'),
            ('12/13', '111222/111222/111222/111333/111333/111333'),
        ], ['34/56', '777'], ['33334444/33334444/33334444/33334444/55556666/55556666/55556666/55556666', '777'])

    def test_select_panel_with_most_distinct_colors_across_separators(self):
        self.check_predictions([
            ('1118203/1118700', '203/700'),
            ('4568111/0008111', '456/000'),
        ], ['7708003/0778020'], ['003/020'])

    def test_rank_colors_by_frequency_with_variable_line_length(self):
        self.check_predictions([
            ('00133/23222', '231'),
            ('7744/5704/9544', '4759'),
        ], ['60660/40000'], ['64'])

    def test_complete_partial_copies_using_a_multicolor_prototype(self):
        self.check_predictions([
            ('012100200/001000000/000000000', '012101210/001000100/000000000'),
            ('000000000/030000300/000000660/000000060', '000000000/030000300/066000660/006000060'),
        ], ['000000000/009000900/000000800/000008880'],
           ['000000000/009000900/008000800/088808880'])

    def test_extend_a_lattice_by_the_observed_vector_not_by_unit_steps(self):
        self.check_predictions([
            ('0000000/0020000/0000200/0000000', '2000000/0020000/0000200/0000002'),
            ('00000/00300/00000/03000/00000/00000', '00000/00300/00000/03000/00000/30000'),
        ], ['0000000/0000050/0050000/0000000','00000000/00005000/05000000/00000000'],
           ['0000000/0000050/0050000/0000000','00000005/00005000/05000000/00000000'])

    def test_outline_each_disconnected_color_extent(self):
        self.check_predictions([
            ('100000/000030/001000/000003','111000/101033/111033/000033'),
            ('000040/000000/040000/007007','044440/040040/044440/007777'),
        ], ['00600/00000/40004/00000/00006'], ['00666/00606/44644/00606/00666'])

    def test_select_repeated_shape_even_when_its_color_changes(self):
        self.check_predictions([
            ('110030440/010030040/000030000', '11/01'),
            ('220050007/000050007/000050007', '5/5/5'),
        ], ['660002000/660002200/000000000/033000400/030000440'], ['20/22'])

    def test_simple_growth_outranks_extra_offsets_created_by_repeated_neighbors(self):
        data = problem([
            ('00000/00000/20202/00000/00000', '00000/11111/21212/11111/00000'),
            ('0000000/0000000/3030303/0000000/0000000', '0000000/1111111/3131313/1111111/0000000'),
        ], ['0000000/0005000/0000000'])
        self.assertEqual(search(data)['candidates'][0]['predictions'], [grid('0011100/0015100/0011100')])

    def test_extend_downward_restarting_at_each_new_marker(self):
        self.check_predictions([
            ('0100/0004/0200/0000', '0100/0104/0204/0204'),
            ('000/600/005/200/000', '000/600/605/205/205'),
        ], ['07000/00000/03009/00000'], ['07000/07000/03009/03009'])

    def test_mark_only_empty_intersections_of_occupied_rows_and_columns(self):
        self.check_predictions([
            ('30000/00040/00000', '30080/80040/00000'),
            ('00002/06000/00000/00030', '08082/06088/00000/08038'),
        ], ['0000/7000/0009/0000/0500'], ['0000/7808/8809/0000/8508'])

    def test_color_background_with_exactly_three_orthogonal_neighbors(self):
        self.check_predictions([
            ('06000/60600/00000/00300/00300', '06000/64600/00000/00300/00300'),
            ('0007/0700/7070/0700/7070', '0007/0700/7070/4740/7470'),
        ], ['00100/01010/00000/00002/00020'], ['00100/01410/00000/00002/00020'])
