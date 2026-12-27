"""Structural rules use a fresh palette, shape or arrangement at prediction time."""
from copy import deepcopy
import unittest

from rivet.grid_search import _Scene, search
from test_grid_search import grid, problem


class RegionRules(unittest.TestCase):
    def predict(self, examples, source, expected):
        data = problem(examples, [source])
        saved = deepcopy(data)
        result = search(data, timeout_ms=1200)
        self.assertEqual(saved, data)
        self.assertIn(result['status'], ('unique', 'ambiguous'), result)
        self.assertEqual(result['candidates'][0]['predictions'], [grid(expected)], result)

    def test_trim_from_left_of_each_irregular_shape(self):
        self.predict([('111002222/011100222/000000220', '001000022/001100022/000000020'),
                      ('0003300/0333300/0000033', '0003300/0003300/0000000')],
                     '05500000/00555500/00555550', '00000000/00055500/00055550')

    def test_minimum_marker_count_in_composite_components(self):
        self.predict([('41404140414/44104440441/44404440441', '41400000414/44100000441/44400000441'),
                      ('666660066/662620026/626660066', '666660000/662620000/626660000')],
                     '989909989/988909989/999909999', '989900000/988900000/999900000')

    def test_reference_axis_is_last_column(self):
        self.predict([('0010101/0100010', '0080808/0100010'),
                      ('010100/001011', '080800/001018')],
                     '01100110/10011011', '08100810/10081018')

    def test_rotate_colors_in_order_of_distinct_corners(self):
        self.predict([('11342/13442/33433/73463/77466', '77341/73441/33433/63423/66422'),
                      ('33333/34343/44544/24546/22246', '22222/24242/44544/64543/66643')],
                     '88811/84441/44444/24543/22233', '22288/24448/44444/34541/33311')

    def test_learn_tiles_when_adjacent_copies_merge(self):
        self.predict([('11111/11000/00000/01100/01111/00011', '77222/77000/00000/07700/07777/00077'),
                      ('05555555/05555000/00000000/00555000', '07777222/07777000/00000000/00222000')],
                     '03333300/00003300/00000000/00333000', '02227700/00007700/00000000/00222000')

    def test_ambiguous_or_exhausted_cover_has_no_result(self):
        from rivet.grid_regions import _tile_cover
        scene = _Scene(grid('44/44'), 0)
        pieces = {((0, 0), (0, 1)): 6, ((0, 0), (1, 0)): 7}
        self.assertIsNone(_tile_cover(scene, pieces))
        self.assertIsNone(_tile_cover(scene, pieces, budget=1))
        self.assertIsNone(_tile_cover(_Scene(grid('400/404'), 0), pieces))
        self.assertIsNone(_tile_cover(_Scene([[1]*30 for _ in range(30)], 0), pieces))
        self.assertEqual(_tile_cover(scene, dict.fromkeys(pieces, 6)), grid('66/66'))

    def test_learned_markers_match_all_occurrences_with_overlap(self):
        self.predict([('2200044/4040444/4440000', '2222244/4040444/4442222'),
                      ('307070/337000/777770', '307370/337330/777770')],
                     '1111001/4401101/0400011', '1111441/4401141/0400011')

    def test_variable_dividers_do_not_count_as_regions(self):
        self.predict([('0900090/9999999/0900090/9999999/0900090',
                       '1900090/9999999/0922290/9999999/0900093'),
                      ('00606060600/66666666666/00606060600/00606060600/66666666666/00606060600',
                       '11606060600/66666666666/00606260600/00606260600/66666666666/00606060633')],
                     '08080/88888/08080/88888/08080/88888/08080/88888/08080',
                     '18080/88888/08080/88888/08280/88888/08080/88888/08083')

    def test_squares_step_down_and_wrap_to_maximum_size(self):
        self.predict([('11100000/11100000/11100200/00000000/00000000',
                       '00022222/01022222/00022222/00022222/00022222'),
                      ('333330444/333330444/333330444/333330000/333330000',
                       '000000000/033300040/033300000/033300000/000000000')],
                     '000000000/000000888/007000888/000000888/000000000',
                     '777770000/777770000/777770080/777770000/777770000')

    def test_template_for_arrangement_of_separate_shapes(self):
        self.predict([('230011011/400010010/000000000/000011000/000010000',
                       '230022033/400020030/000000000/000044000/000040000'),
                      ('550550000/500500038/000000020/550000000/500000000',
                       '330880000/300800038/000000020/220000000/200000000')],
                     '000077077/056077077/010000000/000077000/000077000',
                     '000055066/056055066/010000000/000011000/000011000')

    def test_recolor_by_corner_legend_with_non_square_field(self):
        self.predict([('236666/486666/660505/665500/660550/665005',
                       '236666/486666/660203/662200/660480/664008'),
                      ('000099/100199/001099/010099/999928/999937',
                       '000099/200899/007099/030099/999928/999937')],
                     '55555592/55555513/08008055/80080855/80080855/08880055',
                     '55555592/55555513/09002055/90020255/10030355/01130055')

    def test_reflect_colored_block_into_a_solid_target(self):
        self.predict([('012300444/033200444', '012300321/033200233'),
                      ('88800716/88800671', '61700716/17600671')],
                     '00770/00770/00770/00000/00230/00120/00130',
                     '00320/00210/00310/00000/00230/00120/00130')

    def test_repeated_pattern_has_a_separate_origin_in_each_field(self):
        self.predict([('9999999999/9110090000/9100090000/9999990050/9999990055/9999999999',
                       '9999999999/9111195050/9101095555/9999995050/9999995555/9999999999'),
                      ('99999999/93000009/93300009/90000009/90000009/99999999',
                       '99999999/93030309/93333339/93030309/93333339/99999999')],
                     '99999999/99000099/99000099/99006099/99006699/99999999',
                     '99999999/99606099/99666699/99606099/99666699/99999999')

    def test_distinct_corner_colors_may_exclude_a_common_divider(self):
        self.predict([('11722/11722/77777/33744/33744', '33711/33711/77777/44722/44722'),
                      ('1177/1172/7772/3332', '3377/3371/7771/2221')],
                     '5577/5778/5778/7788', '8877/8775/8775/7755')

    def test_square_windows_with_noise_of_any_color(self):
        self.predict([('333313/333311/333320/003323', '777713/777711/777720/003323'),
                      ('22333/22333/12333/34566', '22777/22777/12777/34566')],
                     '119999/219999/889999/880229', '117777/217777/887777/880229')

    def test_all_monochrome_squares_in_mixed_noise(self):
        self.predict([('33312444/33323444/33303444/01310312', '77712777/77723777/77703777/01310312'),
                      ('110222/114222/150222/666600/666611/666611', '110777/114777/150777/777700/777711/777711')],
                     '11120999/11190999/11180999/11080880', '77720777/77790777/77780777/11080880')

    def test_center_stencil_does_not_apply_half_a_grid(self):
        from rivet.grid_regions import _color_centers
        s = _Scene(grid('2220011/2220011/2220000'), 0)
        self.assertIsNone(_color_centers(s, {(0,0): 5}))

    def test_center_island_belongs_to_the_surrounding_shape(self):
        from rivet.grid_regions import _color_centers
        s = _Scene(grid('11111/10001/10101/10001/11111'), 0)
        self.assertEqual(_color_centers(s, {(0,0): 5, (1,0): 7}), grid('11111/10001/10501/10001/11111'))

    def test_conflicting_donors_or_ambiguous_inner_background_are_rejected(self):
        from rivet.grid_regions import _copy_blocks, _repeat_fields
        self.assertIsNone(_copy_blocks(_Scene(grid('22034056/22043065'),0), lambda g:g))
        self.assertIsNone(_repeat_fields(_Scene(grid('1212/2121'),0)))

    def test_boxes_around_markers_separated_by_a_small_gap(self):
        self.predict([('20200000/00300002/02000200', '24200000/44400442/42400244'),
                      ('002110/210110/000002/000020', '442110/244110/000042/000024')],
                     '120211111/111111112/211111211', '424211111/444411442/244411244')

    def test_local_center_stencil_ignores_missing_cells(self):
        self.predict([('111110011111/111110011111/111110011011/111110011111/111110011111',
                       '111110011111/112110011211/134510013051/116110011611/111110011111'),
                      ('000000/022222/022022/022222/022222/022222',
                       '000000/022222/022022/023452/022622/022222')],
                     '33333/33333/30333/33033/33333', '33333/33233/30453/33033/33333')

    def test_shape_key_marks_all_matching_tiles_and_the_ink_between(self):
        self.predict([('66010011/60011010', '66070066/60077060'),
                      ('33022/30022/00000/22022/22002/00000/22022/20022',
                       '33022/30022/00000/77022/77002/00000/33022/30022')],
                     '99022022022/90022002020', '99077077099/90077007090')


if __name__ == '__main__':
    unittest.main()
