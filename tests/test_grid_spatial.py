"""Bounds, layers and color correspondences on new shapes and palettes."""
from copy import deepcopy
import unittest

from rivet.grid_search import _Scene, search
from rivet.grid_spatial import (_frame_crosses, _match_axis, _miniature, _next_rod,
                                _panel_union, _ring_colors, _spatial_key, _layers,
                                _stacked_squares, _arm_marks, _region_votes, _merge_pieces)
from test_grid_search import grid, problem


class SpatialRules(unittest.TestCase):
    def predict(self, examples, source, expected):
        task = problem(examples, [source])
        original = deepcopy(task)
        result = search(task, timeout_ms=1200)
        self.assertEqual(task, original)
        self.assertIn(result['status'], ('unique', 'ambiguous'), result)
        self.assertEqual(result['candidates'][0]['predictions'], [grid(expected)], result)

    def test_reverse_visible_layers_of_crossing_rectangles(self):
        self.predict([('001110/001110/222220/222220/001110', '001110/001110/221110/221110/001110'),
                      ('004444/004444/333344/333344/333300', '004444/004444/334444/334444/333300')],
                     '00800/99899/00800/00800', '00800/99999/00800/00800')

    def test_spatial_key_uses_coordinate_groups_and_unequal_spacing(self):
        self.predict([('85500011000/55500011000/25400000000/00000000011/00000010001',
                       '85500088000/55500088000/25400000000/00000000044/00000020004'),
                      ('00003300000255/00003000000555/00000000330559/00000000330555/00330000000755',
                       '00002200000255/00002000000555/00000000990559/00000000990555/00770000000755')],
                     '47700000990/77700000900/77600000000/77700000009/87700000099/00000000000/00000099000',
                     '47700000440/77700000400/77600000000/77700000006/87700000066/00000000000/00000088000')

    def test_accent_follows_one_end_to_the_next_larger_rod(self):
        self.predict([('50010010/10010010/00010010/00010010/00000010/00000010',
                       '10050010/10050010/00010010/00010010/00000010/00000010'),
                      ('02002000/02002000/07002000/07002000/00002000/00002000',
                       '02002000/02002000/02002000/02007000/00007000/00007000')],
                     '8080300/8080300/8080300/8080800/8080800/8080800/8000000/8000000',
                     '3080800/3080800/3080800/3080800/8080800/8080800/8000000/8000000')

    def test_project_unequal_arms_to_opposite_frame_edges(self):
        self.predict([('1111111/1000001/1030001/1333301/1030001/1000001/1111111',
                       '1111111/1000001/1030001/3333308/1030001/1000001/1111111'),
                      ('444444/402004/422204/402004/402004/444444',
                       '442444/402004/422204/402004/402004/448444')],
                     '555555/500905/599995/500905/500005/555555',
                     '555555/500905/899999/500905/500005/555555')

    def test_key_in_center_moves_to_the_region_with_a_selected_marker(self):
        self.predict([('11011101/11011101/00000000/11033301/16039301/11033301/00000000/11011101',
                       '11011101/11011101/00000000/11033301/19093301/11033301/00000000/11011101'),
                      ('22022206/00000000/22033302/22039302/22033302/00000000/22022202',
                       '22022209/00000000/22033902/22033302/22033302/00000000/22022202')],
                     '50555055/00000000/50333055/50393055/50333055/00000000/50555056',
                     '50555055/00000000/50333055/50333055/50339055/00000000/50555059')

    def test_ring_of_frames_passes_each_interior_color_to_previous_shape(self):
        self.predict([('1110222/1310242/1110222/0000000/7770888/7570868/7770888',
                       '1110222/1410262/1110222/0000000/7770888/7370858/7770888'),
                      ('000999000/000979000/000999000/000000000/999000999/929000939/999000999',
                       '000999000/000939000/000999000/000000000/999000999/979000929/999000999')],
                     '44400444/48400424/44400444/00000000/00000444/00000464/00000444',
                     '44400444/42400464/44400444/00000000/00000444/00000484/00000444')

    def test_reject_ties_across_key_bands_but_allow_ties_within_band(self):
        self.assertIsNone(_match_axis([0, 0, 3], [1, 2, 2]))
        self.assertEqual(_match_axis([4, 2, 2], [7, 1, 1]), [7, 1, 1])
        self.assertIsNone(_spatial_key(_Scene(grid('225000110/555000110/554000000/000000001'), 0)))

    def test_ambiguous_or_malformed_rods(self):
        for source in ('510111101111', '51510111111', '55110111', '1111001111'):
            with self.subTest(source=source):
                self.assertIsNone(_next_rod(_Scene(grid(source), 0)))
        self.assertEqual(_next_rod(_Scene(grid('0910000'), 1)), grid('0010099'))

    def test_symmetric_or_bent_cross_is_not_a_direction(self):
        for source in ('11111/10201/12221/10201/11111',
                       '111111/102001/122221/100201/111111'):
            self.assertIsNone(_frame_crosses(_Scene(grid(source), 0)))

    def test_miniature_needs_one_target(self):
        source = grid('50555056/00000000/50333055/50393055/50333055/00000000/50555056')
        for target in (1, 3, 6, 9):
            self.assertIsNone(_miniature(_Scene(source, 0), target))

    def test_frame_ring_rejects_contents_with_multiple_colors(self):
        source = grid('111102220777/123102420757/111102220777')
        self.assertIsNone(_ring_colors(_Scene(source, 0), 1))

    def test_union_requires_one_largest_and_one_distinct_pair(self):
        for source in ('11011011/11011001', '11010001011/10011011011', '11011011/10010011'):
            self.assertIsNone(_panel_union(_Scene(grid(source), 0)))

    def test_highlight_unique_strict_union_including_first_duplicate(self):
        self.predict([('11001001011/10011011011','88008001033/80088011033'),
                      ('33030033/33033003', '33080088/33088008')],
                     '77007077/77077070', '33008088/33088080')

    def test_diagonal_contact_can_bind_shape_but_not_legend(self):
        source = grid('85500090000/55500009000/55400000009')
        self.assertIsNone(_spatial_key(_Scene(source, 0), 4))
        self.assertEqual(_spatial_key(_Scene(source, 0), 8), grid('85500080000/55500008000/55400000004'))

    def test_diagonal_and_hidden_rectangle_with_irregular_cover(self):
        src = '2000000/0200044/0033344/0033334/0003334/0000020/0000002'
        dst = '2000000/0200044/0023344/0032344/0003244/0000020/0000002'
        self.assertEqual(_layers(_Scene(grid(src), 0)), grid(dst))
        self.assertIsNone(_layers(_Scene(grid('20010/02000/00000/00020/00002'), 0)))

    def test_split_matching_parts_pack_against_the_right_border(self):
        g = grid('1000000/1100111/1000011/0000111/0000000')
        self.assertEqual(_merge_pieces(_Scene(g, 0), (0, 1)), grid('0000000/0001111/0001111/0001111/0000000'))
        self.assertIsNone(_merge_pieces(_Scene(grid('100011/100011/100000'), 0), (0, 1)))

    def test_last_square_covers_corner_of_each_preceding_square(self):
        src = grid('120000000/000000000/330000033/333000333/033003330/000003300')
        dst = grid('120000000/000000000/110000011/122000221/022001120/000001100')
        self.assertEqual(_stacked_squares(_Scene(src, 0)), dst)
        self.assertIsNone(_stacked_squares(_Scene(grid('12000/00000/33000/33300/01300'), 0)))

    def test_arm_completion_requires_unique_cross_and_valid_fill(self):
        g = grid('55200/52500/00000')
        self.assertEqual(_arm_marks(_Scene(g, 0), 2, 5), [[10, 10, 2, 0, 0], [5, 2, 5, 0, 0], [0, 0, 0, 0, 0]])
        self.assertIsNone(_arm_marks(_Scene(grid('5555/5255/5525/5555'), 0), 2, 5))

    def test_regions_use_boundary_vote_including_diagonal_corners(self):
        src = '0002000/0101010/0001000/2112113/0001000/0101010/0003000'
        dst = '0002000/0201020/0001000/2112113/0001000/0201030/0003000'
        self.assertEqual(_region_votes(_Scene(grid(src), 0), 1), grid(dst))
        self.assertIsNone(_region_votes(_Scene(grid('0002000/0101010/0001000/3114115/0001000/0101010/0006000'), 0), 1))


if __name__ == '__main__':
    unittest.main()
