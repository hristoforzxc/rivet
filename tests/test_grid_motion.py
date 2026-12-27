"""Synthetic tests with fresh grid sizes and palettes."""
from copy import deepcopy
from collections import Counter
from itertools import chain
import random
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

    def test_nonzero_background_and_shift_by_extent(self):
        self.predict([('49999/49999', '94999/94999'), ('337777/377777', '773377/773777')],
                     '00000000/11100000/00100000','00000000/00011100/00000100')

    def test_move_components_by_area(self):
        self.predict([('01100/00000/00020/00000/00000','00000/00000/01100/00020/00000'),
                      ('330000/330040/000000/000000/000000/000000',
                       '000000/000000/000040/000000/330000/330000')],
                     '02007/02007/02000/00000/00000/00000', '00000/00000/00007/02007/02000/02000')

    def test_move_to_an_edge_selected_by_a_distinct_solid_wall(self):
        self.predict([('9000220/9044000/9000400', '9220000/9440000/9400000'),
                      ('00060/00000/01000/00000/99999', '00000/00000/00000/01060/99999')],
                     '000227/500007/550007/000007','000227/000507/000557/000007')

    def test_slide_towards_a_fixed_object_until_contact(self):
        self.predict([('4400007/4000007', '0000447/0000407'),
                      ('070/000/000/044/004','070/044/004/000/000')],
                     '070000/070055/000050','070000/075500/005000')

    def test_infer_per_color_gravity(self):
        self.predict([('0000/0110/0000','0110/0000/0000'),
                      ('00000/00000/01000/01000','01000/01000/00000/00000'),
                      ('00000/02200/00000','00000/00022/00000')],
                     '000000/022200/002000/000000','000000/000222/000020/000000')

    def test_rotate_each_multicolor_component_about_its_own_center(self):
        self.predict([('12000/34056/00078','31000/42075/00086'),
                      ('0123/0456/0789','0741/0852/0963')],
                     '87000/69000/00000/00012/00034','68000/97000/00000/00031/00042')

    def test_alternate_lines_can_be_cyclically_shifted(self):
        self.predict([('123/456/789','123/645/789'), ('1234/5678','1234/8567')],
                     '12345/67890/12121/10102', '12345/06789/12121/21010')

    def test_repack_histogram_bars_into_sorted_rows(self):
        self.predict([('0110/2220/0000/0040','0000/0004/0011/0222'),
                      ('0880/0000/0004/5555/0000','0000/0000/0004/0088/5555')],
                     '00300/88880/00000/00011', '00000/00003/00011/08888')

    def test_expand_ink_toward_all_four_corners(self):
        self.predict([('0000/0120/0340/0000','1002/0000/0000/3004'),
                      ('00000/09800/05100/00000/00000','90008/00000/00000/00000/50001')],
                     '000000/000000/001300/005900/000000','100003/000000/000000/000000/500009')

    def test_pack_only_a_moving_ink_through_runs_of_background(self):
        self.predict([('0080033/3008003', '0083300/3008300'),
                      ('000300/803003', '300000/833000')],
                     '0008330/0000083/0003000', '0008330/0000083/3000000')

    def test_random_gravity_keeps_relative_coordinates_and_palette(self):
        from rivet.grid_motion import _slide
        from rivet.grid_search import _Scene, _shape, _STEPS
        rng = random.Random(20261225)
        for _ in range(100):
            h,w = rng.randrange(4,23),rng.randrange(4,23)
            bg = rng.randrange(10)
            s = _Scene([[rng.choice([bg]*8 + list(range(10))) for _ in range(w)] for _ in range(h)], bg)
            before = deepcopy(s.g)
            dr,dc = rng.choice(_STEPS[:4])
            out = _slide(s,'color',(dr,dc))
            moved = _Scene(out,bg)
            self.assertEqual(Counter(chain.from_iterable(out)),Counter(chain.from_iterable(before)))
            for x, points in s.colors.items():
                self.assertEqual(_shape(points),_shape(moved.colors[x]))
                self.assertFalse(all(s.inside(r+dr,c+dc) and out[r+dr][c+dc] in (bg,x)
                                     for r,c in moved.colors[x]))
            self.assertEqual(s.g,before)
            self.assertEqual(_slide(moved,'color',(dr,dc)),out)

    def test_shift_diagonally_connected_ink_as_one_body(self):
        self.predict([('030000/003000/000000','000300/000030/000000'),
                      ('7700000/0070000/0000000/0700000','0007700/0000070/0000000/0070000')],
                     '09090000/00900000/09090000','00009090/00000900/00009090')

    def test_coherent_diagonal_motion_beats_splitting_an_unseen_shape(self):
        data = problem([('220000/220000', '002200/002200'),
                        ('03330000/03030000/03330000', '00003330/00003030/00003330')],
                       ['60600000/06000000/60600000'])
        result = search(data, timeout_ms=1200)
        self.assertEqual(result['status'], 'ambiguous')
        self.assertEqual(result['candidates'][0]['predictions'], [grid('00060600/00006000/00060600')])

    def test_stagger_phase_prefers_the_first_occupied_line_with_colored_padding(self):
        data = problem([('12222/32222/42222/52222', '12222/23222/42222/25222'),
                        ('86111/68111/86111', '86111/16811/86111')],
                       ['55555/34555/43555/34555/55555'])
        result = search(data, timeout_ms=1200)
        self.assertEqual(result['status'], 'ambiguous')
        self.assertEqual(result['candidates'][0]['predictions'], [grid('55555/34555/54355/34555/55555')])

    def test_stagger_alternate_occupied_rows_from_first_stripe(self):
        self.predict([('44000/11000/99000','44000/01100/99000'),
                      ('00000/07000/05000/08000/02000','00000/07000/00500/08000/00200')],
                     '000000/033000/044000/011000/000000','000000/033000/004400/011000/000000')

    def test_area_displacement_can_clip_at_far_boundary(self):
        self.predict([('01000/01000/00022/00000','00000/00000/01000/01000'),
                      ('00000/03000/03009/00009/00000','00000/00000/00000/03000/03009')],
                     '08000/00000/00200/00200/00000','00000/08000/00000/00000/00200')

    def test_leave_continuous_floor_during_motion(self):
        self.predict([('00000/00000/00000/01003/77777','00000/00000/01003/00000/77777'),
                      ('00000/00000/01000/01004/88888','01000/01000/00004/00000/88888')],
                     '00000/00000/00200/00209/66666','00200/00200/00009/00000/66666')

    def test_ravel_foreground_in_reverse_scan_order(self):
        self.predict([('00024/03100/00008','00081/03400/00002'),
                      ('00200/33001/00700','00700/13003/00200')],
                     '06700/00001/00400','04100/00007/00600')

    def test_repack_one_color_at_center_of_canvas(self):
        self.predict([('1000000/0000100/1110000','0000000/0111110/0000000'),
                      ('000080/008000/080000/000800/000000','000000/000000/088880/000000/000000')],
                     '0000000/0000050/0000000/0050500/0000000',
                     '0000000/0000000/0055500/0000000/0000000')

    def test_pack_colored_pairs_within_matching_rows(self):
        self.predict([('10002/10003/40008','12000/10003/48000'),
                      ('040008/001002/001003','048000/001200/001003')],
                     '4000080/0100003/0100002','4800000/0100003/0120000')
