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

    def test_corner_marker_transfers_its_color_to_interior(self):
        self.predict([('50005/02020/02200/50005','505/550'), ('000000/060060/003000/060060','60')],
                     '000000/040004/009000/000990/040004', '400/044')

    def test_crop_inside_noncontiguous_bounds(self):
        self.predict([('400040/023000/010060/400040','230/100'),
                      ('007007/003400/000000/007007','40/00')],
                     '80008/04200/00600/08008', '420/060')

    def test_extract_color_surrounded_by_a_ring_amid_touching_distractors(self):
        self.predict([('040000/044400/047400/044440/001000','7'),
                      ('33301/35300/33330/30008','5')],
                     '000000/011111/001210/001110/000010', '2')

    def test_most_frequent_arms_of_same_center_marker(self):
        self.predict([('0020003000200/0282038302820/0020003000200','2'),
                      ('040060060/484686686/040060060','6')],
                     '090010010/989181181/090010010', '1')

    def test_find_unique_shape_inside_larger_broken_outline(self):
        self.predict([('700070033/022000033/022000000/700070000','22/22'),
                      ('400004/000070/400070/400004/000000/990011/990011','7/7')],
                     '03300000/03300000/00090009/00001100/00001100/00090009','11/11')

    def test_nested_bands_follow_relative_component_area(self):
        self.predict([('077700/007001/000000','777/717/777'),
                      ('300200/300220/300000/300060','33333/32223/32623/32223/33333')],
                     '06000000/00007770/03307770/00300000','77777/73337/73637/73337/77777')

    def test_number_of_empty_regions_as_a_column(self):
        self.predict([('00700/00700/00700','0/0'),('010100/010100','0/0/0')],
                     '0202020/0202020/0202020','0/0/0/0')

    def test_read_precedence_of_crossing_strips(self):
        self.predict([('00400/00400/22222/00400/00400','42'),
                      ('00500/00500/33533/00500/00500','35')],
                     '00100/00100/88888/00100/00100','18')

    def test_collect_uneven_stripes_in_order(self):
        self.predict([('1111/1122/2222/2233/3333','1/2/3'),
                      ('445566/445666/444566/445566','456')],
                     '77777/77779/79999/99999/90000/00000','7/9/0')

    def test_combine_corresponding_pixels_in_the_four_corners(self):
        self.predict([('100001/010000/000000/000000/000000/100000','11/11'),
                      ('0200000/0000002/0000000/0000000/0000000/0000000','02/02')],
                     '0000040/0000004/0000000/0000000/0400000/4000000','44/44')

    def test_quadrant_mask_takes_the_four_corner_colors(self):
        self.predict([('140042/444444/047740/047040/444444/340046','12/30'),
                      ('910018/111111/010310/013310/111111/410012','08/42')],
                     '81000017/11111111/01990910/01009010/01909910/01000910/11111111/51000013',
                     '8807/0070/5033/0003')

    def test_choose_dense_object_with_most_accent_cells(self):
        self.predict([('22200212/21200211/22200212','212/211/212'),
                      ('88800888/88800838/83800883','888/838/883')],
                     '55400544/55500555/55500545','544/555/545')
