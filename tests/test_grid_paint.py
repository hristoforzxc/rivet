"""Color roles and categorical features must transfer to structurally new examples."""
from copy import deepcopy
import unittest

from rivet.grid_search import search
from test_grid_search import grid, problem


class PaintTests(unittest.TestCase):
    def predict(self, examples, question, answer):
        data = problem(examples, [question])
        before = deepcopy(data)
        result = search(data, timeout_ms=1200)
        self.assertEqual(before, data)
        self.assertIn(result['status'], ('ambiguous','unique'), result)
        self.assertIn([grid(answer)], [c['predictions'] for c in result['candidates']],result)

    def test_swap_colors_in_each_disjoint_object(self):
        self.predict([('12034/21033','21043/12044'),('0077/0087/0000/6560','0088/0078/0000/5650')],
                     '770011/790012/000000','990022/970021/000000')

    def test_transfer_two_edges_by_distance_across_orientations(self):
        self.predict([('1111/0200/0002/3333','1111/0100/0003/3333'),
                      ('400005/402025/420005','400005/404055/440005')],
                     '888/010/000/100/000/001/000/666','888/080/000/800/000/006/000/666')

    def test_each_half_of_each_shape_has_a_different_fill(self):
        self.predict([('11011/11011/11011/11011','33033/33033/88088/88088'),
                      ('0440/0440/0000/0440/0440','0330/0880/0000/0330/0880')],
                     '000/990/990/990/990/990/990/000','000/330/330/330/880/880/880/000')

    def test_classify_cells_by_position_within_their_runs(self):
        self.predict([('11100111/01111000','28300283/02883000'),
                      ('011110/111110','028830/288830')],
                     '7777770/0777000','2888830/0283000')

    def test_mark_corners_edges_and_interiors_of_components(self):
        self.predict([('1111/1111/1111','3443/4884/3443'),
                      ('00000/06660/06660/06660/00000','00000/03430/04840/03430/00000')],
                     '2220222/2220222/2220222/2220222','3430343/4840484/4840484/3430343')

    def test_fill_each_row_by_the_position_of_its_single_mark(self):
        self.predict([('030/300/003','777/666/222'),('040/004/400/040','777/222/666/777')],
                     '009/900/090/900/009','222/666/777/666/222')

    def test_binary_mask_uses_the_non_marker_color_of_each_grid(self):
        self.predict([('115/551/511','001/110/100'),('5522/2525','2200/0202')], '655/655', '066/066')

    def test_single_foreground_ink_selects_a_complement_color(self):
        self.predict([('000/055/000','444/400/444'),('808/000/800','070/777/077'),
                      ('555/000/050','000/444/404'),('080/880/008','707/007/770')],
                     '8080/0088','0707/7700')

    def test_shift_then_map_the_original_palette(self):
        self.predict([('002/000/000','000/008/000'),('2000/0030/0000','0000/8000/0010'),
                      ('0030/2000/0000/0000','0000/0010/8000/0000')],
                     '020/030/030/000','000/080/010/010')

    def test_assign_colors_by_diagonal_offset_class(self):
        self.predict([('101/010/101','102/020/203'),('6060/0606/6060','1020/0203/2030')],
                     '505/050/505/050','102/020/203/030')
