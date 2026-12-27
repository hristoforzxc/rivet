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

    def test_wall_maze_turns_in_both_directions(self):
        self.predict([('000000/111110/200002', '000000/111110/244442'),
                      ('2110/0110/0001/1102', '2110/4110/4441/1142')],
                     '20110/10110/10002', '24110/14110/14442')

    def test_nearest_corner_tie_is_not_guessed(self):
        self.predict([('777777/777737/777777/777777','777733/777733/777777/777777'),
                      ('1111/1111/1811/1111/1111/1111','8811/8811/8811/1111/1111/1111')],
                     '6666/6666/6696/6666','6666/6666/6699/6699')

    def test_horizontal_then_vertical_until_next_point(self):
        self.predict([('00000/02000/00000/00080','00000/02222/00002/00088'),
                      ('0030/0000/4000/0000','0033/0003/4444/0004')],
                     '000000/900000/000000/005000/000000','000000/999999/000009/005555/000005')

    def test_alternating_mark_and_own_color(self):
        self.predict([('00000/02000/00000/00080','00000/02727/00000/00087'),
                      ('0030/0000/4000/0000','0037/0000/4747/0000')],
                     '000000/900000/000000/005000/000000','000000/979797/000000/005757/000000')

    def test_edged_line_turns_by_stop_color(self):
        self.predict([('00000/40080/00000','00400/44480/00000'),
                      ('000000/400060/000000/000000','000000/444460/000400/000400'),
                      ('000000/406000/000000/080000','000000/446000/044444/080000')],
                     '00000/00000/40600/00000','00000/00000/44600/04000')

    def test_ray_splits_on_obstacle(self):
        self.predict([('00000/40080/00000','00400/44480/00400'),
                      ('000000/400060/000000/000800','000400/444460/444444/000800')],
                     '00000/00000/40900/00000','04000/04000/44900/04000')

    def test_draw_axes_by_anchor_color(self):
        self.predict([('00000/02000/00000/00080','00080/22222/00080/00080'),
                      ('0000/0020/8000/0000','8000/2222/8000/8000')],
                     '000000/800000/000000/002000/000000',
                     '800000/800000/800000/222222/800000')

    def test_color_background_inside_individual_boxes(self):
        self.predict([('222000/200050/000055','222000/299059/000055'),
                      ('33000/03008/00088', '33000/93098/00088')],
                     '700440/770040/000040','790440/770940/000940')

    def test_color_longest_blank_rectangles(self):
        self.predict([('100001/100001/111111','133331/133331/111111'),
                      ('10000/11100/01100/11100', '10033/11133/01133/11133')],
                     '1100110/1000010/1000010','1100110/1333310/1333310')

    def test_open_rooms_exclude_thin_corridors_and_include_ties(self):
        self.predict([('000000/888888/800888/800888', '000000/888888/844888/844888'),
                      ('00007/77777/77000/77000', '00007/77777/77444/77444')],
                     '0000000/5555555/0055500/0055500', '0000000/5555555/4455544/4455544')

    def test_fill_boxes_join_only_singleton_diagonal_marks(self):
        self.predict([('330000/330000/003330/000303', '330000/330000/003331/001313'),
                      ('000006/006660/006660/660000', '001116/006661/006661/660000')],
                     '000900/999000/000990/000090', '111900/999100/000990/000190')

    def test_fill_occupied_tiles_anchored_on_ink_bounds(self):
        self.predict([('080000/008000/000800/000080','084000/048000/000840/000480'),
                      ('1000/0011/0100/0000','1444/4411/4100/4400')],
                     '000000/007000/000000/000077/000000',
                     '000000/007400/004400/000077/000044')

    def test_only_inner_part_of_largest_empty_room(self):
        self.predict([('100001/100001/000001/111101','100001/103301/000001/111101'),
                      ('00010/00010/00011/00011','00010/03010/03011/00011')],
                     '111111/100000/100000/100000/100000', '111111/100000/103330/103330/100000')

    def test_histogram_search_matches_brute_force_on_small_rectangles(self):
        import random
        from rivet.grid_routes import _largest_rectangle
        from rivet.grid_search import _Scene
        rng = random.Random(428)
        for _ in range(65):
            h,w = rng.randint(1,7),rng.randint(1,7)
            s = _Scene([[rng.choice([1,0,0,0]) for _ in range(w)] for _ in range(h)],0)
            for low, pad in ((1,0),(2,0),(3,1)):
                best, cells = 0, set()
                for i in range(h):
                    for j in range(w):
                        for y in range(i+low,h+1):
                            for x in range(j+low,w+1):
                                area = (y-i)*(x-j)
                                if area < best or any(any(row[j:x]) for row in s.g[i:y]):
                                    continue
                                if area > best:
                                    best, cells = area, set()
                                cells.update((a,b) for a in range(i+pad,y-pad) for b in range(j+pad,x-pad))
                expected = s.canvas()
                for i,j in cells:
                    expected[i][j] = 10
                self.assertEqual(_largest_rectangle(s, low, pad), expected)
