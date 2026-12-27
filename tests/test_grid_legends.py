"""Synthetic keys, legends and band markers, including nonzero backgrounds."""
from copy import deepcopy
import unittest

from rivet import grid_legends as legends
from rivet.grid_search import _Scene, _GEOMETRY, _transpose, search
from test_grid_search import grid, problem


class Legends(unittest.TestCase):
    def check(self, fn, source, expected, *args, bg=0):
        original = deepcopy(source)
        scene = _Scene(source, bg)
        self.assertEqual(expected, fn(scene, *args))
        self.assertEqual(expected, fn(scene, *args))
        self.assertEqual(source, original)

    def test_mark_entire_matching_components_only(self):
        self.check(legends._marked_components, grid('119229222/999999999/222299299'),
                   grid('119119222/999999999/222299299'), 4, bg=9)
        self.check(legends._marked_components, grid('077377333/707737777'),
                   grid('077077333/707707777'), 8, bg=7)
        self.check(legends._marked_components, grid('30022'), None, 4)
        self.check(legends._marked_components, grid('33022'), None, 4)

    def test_induction_on_unseen_component_colors_and_counts(self):
        data = problem([('110220222', '110110222'), ('400700770/400700770', '400400770/400400770')],
                       ['55077077707', '333022033'])
        before = deepcopy(data)
        found = search(data, timeout_ms=1200)
        self.assertEqual(before, data)
        self.assertIn([grid('55055077707'), grid('333022022')],
                      [item['predictions'] for item in found['candidates']], found)

    @staticmethod
    def key(scale):
        # Two small panels beside an enlarged diagonal. Only the first matches.
        h = max(5, 2*scale)
        g = [[3]*(2*scale+5) for _ in range(h+2)]
        for r in range(2*scale):
            for c in range(2*scale):
                g[r+1][c+1] = 6 if r//scale == c//scale else 8
        for i, row in enumerate(((1, 1), (8, 1), (3, 3), (1, 8), (1, 8))):
            g[i+1][-3:-1] = row
        out = deepcopy(g)
        out[1][-3], out[2][-2] = 6, 6
        return g, out

    def test_large_key_different_scales_orientations_and_excess_pixels(self):
        for scale in (2, 3, 4):
            src, dst = self.key(scale)
            for _, transform in _GEOMETRY:
                self.check(legends._large_key, transform(src), transform(dst), bg=8)

    def test_large_key_bad_pixel_competing_colors_and_broken_panels(self):
        for r, c, value in [(2, 1, 8), (1, -3, 5), (1, -2, 3), (3, -2, 8)]:
            src, _ = self.key(3)
            src[r][c] = value
            self.check(legends._large_key, src, None, bg=8)

    def test_wider_gap_for_each_band_even_with_transpose(self):
        src = grid('11111111/44444444/11111111/44444444/11100111/44444444/11111111')
        dst = deepcopy(src)
        dst[0] = [10, 1, 1, 1, 1, 1, 1, 10]
        dst[2] = dst[6] = [10, 10, 10, 1, 1, 10, 10, 10]
        for turn in (False, True):
            self.check(legends._stripe_fans, _transpose(src) if turn else src,
                       _transpose(dst) if turn else dst, turn, bg=4)
            self.check(legends._stripe_fans, _transpose(src) if turn else src,
                       _transpose(dst) if turn else dst, bg=4)
        src[4][4], src[4][5] = 1, 0
        self.check(legends._stripe_fans, src, None, False, bg=4)
        self.check(legends._stripe_fans, grid('110/000/122'), None, False)

    def test_learn_band_direction_per_example_and_reject_ambiguous_axis(self):
        a = '66666/00000/66266/00000/66666'
        b = '99699/00000/66266/00000/99699'
        c = '70707/70707/70307/70707/70707'
        d = '90709/90709/70307/90709/90709'
        p = problem([(a, b), (c, d)], ['111111/000000/114411/000000/111111'])
        result = search(p, timeout_ms=1200)
        self.assertIn([grid('991199/000000/114411/000000/991199')],
                      [item['predictions'] for item in result['candidates']], result)
        self.check(legends._stripe_fans, grid('201010101/000000000/101010101/000000000/101010101'), None)

    @staticmethod
    def panels(turn, duplicate=False):
        icon = grid('100/100/111')
        other = grid('010/111/010') if not duplicate else icon
        def frame(symbol):
            return [[5]*5, *[[5, *[7 if x else 5 for x in row], 5] for row in symbol], [5]*5]
        def panel(code):
            return [[code]*5 for _ in range(5)]
        def paste(left, right):
            g = [[8]*10 for _ in range(5)]
            for offset, name, shape in [(1, 1, icon), (6, 3, other)]:
                for i, row in enumerate(shape):
                    for j, bit in enumerate(row):
                        if bit:
                            g[i+1][j+offset] = name
            return [row + [6] + a + [6] + b for row, a, b in zip(g, left, right)]
        return paste(frame(turn(icon)), panel(3)), paste(panel(1), frame(other))

    def test_exchange_rotated_icon_and_solid_tile(self):
        for _, turn in _GEOMETRY:
            src, expected = self.panels(turn)
            self.check(legends._panel_exchange, src, expected, bg=6)

    def test_ambiguous_codebook_incomplete_frame_or_duplicate_tile(self):
        src, _ = self.panels(_transpose, duplicate=True)
        self.check(legends._panel_exchange, src, None, bg=6)
        for r, c in [(1, 11), (0, 17), (2, 13)]:
            src, _ = self.panels(_transpose)
            src[r][c] = 7
            self.check(legends._panel_exchange, src, None, bg=6)
        src, _ = self.panels(_transpose)
        for row in src:
            row[-5:] = [1]*5
        self.check(legends._panel_exchange, src, None, bg=6)
