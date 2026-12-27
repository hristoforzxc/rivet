"""Synthetic fixtures for contour packing, including rejecting ambiguous placements."""
from copy import deepcopy
import unittest

from rivet import grid_rules
from rivet.grid_search import search
from rivet.grid_rules import _pack_contours


def _transpose(g):
    return [list(row) for row in zip(*g)]


def _example():
    g = [[9] * 21 for _ in range(17)]
    for r in range(7, 11):
        g[r] = [7] * len(g[r])
    g[7][5] = g[7][6] = g[8][6] = g[10][16] = 9
    out = deepcopy(g)
    for piece, source, target in [
        (['.1..', '1111', '1111', '.11.', '..1.'], (1, 1), (4, 4)),
        (['1111', '1.11'], (13, 2), (3, 4)),
        (['.2.', '222', '222'], (1, 12), (10, 15)),
    ]:
        for board, (top, left) in [(g, source), (out, target)]:
            for r, row in enumerate(piece):
                for c, cell in enumerate(row):
                    if cell != '.':
                        board[top + r][left + c] = int(cell)
    return g, out


def _caps(slots, colors):
    g = [[0] * 16 for _ in range(10)]
    for r in (6, 7):
        g[r] = [4] * 16
    for c in slots:
        g[6][c] = 0
    for i, v in enumerate(colors):
        c = 2 + 5 * i
        g[1][c - 1:c + 2] = [v] * 3
        g[2][c] = v
    return g


class Packing(unittest.TestCase):
    def test_search_discovers_contour_stacks_from_training_example(self):
        g, goal = _example()
        query = _caps([7], [6])
        expected = _caps([7], [])
        expected[5][6:9] = [6] * 3
        expected[6][7] = 6
        data = dict(train=[dict(input=g, output=goal)], test=[dict(input=query)])
        result = search(data, timeout_ms=2100, extra_rules=grid_rules.rules(data['train']))
        self.assertIn([expected], [c['predictions'] for c in result['candidates']])

    def test_multiple_stacks_and_reused_color(self):
        g, out = _example()
        saved = deepcopy(g)
        self.assertEqual(_pack_contours(g), out)
        self.assertEqual(g, saved)

    def test_axes_and_reflections(self):
        g, out = _example()
        for flip in (lambda x: x, lambda x: x[::-1], lambda x: [row[::-1] for row in x]):
            with self.subTest(flip=flip):
                self.assertEqual(_pack_contours(flip(g)), flip(out))
                self.assertEqual(_pack_contours(_transpose(flip(g))), _transpose(flip(out)))

    def test_recolor(self):
        g, out = _example()
        def recolor(grid):
            return [[(3 * v + 7) % 10 for v in row] for row in grid]
        self.assertEqual(_pack_contours(recolor(g)), recolor(out))

    def test_incomplete_and_unmatched(self):
        g, _ = _example()
        g[13] = g[14] = [9] * len(g[0])
        self.assertIsNone(_pack_contours(g))
        self.assertIsNone(_pack_contours(_caps([], [2])))

    def test_ambiguous(self):
        self.assertIsNone(_pack_contours(_caps([3, 9], [1])))
        self.assertIsNone(_pack_contours(_caps([3, 9], [1, 5])))

    def test_indistinguishable_swaps(self):
        out = _caps([3, 9], [])
        for c in (3, 9):
            out[5][c - 1:c + 2] = [1] * 3
            out[6][c] = 1
        self.assertEqual(_pack_contours(_caps([3, 9], [1, 1])), out)

    def test_no_overlaps_or_clipping(self):
        self.assertIsNone(_pack_contours(_caps([3], [2, 6])))
        g = _caps([3], [2])
        self.assertIsNone(_pack_contours(g[6:] + g[:6]))

    def test_stacks_can_share_columns_on_opposite_sides(self):
        g = _caps([3], [1]) + [[0] * 16 for _ in range(4)]
        g[8] = [4] * 16
        g[8][3] = 0
        g[11][8] = 6
        g[12][7:10] = [6] * 3
        out = deepcopy(g)
        for r in (1, 2, 11, 12):
            out[r] = [0] * 16
        out[5][2:5] = [1] * 3
        out[6][3] = 1
        out[8][3] = 6
        out[9][2:5] = [6] * 3
        self.assertEqual(_pack_contours(g), out)

    def test_pathological_branching_abstains(self):
        g = [[0] * 30 for _ in range(30)]
        g[23] = [4, 0, 4] * 10
        g[24] = [4] * 30
        for i in range(10):
            r, c = 1 + 5 * (i // 6), 1 + 5 * (i % 6)
            g[r][c:c + 3] = [2, 0, 2]
            g[r + 1][c:c + 3] = [2, 2, 2]
            g[r + 2][c + 1] = 2
        self.assertIsNone(_pack_contours(g))

    def test_no_band_or_multiple_bands(self):
        self.assertIsNone(_pack_contours([[0, 0, 0], [0, 9, 0], [0, 0, 0]]))
        self.assertIsNone(_pack_contours([[0] * 12 for _ in range(9)]))
        g = _caps([3], [2])
        g[-1] = [6] * len(g[0])
        self.assertIsNone(_pack_contours(g))


if __name__ == '__main__':
    unittest.main()
