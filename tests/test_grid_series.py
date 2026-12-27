"""Synthetic regressions for series, constant roles and incomplete canvas margins."""
import copy
import unittest

from rivet.grid_composition import _swatches
from rivet.grid_sampling import _advance
from rivet.grid_search import _Scene, _transpose, search
from test_grid_search import grid


def prediction(examples, queries):
    data = dict(train=[dict(input=g, output=a) for g, a in examples], test=[dict(input=g) for g in queries])
    before = copy.deepcopy(data)
    answer = search(data, timeout_ms=1200)
    if before != data:
        raise AssertionError('Search mutated the supplied grids')
    return answer['candidates'][0]['predictions'] if answer['candidates'] else None


def bordered(g, count, color, corner):
    # Place counterclockwise copies in a canvas with shared dividers.
    h, w = len(g), len(g[0])
    out = [[color] * (h + 2) for _ in range(count * (w + 1) + 1)]
    for index in range(count + 1):
        y = index * (w + 1)
        out[y][0] = out[y][-1] = corner
        if index < count:
            for r, line in enumerate(g):
                for c, value in enumerate(line):
                    out[y + w - c][r + 1] = value
    return out


class PanelSeriesTests(unittest.TestCase):
    def test_constant_repetition_and_fixed_corner_on_a_changed_majority(self):
        examples = [grid('881/238/888/448'), grid('8688/8481')]
        queries = [grid('228/226'), grid('577/383/521/888/222')]
        for rotate in (False, True):
            for count in (2, 3):
                def target(g):
                    answer = bordered(g, count, 9, 8)
                    return _transpose(answer) if rotate else answer
                with self.subTest(rotate=rotate, count=count):
                    self.assertEqual(prediction([(g, target(g)) for g in examples], queries),
                                     [target(g) for g in queries])

    def test_unequal_outer_padding_on_swatches_is_not_part_of_a_mask(self):
        # The last solid swatch has no right-hand margin.
        source = grid('000080000800008000/001080200805508044/011080220805508044/000080000800008000')
        expected = grid('4544/5544/4545/5555')
        self.assertEqual(_swatches(_Scene(source, 0), False), expected)
        self.assertEqual(_swatches(_Scene(_transpose(source), 0), True), _transpose(expected))
        source[1][16] = 7
        self.assertIsNone(_swatches(_Scene(source, 0), None))

    def test_irregular_gutters_cannot_replace_missing_separator_evidence(self):
        source = grid('000080000800009000/001080200805509044/011080220805509044/000080000800009000')
        self.assertIsNone(_swatches(_Scene(source, 0), False))

    def test_progression_in_alternating_colors_can_grow_by_repeated_rows(self):
        def panel(n, ink):
            return [[6, 0, 0, 0, 6]] + [([0, ink, 7 if i % 2 == 0 else ink, ink, 0]
                                        if i < n else [0] * 5) for i in range(10)] + [[6, 0, 0, 0, 6]]
        known = [panel(size, ink) for size, ink in [(1, 3), (3, 9), (5, 3), (7, 9)]]
        last = panel(0, 0)
        source = [sum(lines, []) for lines in zip(*known, last)]
        self.assertEqual(_advance(_Scene(source, 0), None, False), panel(9, 3))
        self.assertEqual(_advance(_Scene(_transpose(source), 0), None, False), _transpose(panel(9, 3)))
        source[3][12] = 4
        self.assertIsNone(_advance(_Scene(source, 0), None, False))

    def test_varying_frame_counts_follow_constant_growth_on_each_line(self):
        def strip(k):
            return [[4, 0, 0, 0, 0], [0] + [8] * k + [0] * (4-k), [4, 0, 0, 0, 0]]
        example = strip(1) + strip(2) + strip(0)
        second = grid('6000/3000/0000/6000/3300/0000/6000/0000/0000')
        query = strip(1) + strip(2) + strip(3) + strip(0)
        self.assertEqual(prediction([(example, strip(3)), (second, grid('6000/3330/0000'))], [query]),
                         [strip(4)])

    def test_existing_static_clues_are_never_erased(self):
        source = grid('501/000/501/100/501/008')
        self.assertIsNone(_advance(_Scene(source, 0), False, False))
