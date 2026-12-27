"""Regression cases for extracting a signal without copying its carrier."""
import copy
import unittest

from rivet import grid_extension_lines as lines, grid_mixed_dynamics as flow
from rivet.grid_mixed_patterns import _corner_count
from rivet.grid_search import _Scene, _Search, _transpose, search
from test_grid_search import grid


def infer(samples, queries):
    data = dict(train=[dict(input=a, output=b) for a, b in samples], test=[dict(input=g) for g in queries])
    original = copy.deepcopy(data)
    result = search(data, timeout_ms=1200)
    if data != original:
        raise AssertionError('Induction changed the examples')
    return result['candidates'][0]['predictions'] if result['candidates'] else None


class EdgeSignalTests(unittest.TestCase):
    def test_lengths_share_a_palette_across_different_rows_and_inks(self):
        samples = [
            (grid('000080/440000/000000/055500'), grid('000080/440030/000000/055590')),
            (grid('0600000/0002222/0002200'), grid('0600000/0102222/0302200')),
        ]
        query = grid('0000070/3333000/0666000/0000000/0007700')
        target = grid('0000070/3333010/0666090/0000000/0007730')
        for orient in (lambda g: g, _transpose):
            self.assertEqual(infer([(orient(a), orient(b)) for a, b in samples], [orient(query)]),
                             [orient(target)])

    def test_a_length_not_in_the_examples_has_no_default_color(self):
        data = dict(train=[dict(input=grid('0007/2200'), output=grid('0007/2204'))],
                    test=[dict(input=grid('0007/2220'))])
        engine = _Search(data, 2, 10**22)
        engine.scenes = [_Scene(g, 0) for g in engine.inputs]
        engine.offer('labels', 1, lines._length_labels, recolor='marks')
        self.assertEqual(engine.matches, 0)

    def test_fragmented_bars_and_occupied_destinations_are_rejected(self):
        for matrix in ('00007/22020', '00007/00222', '00007/23000', '00077/22000', '00007/02000'):
            with self.subTest(matrix=matrix):
                self.assertIsNone(lines._length_labels(_Scene(grid(matrix), 0)))

    def test_a_leaking_basin_can_feed_another_basin(self):
        samples = [
            (grid('00300/00000/80008/88888/00000'), grid('00000/00000/83338/88888/00000')),
            (grid('050000/200200/220200/000000'), grid('000000/200200/220200/555555')),
            (grid('000060/700700/777700/000000'), grid('000000/700700/777700/666666')),
        ]
        query = grid('0004000/0900090/0990990/0000000/0090900/0090900/0099900/0000000')
        target = grid('0000000/0900090/0990990/0000000/0094900/0094900/0099900/0000000')
        self.assertEqual(infer(samples, [query]), [target])

    def test_drop_uses_only_its_channel_and_keeps_a_nonzero_ground(self):
        source = grid('8888188/3883838/3883838/3383338/8888888')
        self.assertEqual(flow._falling_fill(_Scene(source, 8)), grid('8888888/3883138/3883138/3383338/8888888'))
        for matrix in ('04040/20002/22222', '02000/02002/02222', '03000/02220/00000', '00000/20002/22222'):
            self.assertIsNone(flow._falling_fill(_Scene(grid(matrix), 0)))

    def test_corner_is_excluded_from_the_vote_and_needs_empty_space(self):
        source = grid('20000000/00000000/00000400/00000000/88020000/00000040/00000900')
        expected = grid('44440000/44400000/44000000/40000000/88000000/00000000/00000000')
        self.assertEqual(_corner_count(_Scene(source, 0)), expected)
        source[5][6], source[1][2] = 0, 4
        self.assertIsNone(_corner_count(_Scene(source, 0)))

    def test_a_contradictory_bar_length_does_not_create_a_candidate(self):
        data = dict(train=[dict(input=grid('0007/2200'), output=grid('0007/2204')),
                           dict(input=grid('0007/3300'), output=grid('0007/3306'))],
                    test=[dict(input=grid('0007/4400'))])
        engine = _Search(data, 2, 10**22)
        engine.scenes = [_Scene(g, 0) for g in engine.inputs]
        engine.offer('labels', 1, lines._length_labels, recolor='marks')
        self.assertEqual(engine.matches, 0)

    def test_unseen_ink_can_complete_an_evidenced_bijection_of_sides(self):
        def token(x, r, c):
            g = [[5] * 9 for _ in range(7)]
            for u, v in ((0, 0), (0, 1), (1, 0)):
                g[r + u][c + v] = x
            return g
        samples = [(token(0, 1, 4), token(0, 1, 0)), (token(0, 3, 2), token(0, 3, 0)),
                   (token(1, 2, 1), token(1, 0, 1)), (token(1, 4, 5), token(1, 0, 5)),
                   (token(7, 1, 2), token(7, 5, 2))]
        query = [token(4, 2, 3), token(1, 3, 5)]
        for orient in (lambda g: g, _transpose):
            self.assertEqual(infer([(orient(a), orient(b)) for a, b in samples], list(map(orient, query))),
                             [orient(token(4, 2, 7)), orient(token(1, 0, 5))])
        self.assertIsNone(infer(samples[:4], query))
        self.assertIsNone(infer(samples, query + [token(9, 1, 2)]))
        query[0][3][4] = 4
        self.assertIsNone(infer(samples, query))

    def test_corner_does_not_break_a_tied_vote_or_overwrite_a_shape(self):
        for matrix in ('40000/00000/20040/00000/01100', '40000/11000/30030/00000/00000'):
            self.assertIsNone(_corner_count(_Scene(grid(matrix), 0)))
