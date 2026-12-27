"""Constructed boards exercise alignment under color and orientation changes."""
from copy import deepcopy
import unittest

from rivet import grid_motifs as motifs
from rivet.grid_search import _Scene, _transpose, search
from test_grid_search import grid, problem


class MotifTests(unittest.TestCase):
    def test_color_correction_requires_one_single_accent(self):
        g = _Scene(grid('330055/320005/330000'), 0)
        self.assertEqual(motifs._marked_shape(g), grid('33/33/33'))
        for bad in ('330055/320006/330000', '330055/320005/320000', '330055/330005/330000'):
            self.assertIsNone(motifs._marked_shape(_Scene(grid(bad), 0)))

    def test_restore_symmetric_layers_from_partial_edges(self):
        g = grid('22022/20002/00000/00400')
        expected = grid('22022/20002/00400/20002/22022')
        for view in (g, g[::-1], _transpose(g)):
            self.assertEqual(motifs._symmetric_layers(_Scene(view, 0)), expected)
        self.assertIsNone(motifs._complete_square([(0,0), (0,1), (1,1)], (0,0,1,1)))

    def test_shrink_requires_an_exact_block_decomposition(self):
        g = _Scene(grid('220030/220000/222200/222200/000003'), 0)
        self.assertEqual(motifs._reduced_shape(g), grid('30/33'))
        bad = _Scene(grid('220030/220000/202200/222200/000003'), 0)
        self.assertIsNone(motifs._reduced_shape(bad))

    def test_scaled_copies_may_be_clipped_at_the_grid_edge(self):
        g = grid('4400000/4008888/0008888/0008800')
        self.assertEqual(motifs._small_copy(_Scene(g, 0)), grid('44/40'))
        self.assertEqual(motifs._small_copy(_Scene(g[::-1], 0)), grid('40/44'))
        self.assertIsNone(motifs._small_copy(_Scene(g+[[0]*7], 0)))

    def test_alignment_search_preserves_inputs_and_handles_new_colors(self):
        data = problem([('44400200/41402120/44400200', '424/212/424'),
                        ('77770555/77370530/77770000', '7555/7537/7777')],
                       ['88880000/81880410/88880040'])
        original = deepcopy(data)
        result = search(data, timeout_ms=1200)
        self.assertEqual(data, original)
        self.assertEqual(result['status'], 'unique', result)
        self.assertEqual(result['candidates'][0]['predictions'], [grid('8888/4188/8488')])

    def test_alignment_ignores_shared_backing_and_clips_no_ink(self):
        s = _Scene(grid('111190000/112190333/111190323/111190000'), 9)
        # The backing is shared only if the boards use the same base.
        self.assertIsNone(motifs._detached(s, motifs._align))
        s = _Scene(grid('11119111/11219333/11119323/11119111'), 9)
        self.assertEqual(motifs._detached(s, motifs._align), grid('1333/1323/1111/1111'))
        s = _Scene(grid('12119111/11119333/11119323/11119111'), 9)
        self.assertIsNone(motifs._detached(s, motifs._align))

    def test_nested_shapes_refine_only_their_footprint(self):
        board = _Scene(grid('7777777/7117777/7777777/7777717/7777777'), 7)
        source = _Scene(grid('2222222/2112222/2222222/2222212/2222222/0000000/3330000/3130000/3330000'), 0)
        wanted = grid('2222222/2112222/2222333/2222313/2222333')
        for parts in (source.objects(8, False), source.objects(8, False)[::-1]):
            self.assertEqual(motifs._align(board, source, parts), wanted)

    def test_reject_ambiguous_uncovered_or_conflicting_markers(self):
        for bg, fig in [('77777/71717/77777', '21'),
                        ('77777/71737/77777', '21'),
                        ('77777/71777/77777', '21031')]:
            board = _Scene(grid(bg), 7)
            source = _Scene(grid(fig), 0)
            self.assertIsNone(motifs._align(board, source, source.objects(8, False)))

    def test_centered_shape_can_have_empty_center_and_unused_key(self):
        s = _Scene(grid('77700200004/72702020004/77700200004'), 0)
        self.assertEqual(motifs._detached(s, motifs._centered), grid('020/202/020'))
        s = _Scene(grid('77700200002/72702020002/77700200002'), 0)
        self.assertIsNone(motifs._detached(s, motifs._centered))

    def test_half_boards_can_change_axis_and_order(self):
        source, board = grid('9999/9229/9219/9999'), grid('4444/4414/4444/4444')
        expected = grid('4224/4214/4444/4444')
        for left, right in ((source, board), (board, source)):
            g = [a+b for a, b in zip(left, right)]
            self.assertEqual(motifs._two_boards(_Scene(g, 0)), expected)
            self.assertEqual(motifs._two_boards(_Scene(_transpose(g), 0)), _transpose(expected))
