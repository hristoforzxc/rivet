"""Synthetic cases for rigid motion, panel order and geometric packing."""
from collections import Counter
from copy import deepcopy
from itertools import chain
import random
import unittest

from rivet import grid_assembly as assembly
from rivet import grid_dynamics as dynamics
from rivet.grid_search import _Scene, search
from test_grid_search import grid, problem


class Dynamics(unittest.TestCase):
    def predict(self, examples, src, target, *, first=False):
        data = problem(examples, [src])
        original = deepcopy(data)
        result = search(data, timeout_ms=1200)
        self.assertEqual(original, data)
        self.assertIn(result['status'], ('unique', 'ambiguous'), result)
        predictions = [c['predictions'] for c in result['candidates']]
        self.assertIn([grid(target)], predictions[:1] if first else predictions, result)

    def verify(self, fn, src, target, *args, bg=0):
        s = _Scene(grid(src), bg)
        actual = fn(s, *args)
        self.assertEqual(s.g, grid(src))
        self.assertEqual(actual, grid(target) if target else None)

    def test_reverse_bent_chain_from_either_endpoint(self):
        self.predict([('1200/0300/0450', '5400/0300/0210'),
                      ('001/032/040', '004/023/010')],
                     '0780/0600/0543', '0430/0500/0678', first=True)
        for shape in ('0120/0340', '010/234/000', '12000/00034', '12033/00033'):
            self.verify(dynamics._reverse_path, shape, None)

    def test_reverse_halves_preserves_odd_middle(self):
        self.verify(dynamics._halves, '1234567', '3214765')
        self.verify(dynamics._halves, '1/2/3/4/5', '2/1/3/5/4')

    def test_detached_piece_completes_unique_corner_rectangle(self):
        self.verify(dynamics._complete_block, '33000/30000/00030/00000', '33000/33000/00000/00000')
        self.verify(dynamics._complete_block, '300/000/003', None)

    def test_link_blocks_with_hollow_end_and_widened_foot(self):
        self.verify(dynamics._link_blocks, '0000000/0000020/0000000/0022222/0022222',
                    '0000020/0000202/0000222/0022222/0022222')
        self.verify(dynamics._link_blocks, '70000/00000/00077/00077', None)

    def test_cross_squares_overwrite_noise_and_cancel_crossings(self):
        self.verify(dynamics._cross_squares,
                    '1110000/1110000/1110000/0000080/0000222/0000222/0000222',
                    '1110020/1111101/1110020/0100020/0100222/2022222/0100222')
        self.verify(dynamics._cross_squares, '1111/1111/1111', None)

    def test_parallel_line_spacing_depends_on_triangle_width(self):
        self.verify(dynamics._parallel_diagonals,
                    '600000/060000/046000/000600/000060/000006',
                    '600000/060000/006000/600600/060060/006006', 4)
        self.verify(dynamics._parallel_diagonals, '8000/0800/3080/0008', None, 3)

    def test_rotate_bars_without_clipping(self):
        self.verify(dynamics._spin, '00000/06660/00000', '00600/00600/00600', True)
        self.verify(dynamics._spin, '22200/00000/00000', None, True)
        self.verify(dynamics._spin, '00000/03300/00000', None, True)

    def test_repeated_displacements_learned_from_different_padding(self):
        self.predict([('00300/00400/00500/00600/00200/00100',
                       '03000/00400/00050/06000/00200/00010'),
                      ('00000/00700/00800/00900/00000', '00000/07000/00800/00090/00000')],
                     '000000/003300/001100/008800/004400',
                     '000000/033000/001100/000880/044000')

    def test_pack_multiple_streams_in_order(self):
        self.verify(dynamics._pyramid, '010020/030040/050060/070080',
                    '000000/000000/010020/357468')
        self.verify(dynamics._pyramid, '0100/0200/0300', '0000/0100/2300')
        self.verify(dynamics._pyramid, '100/200/300/400', None)

    def test_nearest_block_can_be_off_axis(self):
        self.verify(dynamics._attract, '7000000/0000330/0000330/0000000',
                    '7000000/0000330/0000330/0000000', {3}, False)
        self.verify(dynamics._attract, '7000000/0000330/0000330/0000000',
                    '0007000/0000330/0000330/0000000', {3}, True)
        self.verify(dynamics._nearest, '8007008', None, {8}, False)

    def test_diagonal_steps_reach_first_contact_before_the_outer_corner(self):
        self.verify(dynamics._attract, '79999999/99999999/99999999/99999333/99999333',
                    '99999999/99999999/99999999/99997333/99999333', {3}, True, True, bg=9)
        self.verify(dynamics._attract, '80000/00000/00000/00000/00000/00220/00220',
                    '00000/00000/00000/00000/00800/00220/00220', {2}, True, True)

    def test_closest_first_reserves_the_preferred_contact(self):
        self.verify(dynamics._attract, '7000000/0010000/0000000/0000033/0000033',
                    '0000000/0000000/0000700/0000133/0000033', {3}, True, True)
        self.verify(dynamics._attract, '20000/00000/00033/00030', None, {3}, True, True)
        self.verify(dynamics._attract, '20000/00000/00033/00033', None, set(), True, True)
        self.verify(dynamics._attract, '20000/00000/00033/00033', None, {4}, True, True)

    def test_frames_rise_through_falling_pieces(self):
        self.verify(dynamics._settle, '00000/00200/00000/03330/03030/03330',
                    '03330/03030/03330/00000/00000/00200', 'frames')
        self.verify(dynamics._settle, '44000/44050/00000/03000',
                    '00000/44050/44000/03000', 3)

    def test_floor_grouping_removes_complete_border(self):
        self.verify(dynamics._arrange, '666666/600016/633006/600006/666666',
                    '000000/000000/000000/000000/133000')

    def test_end_of_bead_string_cannot_be_crossed(self):
        self.verify(dynamics._move_ring, '888000/878707/888000', '008880/078787/008880', 7)
        self.verify(dynamics._move_ring, '000888/070878/000888', None, 7)

    def test_matching_walls_pack_rigid_bodies(self):
        self.verify(dynamics._flank, '1771772/7711772/1777272/1772272', None, bg=7)
        self.verify(dynamics._flank, '1771772/1711772/1777272/1772272',
                    '1717772/1117772/1777722/1777222', bg=7)

    def test_colored_rails_drop_unmatched_ink_or_step_once(self):
        src = '000500/020000/007000/555555/000000/000005'
        self.verify(assembly._tracks, src, '000000/000000/000500/555555/000005/000000', False)
        self.verify(assembly._tracks, src, '000000/020500/007000/555555/000005/000000', True)

    def test_shape_fit_and_ambiguity(self):
        self.verify(assembly._fill_pieces, '444400/400400/444400/000000/002200',
                    '444400/422400/444400/000000/000000', set(), self.fail)
        self.verify(assembly._fill_pieces, '444400/400400/444400/000000/002030',
                    None, set(), self.fail)
        self.verify(assembly._fill_pieces, '444400/400400/444400/000000/002020',
                    '444400/422400/444400/000000/000000', set(), self.fail)

    def test_one_frame_with_markers_of_unique_checkerboard_capacity(self):
        self.verify(assembly._checker, '666600/600602/600600/666602', '666600/620600/602600/666600')
        self.verify(assembly._checker, '666600/600602/600600/666600', None)

    def test_centering_continues_past_last_lattice_dot(self):
        self.verify(assembly._center_cells, '80008000/00000500/00000000/00000000/80008000',
                    '80008000/00000000/00000050/00000000/80008000', 8)

    def test_band_background_alternates_orientation(self):
        self.predict([('11311/11131/99399/93999','31111/31111/99993/99993'),
                      ('111999/131939/311993','111999/311993/311993')],
                     '99991111/93991131/99391311',
                     '99991111/99933111/99933111')

    def test_sort_whole_panels_preserves_the_pattern_in_each(self):
        self.verify(assembly._order_panels, '10011011/01011010', '11011010/11010001', 'area', True)
        self.verify(assembly._order_panels, '1200111/1200101', None, 'area', True)

    def test_counterrotating_histogram_does_not_require_equal_spacing(self):
        self.verify(assembly._bar_permutation, '000000/000004/002004/102004',
                    '000000/001000/401000/401002', 1)

    def test_motif_transfer_uses_the_central_or_shared_pixel(self):
        src = '0300000/3230020/0300000'
        self.verify(assembly._copy_marked, src, '0300030/3230323/0300030', 'center')
        self.verify(assembly._copy_marked, src, '0300030/3230303/0300030', 'hollow')
        self.verify(assembly._copy_marked, src, '0000030/0000323/0000030', 'move')
        self.verify(assembly._copy_marked, '0300020/3230000/0300000', None, 'move')
        self.verify(assembly._copy_marked, '2320002', None, 'hollow')

    def test_stamp_across_divider_can_replace_the_marker_directly(self):
        self.verify(assembly._stamp_across_wall, '0107000/2227050/0107000',
                    '0107010/2227222/0107010', 1)

    def test_landmarks_determine_a_unique_quarter_turn(self):
        self.verify(assembly._rigid_markers, '1230001/4450002/0000053',
                    '0000041/0000042/0000053', lambda: None)
        self.verify(assembly._rigid_markers, '1230001/4450000/0000502', None, lambda: None)

    def test_sample_can_be_a_cross_or_a_solid_patch(self):
        self.verify(assembly._fill_from_sample,
                    '888880000/800080020/800080222/800080020/888880000',
                    '888880000/802080000/822280000/802080000/888880000')
        self.verify(assembly._fill_from_sample, '666600/600602/600600/666600',
                    '666600/622600/622600/666600')

    def test_staircase_shares_each_joining_corner(self):
        self.verify(assembly._staircase, '00000/11022/11022', '11000/12200/02200')
        self.verify(assembly._staircase, '11022/11022', None)

    def test_shortening_the_tether_in_either_direction(self):
        self.verify(assembly._retract, '990022/992222', '992200/992200')
        self.verify(assembly._retract, '110088/111188', '001188/001188')

    def test_next_diagonal_dash_refuses_clipping(self):
        self.verify(assembly._diagonal_step, '00000/00000/00000/01000/10000',
                    '00001/00010/00100/00000/00000')
        self.verify(assembly._diagonal_step, '0000/0000/0000/0100/1000', None)

    def test_press_preserves_the_shape_and_marks_a_new_wall(self):
        s = _Scene(grid('0000/0030/0330/0000/5555'), 0)
        self.assertEqual(assembly._press(s), [[0]*4, [10]*4, *grid('0030/0330/5555')])
        self.verify(assembly._press, '0030/0330/5555', None)

    def test_fill_quadrants_and_exchange_motifs(self):
        self.verify(assembly._corner_quadrants, '1002/0770/0770/3004', '0000/0120/0340/0000')
        self.verify(assembly._swap_glyphs, '110022/100002', '220011/020010')

    def test_dock_exchanges_lanes_at_the_opposite_border(self):
        self.verify(dynamics._dock, '101000/020000/000000/000101', None, 1)
        self.verify(dynamics._dock, '101000/111000/020000/000000/000111/000101',
                    '101020/111000/000000/000000/000111/000101', 1)

    def test_divider_orientation_is_inferred_per_scene(self):
        self.verify(dynamics._compare_lines, '00000/02030/00000/11111/12041/10001',
                    '00030/00000/02000/11111/12041/10001')
        self.verify(dynamics._compare_lines, '000111/020120/000100/030140/000111',
                    '000111/002120/000100/300140/000111')

    def test_turned_bar_learns_the_trail_color(self):
        self.predict([('000/012/000', '000/015/020'),
                      ('000/031/000', '003/051/000')],
                     '0000/0010/0020/0020', '0000/2210/0050/0050')

    def test_diagonal_symbols_are_clipped_independently(self):
        self.predict([('000/050/000', '102/000/304'),
                      ('500/000/000', '000/040/000')],
                     '0000/0005/0000', '0010/0000/0030')

    def test_quadrant_uses_an_even_canvas(self):
        self.verify(assembly._select_quadrant, '0201/0000/4300/0000', '0011/0011/0000/0000', 1)
        self.verify(assembly._select_quadrant, '020/100/000', None, 2)

    def test_weave_columns_preserves_leading_run(self):
        self.verify(assembly._weave_columns, '50073/50073/00073/00073/00073',
                    '50700/50700/00300/00300/00700')
        self.verify(assembly._weave_columns, '50073/00073/50073/00073/00073', None)

    def test_reflection_uses_the_long_arm_of_the_cross(self):
        self.verify(assembly._marked_reflection, '330000/030000/000000/011100/001000/001000',
                    '333300/033000/000000/000000/000000/000000', 1, True)

    def test_outline_interior_and_expanding_frame(self):
        self.verify(assembly._half_outline, '220000/200000/220000', '000000/022220/000000')
        self.verify(assembly._spread_frame, '00000/03330/03230/03330/00000',
                    '03330/32223/32323/32223/03330')

    def test_drape_on_both_sides_of_a_post(self):
        self.verify(assembly._drape_row, '12034/00000/00800/00800/00800',
                    '00000/00000/00800/02830/12834')

    def test_splash_occurs_only_on_contact(self):
        self.verify(assembly._falling_marks, '00000/00300/00000/66666/30000/00000',
                    '30003/03030/00300/66666/00000/30000', 6)
        self.verify(assembly._falling_marks, '00300/00000/00000/66666',
                    '00000/00300/00000/66666', 6)

    def test_diagonal_stamp_moves_away_from_marked_corners(self):
        self.verify(assembly._diagonal_stamps, '0000/0220/0260/0000',
                    '0000/0220/0222/0022', 6)

    def test_elbows_follow_matching_dots_only(self):
        self.verify(assembly._move_elbows, '44400800/48000000/40000000/00000006',
                    '00000444/00000480/00000400/00000006')

    def test_extension_preserves_interior_dividers(self):
        self.verify(assembly._stretch_to_marks, '33333000/30303006/33333000',
                    '33333330/30300036/33333330', False)
        self.verify(assembly._stretch_to_marks, '333000/343006/333000',
                    '333333/344443/333333', True)

    def test_one_step_perpendicular_turn_with_clipping(self):
        s = _Scene(grid('23000/00030/00000/00020'), 0)
        self.assertEqual(dynamics._turn_pairs(s, 2), [*grid('20000/00000/00000'), [0,10,0,2,0]])
        self.verify(dynamics._turn_pairs, '20302/00000/00300', None, 2)

    def test_broken_rail_collapses_and_solid_band_absorbs(self):
        self.verify(dynamics._collect_wall, '35000/00003/05003', '35000/00000/05300', 5, False)
        self.verify(dynamics._collect_wall, '3035500/0005503/0005500',
                    '0555500/0005550/0005500', 5, True)

    def test_fissure_is_required_on_each_line(self):
        self.verify(dynamics._fissures, '011210/012110', '110001/100011', 2)
        self.verify(dynamics._fissures, '011210/011110', None, 2)

    def test_edge_strip_growth_and_release(self):
        self.verify(dynamics._edge_bars, '45000/45500/40000', '45500/40044/40000', 4)

    def test_two_gates_between_source_and_target(self):
        s = _Scene(grid('0030300/1000002/0030300'), 0)
        self.assertEqual(dynamics._through_gates(s, 1),
                         [grid('0030300')[0], [0,0,10,0,10,0,1], grid('0030300')[0]])

    def test_compressed_channel_retains_its_center_mark(self):
        self.verify(dynamics._compress_channel, '00200/22222/01000/01000/01000/22222/00200',
                    '00200/00200/22222/01110/22222/00200/00200', 2)

    def test_rail_relay_preserves_offset_at_opposite_wall(self):
        s = _Scene(grid('40000/40030/00000/00004/00004'), 0)
        self.assertEqual(dynamics._relay(s, 4),
                         [[4,0,0,0,0], [4,3,3,10,0], *grid('00000/00004/33334')])
        self.verify(dynamics._relay, '40000/40030/00004', None, 4)

    def test_transfer_can_have_a_disconnected_template(self):
        self.verify(dynamics._transfer_group, '0000000/0300030/0000000/0012100',
                    '0000000/1010101/0000000/0000000', 2, 3)
        self.verify(dynamics._transfer_group, '0300003/0012100', None, 2, 3)

    def test_overlay_recolors_only_the_crossings(self):
        self.predict([('200/010/002', '200/030/002'),
                      ('0210/0100/0200', '0210/0300/0200')],
                     '00000/20102/00100', '00000/22322/00100')

    def test_ray_passes_through_glass_and_bounces_off_mirror(self):
        src = '10020/01020/00020/00020/00020'
        self.verify(dynamics._beam, src, '10020/01020/00120/01020/10020', 1, {2})
        self.verify(dynamics._beam, src, '10020/01020/00120/00010/00021', 1, set())

    def test_absorbing_block_and_disintegrating_block(self):
        self.verify(dynamics._enter_blocks, '0222003330/7222003337/0222003330',
                    '0222000000/0272000077/0222000000', 7, 2)

    def test_clipped_period_can_have_non_square_stride(self):
        self.verify(dynamics._sliding_period, '1231230/4564560/1231230/4564560/0000000',
                    '2312312/5645645/2312312/5645645/2312312')
        self.verify(dynamics._sliding_period, '121200/212100/121200/212300/000000', None)

    def test_joining_centers_swaps_the_line_for_its_endpoints(self):
        self.verify(dynamics._join_centers, '00100/00100/00100/00000/02002',
                    '00200/00000/00200/00000/01111')

    def test_junctions_in_both_orientations(self):
        self.verify(dynamics._junctions, '00200/00000/33333/00000/00000',
                    '00200/03330/33233/03330/00000', 3, False)
        self.verify(dynamics._junctions, '00300/00300/20300/00300/00300',
                    '00300/03330/23230/03330/00300', 3, False)
        s = _Scene(grid('00200/03330/03230/03330/00200'), 0)
        self.assertEqual(dynamics._junctions(s, 2, True),
                         [*grid('00200/03330'), [10,3,2,3,10], *grid('03330/00200')])

    def test_random_reversal_is_an_involution(self):
        rng = random.Random(104579)
        for _ in range(60):
            h, w = rng.randrange(3, 14), rng.randrange(3, 14)
            g = [[0]*w for _ in range(h)]
            for i in range(h):
                if not i%2:
                    g[i] = [rng.randrange(1, 10) for _ in range(w)]
                else:
                    g[i][-1 if i%4 == 1 else 0] = rng.randrange(1, 10)
            moved = dynamics._reverse_path(_Scene(g, 0))
            self.assertEqual(Counter(chain(*moved)), Counter(chain(*g)))
            self.assertEqual(dynamics._reverse_path(_Scene(moved, 0)), g)


if __name__ == '__main__':
    unittest.main()
