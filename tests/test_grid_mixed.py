"""Synthetic geometry with changed palettes, dimensions and ambiguous inputs."""

import unittest
from copy import deepcopy

from test_grid_search import grid, problem

from rivet import grid_mixed as m
from rivet import grid_mixed_dynamics as dynamics
from rivet import grid_mixed_frames as frames
from rivet import grid_mixed_motion as motion
from rivet import grid_mixed_patterns as patterns
from rivet.grid_search import _Scene, search


class Mixed(unittest.TestCase):
    def verify(self, fn, source, expected, *args, bg=0):
        before = grid(source)
        scene = _Scene(deepcopy(before), bg)
        actual = fn(scene, *args)
        self.assertEqual(scene.g, before)
        if expected is None:
            self.assertIsNone(actual)
        else:
            self.assertEqual(actual, [[int(x, 20) for x in line] for line in expected.split('/')])

    def test_only_a_unique_color_with_paired_edge_endpoints(self):
        self.verify(m._opposed, '6070/7007/0070', '0070/7777/0070')
        self.verify(m._opposed, '0060/7007/0060', None)
        self.verify(m._opposed, '0060/7007/0240', '0000/7777/0000')

    def test_uncover_mirrored_shape_and_reject_overlapping_cover(self):
        self.verify(m._uncover, '00800/22888/22080/00000', '00800/88888/08080/00000')
        self.verify(m._uncover, '00800/02228/02220/00000', None)

    def test_sort_solid_enclosed_and_open_objects(self):
        self.verify(
            m._align, '01110/01010/01110/00000/01110/01000/01110', 'AAA00/A0A00/AAA00/00000/00BBB/00B00/00BBB'
        )
        self.verify(m._align, '010/000', None)

    def test_axis_decides_color_even_if_a_shape_is_wide(self):
        self.verify(m._symmetry, '01010/11111/01110/00100', '0A0A0/AAAAA/0AAA0/00A00')
        self.verify(m._symmetry, '01000/11100/01000', None)
        self.verify(m._symmetry, '01000/11100/01001/01000', '0A000/AAA00/0A000/0A000')

    def test_vote_ignores_exterior_and_rejects_tied_seeds(self):
        self.verify(m._enclosed_votes, '111112/120210/103010/111110', '111110/122210/122210/111110')
        self.verify(m._enclosed_votes, '11111/12031/11111', None)

    def test_matching_frames_drop_unmatched_sizes(self):
        self.verify(
            m._matching_frames,
            '111022203333/111020203003/111022203333',
            '111022200000/111022200000/111022200000',
        )
        self.verify(m._matching_frames, '1110222/1110222/1110222', None)

    def test_panel_mark_and_row_palette(self):
        self.verify(m._panel_stamp, '11030/00300/33333/00300/00300', None, False)
        self.verify(m._panel_stamp, '11330/00300/33333/00300/00300', '11311/00300/33333/00300/00300', False)
        self.verify(m._panel_stamp, '11350/00355/33333/66300/00300', '10310/11311/33333/60360/66366', True)

    def test_column_marker_clears_matching_stripe(self):
        self.verify(m._column_beams, '0407/0401/0500/0007', '0407/0007/0407/0400')
        self.verify(m._column_beams, '0000/0401/0000', None)

    def test_displacement_key_for_ring_and_cross(self):
        self.verify(m._offset_cross, '11100/12100/11100/00000/02310', '22111/22121/22111/21222/12222')
        self.verify(m._offset_cross, '11100/12100/11100/00000/02330', None)

    def test_corner_triangle_counts_only_loose_marks(self):
        self.verify(patterns._corner_count, '20000/00000/30030/00000/00011', '33000/30000/00000/00000/00011')
        self.verify(patterns._corner_count, '20002/00000/30030/00000/00011', None)

    def test_axis_and_source_side_require_a_separate_dot(self):
        self.verify(patterns._axis_copy, '00300/11311/31310/11311', '00300/11311/31313/11311')
        self.verify(patterns._axis_copy, '00300/11311/11310/11311', None)

    def test_swapping_silhouettes_uses_panel_grounds(self):
        self.verify(patterns._swap_panels, '1710222/1110228', '1110212/1120222')
        self.verify(patterns._swap_panels, '1710222/1110222', None)

    def test_corner_keys_on_identical_cutouts(self):
        self.verify(
            patterns._nested_markers,
            '3880888/8008008/8008008/8888888',
            '0880888/8338008/8338008/8888888',
            bg=8,
        )
        self.verify(patterns._nested_markers, '3880888/8008008/8008808/8888888', None, bg=8)

    def test_noise_swatches_and_rotated_shape(self):
        self.verify(
            patterns._highlight, '151000001/511000110/515000011', '151000551/511000115/515000511', 1, 5
        )
        self.verify(patterns._highlight, '115000/150010/000011', None, 1, 5)

    def test_protected_pigment_survives_a_crossing(self):
        self.verify(patterns._protected_cross, '1111/2301/1111', '1311/2333/1311', 3, 2)
        self.verify(patterns._protected_cross, '1311/2301/1131', None, 3, 2)

    def test_wall_blocks_each_ray_independently(self):
        self.verify(patterns._rays, '00000/00100/40200/00000', '00000/00100/AA2AA/00A00', 2, 1)
        self.verify(patterns._rays, '00000/02100/40200/00000', None, 2, 1)

    def test_halo_only_from_embedded_markers(self):
        self.verify(patterns._halo, '11100/12100/11102', 'AAA00/A2A00/AAA02', 2)
        self.verify(patterns._halo, '11100/12000/11102', None, 2)

    def test_full_search_roundtrip_and_no_mutation(self):
        task = problem(
            [('6030/3003/0030', '0030/3333/0030'), ('0060/7007/0240', '0000/7777/0000')],
            ['05000/02001/00000/05000'],
        )
        before = deepcopy(task)
        result = search(task, timeout_ms=2000)
        self.assertEqual(task, before)
        self.assertEqual(result['status'], 'unique', result)
        self.assertEqual(result['candidates'][0]['predictions'], [grid('05000/05000/05000/05000')])

    def test_growing_chain_recolors_tail_around_a_bend(self):
        self.verify(motion._snake, '110000/010000/011001', '110000/010000/011111')
        self.verify(motion._snake, '1100000/0100000/0110003', '3300000/0300000/0111113')
        self.verify(motion._snake, '30011003', None)
        self.verify(motion._snake, '00100/01113/00100', None)

    def test_tile_extends_to_partial_last_copy(self):
        self.verify(motion._repeat, '33300001/30300001/33300001', '33333333/30330330/33333333')
        self.verify(motion._repeat, '33300001/30300001/33300000', None)

    def test_bead_steps_end_on_the_matching_center(self):
        self.verify(motion._beads, '111020/121020/111020', '111111/121121/111111')
        self.verify(motion._beads, '111030/121030/111030', None)

    def test_pointer_moves_only_its_own_rectangle(self):
        self.verify(motion._push, '111022/111122/111022', '011122/011122/011122')
        self.verify(motion._push, '111022/111122/110022', None)
        self.verify(motion._push, '11122/11122/11120', None)

    def test_stencil_sends_rays_to_the_panel_boundary(self):
        self.verify(motion._stencil, '030011111/343011411/030011111', '000011311/000033433/000011311')
        self.verify(motion._stencil, '030011111/343011511/030011111', None)

    def test_bracket_reflection_removes_exterior_noise(self):
        self.verify(
            frames._mirror_frames,
            '11000110/10200010/00000002/10000010/11000110',
            '11000110/10202010/00000000/10000010/11000110',
        )
        self.verify(frames._mirror_frames, '11000110/10200010/00000002/10000010/11000010', None)

    def test_three_corners_vote_for_the_rim(self):
        self.verify(
            frames._ribbon,
            '0011000330/0010000030/4000000000/0010000010/0011000110',
            '3311111113/3313333313/4313333313/3313333313/3311111113',
        )
        self.verify(frames._ribbon, '0011000330/0010000030/4000000000/0010000030/0011000330', None)

    def test_noisy_window_must_have_one_copy(self):
        self.verify(
            frames._outline,
            '777700000/711700110/711700110/777700000',
            '777707777/711707117/711707117/777707777',
        )
        self.verify(frames._outline, '777700000/711701110/711701110/777700000', None)

    def test_corridors_preserve_walls_and_open_a_door(self):
        self.verify(
            frames._corridors,
            '33300333/30300303/30300303/30300303/33300333',
            '33300333/30333303/30000003/30333303/33300333',
        )
        self.verify(frames._corridors, '3330333/3030303/3330333/0000000/3330333/3030303/3330333', None)

    def test_dotted_frame_keeps_exterior_lattice(self):
        self.verify(
            frames._dot_packing,
            '20202020101/00000000000/20101020101/00000000000/20202020101/03030000000/10101010101',
            '22222220101/20000020000/20333020101/20000020000/22222220101/00000000000/10101010101',
        )
        self.verify(frames._dot_packing, '20302/03000/10101', None)

    def test_upward_marker_routes_around_a_ledge_or_stops_at_a_wall(self):
        self.verify(dynamics._passage, '00000/07700/00000/00000/06000', '00060/0B7A0/0CAD0/0A000/06000')
        self.verify(dynamics._passage, '00000/07700/00070/00000/06000', '00000/07700/06070/0A000/06000')
        self.verify(dynamics._passage, '00000/07700/00000/06000/00000', None)

    def test_split_uses_visible_seam_not_total_width(self):
        self.verify(dynamics._split, '11100/02000/02000/11100', '02220/00100/01000/22200')
        self.verify(dynamics._split, '111/020/020/111', None)
        self.verify(dynamics._split, '11100/02000/01000/11100', None)

    def test_teeth_slope_toward_the_previous_edge(self):
        self.verify(dynamics._legs, '000111/000101/000101/222222', '111000/101000/010100/22AAAA')
        self.verify(dynamics._legs, '111000/101000/101000/222222', '000111/000101/001010/AAAA22')
        self.verify(dynamics._legs, '111000/101000/100000/222222', None)

    def test_transfer_requires_one_largest_figure_and_four_tips(self):
        self.verify(
            dynamics._transfer,
            '0000000/0011100/0001000/0220330/0004000/0004000/0000000',
            '0011100/0011100/0001000/0200030/0000000/0004000/0000000',
        )
        self.verify(dynamics._transfer, '0001000/0001000/0220330/0004000/0004000', None)

    def test_legend_marks_the_clipped_radius(self):
        self.verify(dynamics._legend_rings, '12300/44444/00000/00100/00000', '12400/44444/32223/32123/32223')
        self.verify(dynamics._legend_rings, '12300/44444/00000/00101/00000', None)
