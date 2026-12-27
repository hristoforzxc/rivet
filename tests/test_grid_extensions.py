"""Out-of-sample and rejection cases for additions to sparse scenes."""

import unittest
from copy import deepcopy

from test_grid_search import grid, problem

from rivet import grid_extension_copies as copies
from rivet import grid_extension_lines as lines
from rivet import grid_extension_masks as masks
from rivet import grid_extension_paths as paths
from rivet import grid_extension_routes as routes
from rivet import grid_extension_tiles as tiles
from rivet import grid_extensions as ext
from rivet.grid_search import _Scene, search


class Extensions(unittest.TestCase):
    def verify(self, fn, src, expected, *args):
        scene = _Scene(grid(src), 0)
        actual = fn(scene, *args)
        self.assertEqual(scene.g, grid(src))
        if expected is None:
            self.assertIsNone(actual)
        else:
            self.assertEqual(actual, [[int(x, 20) for x in row] for row in expected.split('/')])

    def predict(self, train, query, expected):
        task = problem(train, [query])
        before = deepcopy(task)
        result = search(task, timeout_ms=1200)
        self.assertEqual(task, before)
        self.assertIn(result['status'], ('unique', 'ambiguous'), result)
        self.assertEqual(result['candidates'][0]['predictions'], [grid(expected)], result)

    def test_shortest_gap_including_adjacent_pair(self):
        self.verify(ext._shortest, '60006/03330', None)
        self.verify(ext._shortest, '60006/03030/40004', '60006/03330/40004')
        self.verify(ext._shortest, '60006/03300', '60006/03300')

    def test_capped_stripe_and_divided_summary(self):
        self.verify(ext._flare, '000000/000000/001100/114411', '400004/040040/001100/114411')
        self.verify(ext._flare, '000/030/355', None)
        self.verify(ext._summary, '121/888/000/000', '121/888/000/010')
        self.verify(ext._summary, '123/888/000', None)

    def test_prefix_does_not_repeat_row_marker(self):
        self.verify(ext._prefix, '702/730/044/000/000/000', '702/730/044/002/030/002')
        self.verify(ext._prefix, '702/030/744/000', None)

    def test_pointer_chooses_mirror_destination(self):
        self.verify(ext._pointer, '002300/000100/003000/004400', '322300/100100/003000/004400')
        self.verify(ext._pointer, '002300/000100/003300/004400', None)

    def test_signed_bar_totals(self):
        self.verify(ext._sum_bars, '50000/50700/50700', '50000/50700/5070A', {7})
        self.verify(ext._sum_bars, '50000/50700/50700', None, {5})
        self.verify(ext._sum_bars, '50000/00700/50700', None, {7})

    def test_periodic_outline_requires_one_contiguous_seed(self):
        self.verify(ext._dashes, '2200/0000/0000/0000', '2200/0002/0002/2200')
        self.verify(ext._dashes, '2002/0000/0000/0000', None)

    def test_taper_and_edge_diagonal(self):
        self.verify(ext._slope, '0000/4400/0000/0000', 'AAA0/4400/B000/0000')
        self.verify(ext._slope, '0000/0400/0000', None)
        self.verify(ext._edge_diagonal, '9000/9000/9000/9000', '900B/90B0/9B00/9AAA')
        self.verify(ext._edge_diagonal, '900/900', None)

    def test_triangle_retains_guide_and_existing_vertices(self):
        self.verify(ext._triangle, '1001/0000/0100/0001', '1001/AA00/A1A0/AAA1')
        self.verify(ext._triangle, '1001/0100/0000/0001', None)

    def test_elbows_with_clipping_and_overlap_priority(self):
        src = '00000/00020/60022/66000/00000'
        self.verify(ext._elbows, src, '00000/0G020/6GC22/66CC0/00000', {2}, True)
        self.verify(ext._elbows, src, '00000/0G020/6GG22/66CC0/00000', {2}, False)
        self.verify(ext._elbows, '660/660', None, set(), True)
        self.verify(ext._elbows, '600/660', '6GG/660', set(), False)

    def test_frame_corners_ignore_filled_rectangles(self):
        self.verify(ext._corners, '0000/0550/0550/0000', '0AA0/A55A/A55A/0AA0')
        self.verify(ext._corners, '555/555/555', '555/555/555')

    def test_histogram_from_frequency_key(self):
        self.verify(ext._frequency, '11000/00000/00000/66666/83877', '11000/80877/80877/66666/83877')
        self.verify(ext._frequency, '11000/00000/66666/83877', None)

    def test_wave_regions_in_horizontal_order(self):
        self.verify(ext._waves, '80808/08080', '80808/A8A8A', 2)
        self.verify(ext._waves, '88888/00000', None, 2)

    def test_mirror_ray_rejects_unoriented_obstacle(self):
        self.verify(ext._beam, '00000/00050/22005/00000/00000', '00000/00050/22225/00020/00020', 2)
        self.verify(ext._beam, '00000/00000/22005/00000/00000', None, 2)

    def test_learned_rings_reject_unknown_successors(self):
        self.verify(ext._rings, '002/000/000', '342/234/423', {2: 4, 4: 3, 3: 2})
        self.verify(ext._rings, '002/000/000', None, {2: 4, 4: 3})
        self.predict(
            [('200/000/000', '243/432/324'), ('030/000/000', '232/424/343')],
            '0000/0040/0000',
            '4232/2343/4232',
        )

    def test_learned_rows_and_posts_reject_missing_rules(self):
        self.verify(ext._descent, '121/000', None, {(2, 1): 5})
        self.predict(
            [('11111/00000/00000', '11111/02220/00100'), ('222222/000000/000000', '222222/011110/002200')],
            '1111111/0000000/0000000/0000000',
            '1111111/0222220/0011100/0002000',
        )
        self.verify(ext._posts, '00000/00000/00000/44142', '00002/00104/00404/44142', {1: 2, 2: 3})
        self.verify(ext._posts, '00000/00000/00000/44142', None, {1: 2})

    def test_stair_and_guide_strips(self):
        self.verify(paths._stair, '00000/00000/04000/02000', '00002/00022/04220/02200')
        self.verify(paths._stair, '00000/04000/02020', None)
        self.verify(paths._strips, '900/900/922/933', '922/933/922/933', 9)
        self.verify(paths._strips, '900/922/900/933', None, 9)

    def test_unique_edge_vote_only(self):
        self.verify(paths._votes, '5315/5005/5005/5535', '5315/5335/5335/5535')
        self.verify(paths._votes, '5315/5005/5005/5555', None)

    def test_quadrant_palettes_and_missing_colors(self):
        self.verify(paths._fold, '1230/2140/0560/0070', '1234/2143/0567/5076')
        self.verify(paths._fold, '1230/2104/0506/0070', None)

    def test_nested_frames_and_corner_distance_ties(self):
        self.verify(paths._frames, '201000/201000/001000', None)
        self.verify(
            paths._frames,
            '002020/002022/002000/002222/000000/000000',
            '2A2A2A/2A2A22/2A2AAA/2A2222/2AAAAA/222222',
        )
        self.verify(paths._corner_rings, '30004/00000/00000', '30004/00000/33044')
        self.verify(paths._corner_rings, '03004/00000/00000', None)

    def test_plus_and_diamond_projection(self):
        self.verify(paths._star, '00000/00200/02220/00200/00000', 'A0B0A/0A2A0/B222B/0A2A0/A0B0A', 2)
        self.verify(paths._star, '00000/02000/02220/00200/00000', None, 2)
        self.verify(paths._project, '00630/06060/60006/06060/00600', '00630/06060/60036/06060/00600', 6)
        self.verify(paths._project, '00630/06060/60006/06000/00600', None, 6)

    def test_spiral_may_reenter_after_leaving_grid(self):
        self.verify(paths._spiral, '00000/00200/00000/00000/00000', '20202/20202/20002/22222/00000', 2)
        self.verify(paths._spiral, '00400/00200/00000/00000/00000', '00400/00200/00000/00000/00000', 2)
        self.verify(
            paths._vectors,
            '03000/00000/50000/00000/00000',
            '03000/0A000/5BAA5/BA000/03000',
            {3: (4, 0), 5: (0, 4)},
            (1, -1),
        )
        self.verify(paths._vectors, '03000/00000', None, {3: (4, 0)}, (1, -1))

    def test_connector_hull_and_orthogonal_bridges(self):
        self.verify(lines._hull, '20000/00000/00002', '2AA00/0A0A0/00AA2')
        self.verify(lines._hull, '20000/00000/00003', None)
        self.verify(lines._bridge, '000000/000000/700006/000000/000000', '077660/070060/770066/070060/077660')
        self.verify(lines._bridge, '700006/000000', None)
        self.verify(lines._doglegs, '02340/00004/20000/00000', '02340/02344/22300/00300')
        self.verify(lines._doglegs, '02340/00004/00002/00000', None)

    def test_tree_crosses_and_nearest_rail(self):
        self.verify(lines._tree, '00300/00003/30000/00300', '00300/00AA3/3AA00/00300')
        self.verify(lines._tree, '00300/00003/30000/03000', None)
        self.verify(
            lines._crosslinks,
            '030000/333000/030000/000030/000333/000030',
            '030000/333000/03A000/000A30/000333/000030',
        )
        self.verify(lines._rails, '000/040/000/060/000', '444/444/404/666/666')
        self.verify(lines._rails, '000/042/000', None)

    def test_outlines_and_holes(self):
        self.verify(lines._framed, '22222/20002/20202/20002/22222', '22222/2AAA2/2A2A2/2AAA2/22222')
        self.verify(lines._framed, '22022/20002/20202/20002/22222', None)
        self.verify(lines._framed, '22222/20002/20002/20002/22222', None)
        self.verify(lines._framed, '22222/20202/20202/20002/22222', None)
        self.verify(lines._framed, '666666/660006/600006/666666', '666666/66ABA6/6AABA6/666666')
        self.verify(lines._halo, '00000/01110/01010/01110/00000', 'AAAAA/A111A/A1B1A/A111A/AAAAA')
        self.verify(lines._halo, '00000/01010/01010/01110/00000', '00000/01010/01010/01110/00000')

    def test_deflected_traces_and_stopping_obstacles(self):
        self.verify(lines._drift, '00200/00000/40000/00000', '00200/00200/40020/00020', 2)
        self.verify(lines._drift, '00200/00000/04000/00000', None, 2)
        self.verify(lines._climb, '0000/0770/0000/0200', '0002/0772/0222/0200', 2)
        self.verify(lines._climb, '0000/0770/0200/0000', None, 2)

    def test_aimed_marker_echo_and_edge_hit(self):
        self.verify(lines._echo, '11000/11000/00200/00000/00000', '11000/11000/00220/00220/00002', 2)
        self.verify(lines._echo, '11000/11002/00000', None, 2)
        self.verify(lines._cannon, '00000/00000/08000/82000/08000', '00002/00002/08002/82022/08002')
        self.verify(lines._cannon, '00000/00000/08000/82000/00000', None)

    def test_quadrants_agree_on_multiplicity(self):
        self.verify(tiles._corner_sets, '12010/10013/00000/01032/23010', '12012/13013/00000/11032/23011')
        self.verify(tiles._corner_sets, '12010/10013/00000/01032/03010', None)

    def test_empty_squares_are_disjoint_and_left_aligned(self):
        self.verify(tiles._empty_squares, '00000/00000/11000', 'AAAAA/AAAAA/11AAA')
        self.verify(tiles._empty_squares, '010/020', None)

    def test_rare_color_mirrored_across_diagonal(self):
        self.verify(tiles._reflect_rare, '5001/2500/2050/0005', '5001/2500/2050/1005', 5)
        self.verify(tiles._reflect_rare, '5001/2500/2050/2005', None, 5)
        self.verify(tiles._dotted_frame, '40002/00000/00000/00000/20004', '42A42/22044/A000A/44022/24A24')
        self.verify(tiles._dotted_frame, '40002/00000/00000/00000/40002', None)

    def test_growth_through_a_marker_and_from_an_edge(self):
        self.verify(tiles._fans, '000000/010100/002020/000000', 'A00010/0A0102/1020A0/02000A')
        self.verify(tiles._fans, '01010/20000', None)
        self.verify(tiles._forks, '00000/00000/04340/04440', '04340/04340/04340/04440')
        self.verify(tiles._forks, '000/344/444', None)

    def test_copied_handle_and_repeat_clipping(self):
        self.verify(
            tiles._flip_handles, '020/222/202/222/000/000/000/000/000', '020/222/202/222/000/BBB/B0B/BBB/0B0'
        )
        self.verify(tiles._flip_handles, '111/101/111', None)
        self.verify(tiles._repeat, '2200000/0200000/0000000/0000000', '220AA02/0200A00/0000000/000AA00', 2)

    def test_frame_colors_and_ticks(self):
        self.verify(
            tiles._boards,
            '88888088888/81808080828/88888088888/80848083808/88888088888',
            '88888088888/81828081828/88888088888/83848083848/88888088888',
        )
        self.verify(tiles._ticks, '111/202/000/101/000', '111/202/000/101/222')
        self.verify(tiles._ticks, '111/202/000/100/000', None)

    def test_multi_marker_cell_outline_ignores_internal_corridor(self):
        self.verify(
            tiles._partition_boxes,
            '300000000/088808880/083808080/088808880/000000003',
            '333333333/388808883/383808383/388808883/333333333',
        )
        self.verify(tiles._partition_boxes, '30000/08880/08080/08880/00000', None)

    def test_color_swatches_preserve_enclosed_holes(self):
        self.verify(
            tiles._keyed_shapes,
            '2400000/0002220/0002020/0002220/0000000',
            '2444444/0042224/0042024/0042224/0044444',
        )
        self.verify(tiles._keyed_shapes, '22000/00020', None)
        self.verify(tiles._legend, '20022/30002/00000/00000', '20022/30002/00033/00003', True)
        self.verify(tiles._legend, '20022/30002/00000', None, True)

    def test_align_complementary_masks_without_overwriting(self):
        self.verify(copies._union, '11020/01022', '11022/11022')
        self.verify(copies._union, '1120/0122/2100', None)

    def test_lattice_rays_require_a_matching_fragment(self):
        self.verify(copies._rays, '11020000/01000000', '11022022/01002002')
        self.verify(copies._rays, '11000200/01000000', None)
        self.verify(copies._rays, '11000/01000/00000/00020/00000', '11000/01000/00000/00022/00002')

    def test_cycle_inferred_from_nonconsecutive_palette(self):
        self.verify(copies._cycle, '190/901/010/190/901/019', '190/901/019/190/901/019')
        self.verify(copies._cycle, '190/911/010/190/901/019', None)
        self.verify(copies._cycle, '190/900/010/190/900/010', None)

    def test_dotted_rings_require_two_equal_side_keys(self):
        self.verify(copies._dotted_rings, '12000/20000/00000/00000/00000', '12221/20002/20002/20002/12221')
        self.verify(copies._dotted_rings, '12000/30000/00000/00000/00000', None)

    def test_stretch_one_panel_and_copy_outer_margins(self):
        self.verify(
            copies._panel,
            '7777777777/7111700007/7121700007/7311700007/7777777777',
            '7777777777/7111700007/7121702207/7311730007/7777777777',
        )
        self.verify(copies._panel, '7777777777/7111700007/7121701007/7777777777', None)

    def test_notches_follow_color_on_the_facing_side(self):
        self.verify(
            copies._notches,
            '0111110/3000004/3900094/3990994/3999994/0222220',
            '0111110/3001004/3911194/3991994/3999994/0222220',
        )
        self.verify(copies._notches, '0121110/3000004/3900094/3990994/3999994/0222220', None)

    def test_outer_diagonal_contacts_exclude_edges(self):
        self.verify(copies._corner_touch, '00000/01010/00200/01010/00000', '20202/01010/20202/01010/20202')
        self.verify(copies._corner_touch, '110/020/010', None)

    def test_separate_mirror_colors_from_source_and_rails(self):
        self.verify(copies._mirrors, '01380/11300/01300', '01380/11388/01380')
        self.verify(copies._mirrors, '01308/11300/01300', None)

    def test_stroke_copies_respect_prefix_and_shape(self):
        self.verify(copies._stroke_copies, '10000/01111/00000/11000/00100', '10000/01111/00000/11000/001AA')
        self.verify(copies._stroke_copies, '10000/01111/00000/01100/00010', None)

    def test_edge_beam_changes_direction_by_wall_color(self):
        src = '00400/00000/00500/00000/00000'
        self.verify(routes._weave, src, '00400/04400/04500/04000/04000', 4, {5})
        self.verify(routes._weave, src, '00400/00440/00540/00040/00040', 4, set())
        self.verify(routes._weave, '00000/00400/00500', None, 4, {5})

    def test_parallel_track_rejects_a_blocked_connection(self):
        self.verify(routes._dogleg, '0200030/0200030/0000000/0900909', '0200030/0200030/0222220/0900909', 2)
        self.verify(routes._dogleg, '0200030/0200030/0009000/0900909', None, 2)

    def test_first_opening_and_signal_precedence(self):
        self.verify(
            routes._split, '003000/903000/000000/003000/003000', '093000/993000/099999/003000/003000', 9
        )
        self.verify(routes._split, '003000/093000/000000/003000/003000', None, 9)
        self.verify(
            routes._signals,
            '0300000/3830000/0300000/0000030/0000303/0000030',
            '0300000/3838808/0300000/0800030/0800303/0800030',
        )
        self.verify(routes._signals, '030/383/000', None)

    def test_corner_blocked_diagonal_and_staircase(self):
        self.verify(
            routes._arms,
            '0000000/0303000/0055500/0055500/0055500/0000000/0000000',
            '000000A/B3030A0/B055500/BB555BB/005550B/0A0B0AB/ABBB00A',
        )
        self.verify(routes._arms, '00300/05550/05550/00000', None)

    def test_cross_aperture_uses_inside_source(self):
        self.verify(routes._aperture, '00000/01010/00200/01010/00000', '00200/01210/22222/01210/00200')
        self.verify(routes._aperture, '00200/01010/00000/01010/00000', None)

    def test_regions_alternate_across_multiple_walls(self):
        self.verify(routes._regions, '03030/03030/03030', 'A3B3A/A3B3A/A3B3A')
        self.verify(routes._regions, '03000/03000/00000', None)

    def test_linked_tiles_leave_intervening_cells_intact(self):
        self.verify(
            routes._linked_tiles,
            '3233300032333/3333300033333/0000000000000/3233300032333/1111100011111',
            '3233322232333/3333300033333/0200000002000/3233322232333/1111100011111',
        )
        self.verify(routes._linked_tiles, '3230323/0000000/3330323/1110111', None)

    def test_connect_rooms_by_door_span_and_preserve_walls(self):
        self.verify(
            routes._rooms,
            '1111001111/1200001001/1001000021/1111001111',
            '1111001111/1222221221/1221222221/1111001111',
        )
        self.verify(routes._rooms, '11100111/12100021/11100111', None)

    def test_masked_cross_infers_radius_and_rejects_blocked_arm(self):
        self.verify(
            masks._hidden_motifs, '88088/88288/02002/88088/88088', '88A88/88288/A2AA2/88A88/88A88', False
        )
        self.verify(masks._hidden_motifs, '88088/88288/02802/88088/88088', None, False)

    def test_square_requires_unique_coverage_and_unmarked_center(self):
        self.verify(
            masks._hidden_motifs, '88888/82008/80028/80008/88888', '88888/82AA8/8AB28/8AAA8/88888', True
        )
        self.verify(masks._hidden_motifs, '88888/82008/80228/80008/88888', None, True)
        self.verify(masks._hidden_motifs, '888888/802008/800008/802008/888888', None, True)

    def test_band_colors_wrap_and_require_disjoint_spans(self):
        self.verify(masks._cyclic_bands, '101003/011030/100003', '131013/311031/133013')
        self.verify(masks._cyclic_bands, '101003/031030/100003', None)

    def test_chevrons_derive_axis_from_edge_and_side_swatches(self):
        self.verify(masks._chevrons, '00220/00000/00345/00000/00000', '34223/03434/00345/03434/34003')
        self.verify(masks._chevrons, '00220/00010/00345/00000/00000', None)

    def test_relative_stamp_rejects_conflicting_anchors(self):
        self.verify(masks._stamp, '0100/0000', '2130/6666', {1: 6}, {(0, -1): 2, (0, 1): 3})
        self.verify(masks._stamp, '0110/0000', None, {1: 6}, {(0, -1): 2, (0, 1): 3})
        self.predict(
            [('00100/00000', '02130/66766'), ('010000/000000/000010/000000', '213000/676666/000213/666676')],
            '0001000/0000000',
            '0021300/6667666',
        )

    def test_reflected_mask_treats_middle_line_as_matched(self):
        self.verify(masks._reflection_mask, '0200/2000/2200', 'A2BB/2BBB/22BB', 0)
        self.verify(masks._reflection_mask, '0200/2000/2200', 'B2AB/2BBA/22AA', 1)
        self.verify(masks._reflection_mask, '0000/2010/2200', None, 0)

    def test_single_polyline_minimizes_bends_and_rejects_ties(self):
        self.verify(routes._connect_fragments, '1070/0000/1011', '1070/1000/1111', {7}, lambda: None)
        self.verify(routes._connect_fragments, '1007/0000/0010', None, {7}, lambda: None)
        self.verify(routes._connect_fragments, '1000/0070/0010', '1000/1070/1110', {7}, lambda: None)
        self.verify(routes._connect_fragments, '1040/0000/4010', None, {7}, lambda: None)

    def test_polyline_stops_if_dense_turns_exhaust_the_search_budget(self):
        cells = [[int(r == c) for c in range(8)] for r in range(8)]
        cells[0][-1] = 5
        ticks = []
        self.assertIsNone(routes._connect_fragments(_Scene(cells, 0), {5}, lambda: ticks.append(1)))
        self.assertGreater(len(ticks), 0)
        self.assertLessEqual(32 * len(ticks), routes._ROUTE_STATE_LIMIT)

    def test_geometry_with_transposed_axes_and_an_occupied_zero_color(self):
        palette = {0: 9, 1: 0, 2: 3, 7: 6, 8: 4}

        def convert(rows):
            return [[palette.get(x, x) for x in col] for col in zip(*rows)]

        for transform, source, expected, args in (
            (routes._connect_fragments, '1070/0000/1011', '1070/1000/1111', ({6}, lambda: None)),
            (
                routes._rooms,
                '1111001111/1200001001/1001000021/1111001111',
                '1111001111/1222221221/1221222221/1111001111',
                (),
            ),
            (masks._hidden_motifs, '88888/82008/80028/80008/88888', '88888/82AA8/8AB28/8AAA8/88888', (True,)),
            (lines._framed, '111111/110001/100001/111111', '111111/11ABA1/1AABA1/111111', ()),
        ):
            with self.subTest(rule=transform.__name__):
                scene = _Scene(convert(grid(source)), palette[0])
                wanted = convert([[int(x, 20) for x in row] for row in expected.split('/')])
                self.assertEqual(transform(scene, *args), wanted)
                self.assertEqual(scene.g, convert(grid(source)))
