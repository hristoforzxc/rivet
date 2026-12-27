"""Synthetic input pairs for size-changing patterns and independent queries."""
from copy import deepcopy
import unittest

from rivet.grid_search import _Scene, _transpose, search
from test_grid_search import grid, problem


class CompositionTests(unittest.TestCase):
    def predict(self, examples, queries, expected):
        data = problem(examples, queries)
        snapshot = deepcopy(data)
        result = search(data, timeout_ms=1200)
        self.assertEqual(data, snapshot)
        self.assertIn(result['status'], ('unique', 'ambiguous'), result)
        self.assertIn([grid(g) for g in expected], [c['predictions'] for c in result['candidates']], result)

    def test_extend_edges_except_the_corners(self):
        self.predict([('21/43','0210/2211/4433/0430'), ('543/828','05430/55433/88288/08280')],
                     ['17/06/59', '45'], ['0170/1177/0066/5599/0590','0450/4455/0450'])

    def test_separate_stacked_halves_with_an_offset(self):
        self.predict([('105/883','1054/4444/4883'), ('22/25/13/27','224/254/444/413/427')],
                     ['2/9','32/14'], ['24/44/49', '324/444/414'])

    def test_reflected_wave_does_not_repeat_endpoints(self):
        self.predict([('12/23/34','12/23/34/23/12'), ('15/36/40/90','15/36/40/90/40/36/15')],
                     ['8/7/6/5/4'], ['8/7/6/5/4/5/6/7/8'])

    def test_extend_a_partly_observed_period_and_substitute_ink(self):
        self.predict([('12/34/12/34/12','19/34/19/34/19/34/19/34'),
                      ('10/11/12/10/11','10/11/19/10/11/19/10/11')],
                     ['14/72/61/14/72'], ['14/79/61/14/79/61/14/79'])

    def test_variable_replication_counts_follow_axes(self):
        self.predict([('21/43','2121/4343/2121/4343'), ('516/278','516516516/278278278/516516516/278278278')],
                     ['43/86/78'], ['4343/8686/7878/4343/8686/7878/4343/8686/7878'])

    def test_variable_ink_inverse_tiles(self):
        self.predict([('06/60','6060/0606/6060/0606'), ('400/040','044044/404404/044044/404404')],
                     ['77/07/00'], ['0000/7070/7777/0000/7070/7777'])

    def test_paint_diagonal_neighbors_after_copying(self):
        self.predict([('020/000','020020/505505/020020/505505'),
                      ('000/007/000','050550/007007/050550/050550/007007/050550')],
                     ['03/00/00'], ['0303/5050/5050/0303/5050/0000'])

    def test_local_offset_wraps_inside_a_repeated_tile(self):
        self.predict([('200/000','200200/001001/200200/001001'),
                      ('000/003/000','010010/003003/000000/010010/003003/000000')],
                     ['0000/4000'], ['00010001/40004000/00010001/40004000'])

    def test_mirror_and_invert_beside_the_touched_edge(self):
        self.predict([('400/440','770400/700440'),
                      ('002/022','002077/022007')], ['0900/9900'], ['77070900/77009900'])

    def test_copies_follow_a_uniform_row_or_column(self):
        self.predict([('23/11','0000/0000/2323/1111'), ('62/63','6200/6300/6200/6300')],
                     ['41/44'], ['4100/4400/4141/4444'])

    def test_crop_and_arrange_quarter_turns(self):
        self.predict([('0230/0450','004200/005300/230054/450032/003500/002400'),
                      ('067/000','00600/00700/67076/00700/00600')],
                     ['12/89'], ['008100/009200/120098/890021/002900/001800'])

    def test_panels_form_a_colored_tensor_product(self):
        self.predict([('0120/1104','0200/2200/0004/0044'), ('1005/2305','0100/0100/0203/0203')],
                     ['0620/6668'], ['0200/2200/0608/6688'])

    def test_fractal_tiles_use_regular_sampling_before_substitution(self):
        self.predict([('1122/1122/3300/3300/5555/1000/0001/0000/0010',
                       '12000000/30000000/00000012/00000030/00000000/00000000/00001200/00003000'),
                      ('0044/0044/8822/8822/5555/0000/0200/0220/0000',
                       '00000000/00000000/00040000/00820000/00040400/00828200/00000000/00000000')],
                     ['6600/6600/1177/1177/5555/0000/0000/7000/0000'],
                     ['00000000/00000000/00000000/00000000/60000000/17000000/00000000/00000000'])

    def test_refuse_to_reduce_nonuniform_cells(self):
        from rivet.grid_composition import _substitute
        scene = _Scene(grid('1132/1122/6600/6600/8888/0000/0000/0000/0020'), 0)
        self.assertIsNone(_substitute(scene, True, 2))

    def test_color_mask_uses_seen_swatch_when_both_halves_are_monochrome(self):
        self.predict([('0120/1104','0200/2200/0004/0044'),('2301/0001','0203/0203/0000/0000')],
                     ['0100/1140'], ['0000/0000/0400/4400'])

    def test_rules_from_uniform_grids_use_their_size_as_spacing(self):
        self.predict([('11/11','001001/001001/111111/001001/001001/111111'),
                      ('22','002002/222222/002002/222222/002002/222222')],
                     ['777/777'], ['000700/000700/777777/000700/000700/777777'])

    def test_repeat_traces_only_as_far_as_the_new_canvas_allows(self):
        self.predict([('120/000','120000/012000/001200/000120'),
                      ('300/004','300000/034000/003400/000340')],
                     ['050/300'], ['050000/305000/030500/003050'])

    def test_diagonal_repetitions_allow_a_partially_clipped_last_tile(self):
        from rivet.grid_composition import _continue_diagonal
        base = _Scene(grid('23000/32000/00230/00320/00002'),0)
        self.assertEqual(_continue_diagonal(base,2,False),grid(
            '2300000000/3200000000/0023000000/0032000000/0000230000/0000320000/0000002300/0000003200/0000000023/0000000032'))
        self.assertIsNone(_continue_diagonal(_Scene(grid('120/222/471'),0),2,False))

    def test_diagonal_fan_from_variable_length_row(self):
        self.predict([('20','02/20'),('01','00/01'),('35','0003/0035/0350/3500')],
                     ['080'], ['000/008/080'])

    def test_two_diagonal_copies_with_guides_between_marks(self):
        self.predict([('02/00/02','0200/6666/0200/0002/6666/0002'),
                      ('800/000/800','800000/666666/800000/000800/666666/000800')],
                     ['003/000/003/000'],['003000/666666/003000/000000/000003/666666/000003/000000'])

    def test_zoom_by_sampling_an_occupied_subgrid_then_stretching(self):
        self.predict([('0000/0100/0000/0402','11110000/11110000/11110000/11110000/44442222/44442222/44442222/44442222'),
                      ('0000/0008/0000/0500','00008888/00008888/00008888/00008888/55550000/55550000/55550000/55550000')],
                     ['00/09/00/00'],['9999/9999/9999/9999/0000/0000/0000/0000'])

    def test_repeat_nested_shelves_without_blank_border(self):
        self.predict([('120/220/000','121212/221212/111212/222212/111112/222222'),
                      ('573/773/333','573573/773573/333573/555573/777773/333333')],
                     ['43/33'], ['4343/3343/4443/3333'])

    def test_solid_adjacent_cells_coalesce_after_expansion(self):
        from rivet.grid_composition import _lattice
        scene = _Scene(grid('00000/03030/00000/03040/00000'),0)
        self.assertEqual(_lattice(scene,(7,7),1),grid('0000000/0333330/0333330/0000000/0330440/0330440/0000000'))
        vertical = _Scene(grid('00000/07030/00000/07040/00000'),0)
        self.assertEqual(_lattice(vertical,(7,7),1),grid('0000000/0770330/0770330/0770000/0770440/0770440/0000000'))
        self.assertIsNone(_lattice(scene,(8,8),1))

    def test_outward_diagonals_stop_at_neighboring_ink(self):
        from rivet.grid_composition import _expand_rays
        scene = _Scene(grid('0004/0334/0334/4444'),0)
        self.assertEqual(_expand_rays(scene),[[10,0,0,0,0,0,4,4],[0,10,0,0,0,0,4,4]]+
                         [[0,0,3,3,3,3,4,4] for _ in range(4)]+[[4]*8,[4]*8])

    def test_magnify_an_anchored_right_angle_into_a_triangle(self):
        from rivet.grid_composition import _corner_triangle
        s = _Scene(grid('500/550/000'),0)
        self.assertIsNone(_corner_triangle(s,(7,7),2))
        s = _Scene(grid('5550/5000/5000/0000'),0)
        expected = grid('5555550/5000500/5005000/5050000/5500000/5000000/0000000')
        self.assertEqual(_corner_triangle(s,(7,7),2),expected)

    def test_compose_panels_after_a_change_of_axis(self):
        self.predict([('0120/1104','0200/2200/0004/0044'),('2301/0001','0203/0203/0000/0000')],
                     ['02/22/01/60'], ['0001/0011/0600/6600'])

    def test_nested_rings_follow_the_sequence_of_disjoint_2x2_blocks(self):
        self.predict([('1234/5678','3344/3124/7568/7788'), ('42/16/39/87','3399/3429/8167/8877')],
                     ['9023/8754'], ['2233/2903/5874/5544'])

    def test_extent_of_input_panel_can_differ_from_the_larger_output_area(self):
        from rivet.grid_composition import _swatches
        scene = _Scene(grid('000700070007000/001702070447055/011702270447055/000700070007000'),0)
        self.assertEqual(_swatches(scene,False),grid('5455/4455/5454/4444'))

    def test_quadrant_swatch_layout_allows_independent_padding(self):
        from rivet.grid_composition import _swatches
        scene = _Scene(grid('0107000/1107020/0007022/7777777/0447000/0447550/0007550'),0)
        self.assertEqual(_swatches(scene,None),grid('5455/4455/5454/4444'))

    def test_one_swatch_can_equal_the_background(self):
        from rivet.grid_composition import _swatches
        scene = _Scene(grid('01720744700/11722744700'),0)
        self.assertEqual(_swatches(scene,False),grid('0400/4400/0404/4444'))

    def test_periodic_diagonal_can_change_orientation_across_inputs(self):
        self.predict([('0100/0010/0001/0000', '01000000/00100000/00010000/00001000/00000100/00000010/00000001/00000000'),
                      ('004/040/400','000004/000040/000400/004000/040000/400000')],
                     ['700/070/007'],['700000/070000/007000/000700/000070/000007'])

    def test_align_disjoint_pieces_at_unique_shared_anchor(self):
        self.predict([('10000/07072/00000/07000/30000','100/072/300'),
                      ('380000/000080/000002','380/002')],
                     ['014000/000000/000040/000003'],['140/003'])

    def test_alignment_rejects_two_inks_at_same_offset(self):
        from rivet.grid_sampling import _align_markers
        self.assertIsNone(_align_markers(_Scene(grid('12032/00000'),0)))
        self.assertIsNone(_align_markers(_Scene(grid('12012/00000'),0)))

    def test_pack_elbows_by_their_corner_direction(self):
        self.predict([('02011/22010/00000/44030/04033','1144/1004/3002/3322'),
                      ('50006/55066/00000/77088/07080','8877/8007/5006/5566')],
                     ['33099/03090/00000/20006/22066'],['9933/9003/2006/2266'])

    def test_extract_rectangle_with_most_of_a_shared_color(self):
        self.predict([('123012/212034','123/212'),('222013/233021/213013','222/233/213')],
                     ['310225/220255'],['225/255'])
        from rivet.grid_sampling import _most_in_patch
        self.assertIsNone(_most_in_patch(_Scene(grid('21022/24034'),0),2))

    def test_crop_including_caps_on_matching_lines(self):
        self.predict([('40000/04004/07007/07407/04004/00000','4004/7007/7407/4004'),
                      ('010100/030300/030301/030300/010100','101/303/303/303/101')],
                     ['500050/600060/600560/500050/050000'],['50005/60006/60056/50005'])

    def test_paint_mask_using_its_detached_column_legend(self):
        self.predict([('220/020/022/000/136/136/444','134/434/436'),
                      ('1111/1101/0000/5236/5236/8888','5236/5286')],
                     ['348/348/111/000/005/555/500'],['118/348/311'])

    def test_palette_colors_the_opposite_panel_in_blocks(self):
        self.predict([('1290000/3490000/9999999/0090110/0090011/0091010/0090110','0120/0022/3040/0340'),
                      ('0000913/0000924/9999999/0110900/1001900/0011900/1100900','0130/1003/0044/2200')],
                     ['0707900/7007900/0770900/7700900/9999999/0000964/0000912'],
                     ['0604/6004/0120/1100'])

    def test_side_colors_reach_the_motif_but_leave_corners_alone(self):
        from rivet.grid_sampling import _edge_palette
        scene = _Scene(grid('011100000/200030505/200030555/200030050/044400000'),0)
        self.assertEqual(_edge_palette(scene),grid('01110/25053/22533/20403/04440'))

    def test_repeat_the_stamp_per_marker_in_a_common_cell(self):
        self.predict([('20400/22004','2020/2222'),('22000/00004','00/22')],
                     ['40004/02200/00204'],['222222/020202'])

    def test_summarize_partly_occluded_stripes_in_either_direction(self):
        self.predict([('10002/10002/15502/15502/10002','12/12'),
                      ('44444/00000/33550/00550/77777','444/333/777')],
                     ['04060/04060/55060/55060/04060'],['46/46'])

    def test_inset_mask_uses_unique_nearest_border(self):
        from rivet.grid_sampling import _edge_palette
        scene = _Scene(grid('0111110000000/2000003055555/2000003055555/2000003055555/2000003055555/2000003055555/0444440000000'),0)
        self.assertEqual(_edge_palette(scene), grid('0111110/2511153/2251533/2225333/2254533/2544453/0444440'))

    def test_variable_width_cells_share_the_same_grid_boundaries(self):
        self.predict([('11333/11033/55222/55202','31/25'),
                      ('331188/331188/224444/224444','813/442')],['11114/11114/55554/55054'],['41/45'])

    def test_cross_surrounded_by_noisy_quadrants(self):
        self.predict([('11722/13742/77777/55766/95768','172/777/576'),
                      ('326955/222958/222955/999999/666911/766951','295/999/691')],
                     ['22488/21428/44444/99433/91435'],['248/444/943'])

    def test_sort_identical_blocks_ignoring_grid_color(self):
        self.predict([('10720/00700/77777/10770/00700','20/11'),
                      ('20830/00800/88888/40830/00800/88888/30840/00800','200/440/333')],
                     ['60750/00700/77777/70750/00700'],['60/55'])

    def test_read_squares_from_recolored_grid_vertices(self):
        self.predict([('0101010/1111111/0101010/1112121/0101010/1112121/0101010','2'),
                      ('0505050/5353585/0505050/5353585/0505050/5555555/0505050','30')],
                     ['0404040/4747474/0404040/4747474/0404040/4141414/0404040'],['77/00'])

    def test_classify_edges_of_glyphs_and_draw_bands(self):
        self.predict([('3330333/3030333/3330333','44/55'),
                      ('3330333/3330303/3330333','55/44')],
                     ['2220222/2020202/2220222'],['44/44'])

    def test_order_strokes_by_topmost_row_and_pad(self):
        self.predict([('20000/02000/00200/00550','00/22/55'),
                      ('00000/00600/00600/11000','00/66/11')],
                     ['44400/00700/00700/33000'],['44/77/33'])

    def test_join_endpoints_along_the_axis_of_separation(self):
        self.predict([('0200000/2201100/0000100','0211/2201/0000'),
                      ('0000000/3300022/0300000','0000/3300/0322')],
                     ['030000/330066/000000'],['0366/3300/0000'])

    def test_join_and_recolor_endpoint_markers(self):
        self.predict([('0500000/2205100/0000100','0211/2201/0000'),
                      ('0000000/3300052/0500000','0000/3300/0322')],
                     ['050000/330056/000000'],['0366/3300/0000'])

    def test_reconstruct_and_sort_partially_occluded_templates(self):
        from rivet.grid_sampling import _restore_layers
        shape = ((0,1),(1,0),(1,2),(2,1))
        self.assertEqual(_restore_layers(_Scene(grid('01020/10102/01020'),0),shape,3),
                         grid('010/101/010/020/202/020'))
        self.assertIsNone(_restore_layers(_Scene(grid('010020/101202/010020'),0),shape,3))

    def test_reject_contradictory_examples_and_invalid_expansions(self):
        data = problem([('12/34','0120/1122/3344/0340'), ('12/34','0120/1122/3344/0341')], ['24/56'])
        result = search(data, timeout_ms=1200)
        self.assertEqual(result['status'],'none')
        from rivet.grid_composition import _rings, _continue_diagonal, _extend_edges
        self.assertIsNone(_rings(_Scene([[1]*8 for _ in range(8)],0)))
        self.assertIsNone(_continue_diagonal(_Scene(grid('3030/0303/3030/0303'),0),2,None))
        self.assertIsNone(_extend_edges(_Scene([[2]*29],0)))

    def test_unbounded_spiral_only_paints_inside_the_output(self):
        from rivet.grid_composition import _spiral
        self.assertEqual(_spiral(_Scene(grid('000/020/000'),0),5),grid('20222/20202/20202/20002/22222'))
        self.assertIsNone(_spiral(_Scene(grid('300/010/000'),0),7))

    def test_ray_pair_and_alternating_diagonal_reflections(self):
        self.predict([('030', '030/303/000'),('00700','00700/07070/70007/06000/00600')],
                     ['0005000'],['0005000/0050500/0500050/5060005/0006000/6000600/0600060'])

    def test_select_diagonal_corners_using_unique_marker(self):
        self.predict([('640/440/000','444400000/444400000/444400000/444400000/000044440/000044440/000044440/000044440/000000000'),
                      ('000/055/052','000000000/055550000/055550000/055550000/055550000/000005555/000005555/000005555/000005555')],
                     ['033/023/000'],['000003333/000003333/000003333/000003333/033330000/033330000/033330000/033330000/000000000'])

    def test_shelf_expansion_orders_three_distinct_ink_counts(self):
        self.predict([('122/222/233','122132/222132/233132/111332/333322/222221'),
                      ('225/244/222','225542/244542/222542/555442/444422/222225')],
                     ['688/999/999'],['688689/999689/999689/666889/888899/999996'])

    def test_discrepant_pixels_show_the_source_panel(self):
        self.predict([('0205020/3705300/0005002','020/340/001'),('850/050/058','4/0/1')],
                     ['3045340/0005006'],['314/001'])

    def test_content_header_is_repeated_in_a_new_ink(self):
        self.predict([('07070/30000/00000/30000','07070/30000/05050'),
                      ('2282/9222/2222/9222','2282/9222/2252')],
                     ['13333/63333/33333/63333'],['13333/63333/53333'])

    def test_header_allows_irregular_intervals_but_no_detached_marks(self):
        from rivet.grid_sampling import _header
        self.assertEqual(_header(_Scene(grid('1002/0000/3000/3000'),0)),
                         [[1,0,0,2],[0,0,0,0],[10,0,0,10]])
        self.assertIsNone(_header(_Scene(grid('1002/0000/0030/3000'),0)))

    def test_recreate_a_self_product_from_a_coarse_crop(self):
        self.predict([('000000/011000/011000/000110/000110','1000/0100/0010/0001'),
                      ('000077/000077/007777/007777','0007/0077/0707/7777')],
                     ['333300/333300/330000/330000/000000'],['3333/3030/3300/3000'])

    def test_nested_rectangles_stack_with_densest_rectangle_as_backing(self):
        self.predict([('222200/223300/223300/003300/000001','1322/3322/3322'),
                      ('700000/000000/011100/011144/000000','741/111')],
                     ['000001/022220/022220/000000/003330'],['1332/2222'])

    def test_reflect_clipped_corners_before_centering(self):
        from rivet.grid_sampling import _center_rings
        scene = _Scene(grid('000000044/000000040/000000000/022200040/020200044/022200000'),0)
        self.assertEqual(_center_rings(scene),grid('44044/42224/02020/42224/44044'))

    def test_infer_one_doubly_clipped_ring_from_the_available_sides(self):
        from rivet.grid_sampling import _clipped_rings
        scene = _Scene(grid('2220000/2020000/2220000/0000000/0000440/0000400/0000000'),0)
        self.assertEqual(_clipped_rings(scene),grid('44044/42224/02020/42224/44044'))
        hidden = _Scene(grid('222000/202000/222000/000000/000044/000040'),0)
        self.assertIsNone(_clipped_rings(hidden))

    def test_segment_order_requires_evidence_at_a_visible_crossing(self):
        from rivet.grid_sampling import _segment_layers
        scene = _Scene(grid('00000/00200/03330/00200/00000'),0)
        self.assertEqual(_segment_layers(scene),[[2,3]])
        self.assertIsNone(_segment_layers(_Scene(grid('00200/00200/00000/03330/00000'),0)))

    def test_crosshairs_inside_the_largest_uniform_boundary(self):
        from rivet.grid_sampling import _crosshairs
        scene = _Scene(grid('1120563/5788888/1188388/9288888/5788888/9310301'),0)
        self.assertEqual(_crosshairs(scene),grid('88388/33333/88388/88388'))

    def test_select_patch_by_number_of_complete_crosses(self):
        from rivet.grid_sampling import _cross_count
        scene = _Scene(grid('111011211/122012221/111011211'),0)
        self.assertEqual(_cross_count(scene,2),grid('11211/12221/11211'))

    def test_orient_a_panel_by_distant_matching_landmarks(self):
        self.predict([('2113/1111/5111/0000/5020/0000/0000/0030','512/111/111/113'),
                      ('21100/11100/31500/00000/50300/00000/00200','513/111/112')],
                     ['74100/11100/51100/00000/70500/40000/00000'],['715/411/111'])

    def test_translate_a_panel_analogy_to_a_new_palette(self):
        self.predict([('11202110557/11101110555','755/555'),
                      ('22033022/12043011','33/44')],
                     ['11107770112/22208880122'],['778/788'])

    def test_crop_and_project_marks_to_the_matching_outer_bar(self):
        from rivet.grid_sampling import _bar_region
        scene = _Scene(grid('001000300/221222322/001000300/001020300/001000300/441444344/001000300'),0)
        self.assertEqual(_bar_region(scene),grid('12223/10203/10203/10003/14443'))

    def test_extrapolate_equal_steps_between_bordered_panels(self):
        self.predict([('7777777/7117117/7317117/7117317/7117117/7777777',
                       '7777/7117/7117/7117/7317/7777'),
                      ('5555555/5225225/5225225/5225825/5825225/5555555','5555/5225/5825/5225/5225/5555')],
                     ['8888888/8118118/8118118/8198118/8118198/8118118/8888888'],['8888/8118/8118/8118/8118/8198/8888'])

    def test_next_stage_extends_repeated_run_lengths(self):
        self.predict([('1000/0022/1100/0222/0000/0000','1110/2222'),
                      ('40000/55500/44000/55550/00000/00000','44400/55555')],
                     ['222000/003333/222200/033333/000000/000000'],['222220/333333'])

    def test_run_translation_can_start_at_the_top_edge(self):
        from rivet.grid_sampling import _advance
        s = _Scene(grid('10/00/00/00/10/00/00/00/00'),0)
        self.assertEqual(_advance(s,False,False),grid('00/00/10'))
        self.assertEqual(_advance(_Scene(_transpose(s.g),0),True,False),grid('001/000'))
        self.assertEqual(_advance(_Scene(_transpose(s.g),0),None,False),grid('001/000'))
        self.assertIsNone(_advance(_Scene(grid('10/00/00/00/10/00/10/00/00'),0),False,False))

    def test_match_stamps_to_detached_marker_clusters(self):
        self.predict([('0000044444/0111044444/0121044244/0000044444','44444/41114/41214/44444'),
                      ('55555/55355/55555/55555/88888/88888/82228/82328',
                       '52225/52325/55555/55555')],
                     ['1110044444/1610044444/0000044464/0000044444'],['44444/44111/44161/44444'])

    def test_template_uses_only_compatible_scaled_landmarks(self):
        from rivet.grid_sampling import _insert_scaled
        scene = _Scene(grid('400004/011000/011000/000220/000220/400004/000000/013000/032000'),0)
        self.assertEqual(_insert_scaled(scene),grid('400004/011330/011330/033220/033220/400004'))

    def test_register_a_single_scale_landmark_and_reject_ambiguity(self):
        from rivet.grid_sampling import _insert_scaled
        scene = _Scene(grid('40004/01000/00000/00000/40004/00000/01200/03300'),0)
        self.assertEqual(_insert_scaled(scene),grid('40004/01200/03300/00000/40004'))
        ambiguous = _Scene(grid('40004/00100/00000/00000/40004/00000/01100/02300'),0)
        self.assertIsNone(_insert_scaled(ambiguous))

    def test_landmark_can_touch_the_edge_between_corners(self):
        from rivet.grid_sampling import _insert_scaled
        scene = _Scene(grid('40104/00000/00000/40004/00000/01200/03300'),0)
        self.assertEqual(_insert_scaled(scene),grid('40124/00330/00000/40004'))

    def test_reuse_stamp_and_discard_templates_without_matching_points(self):
        from rivet.grid_sampling import _match_parts
        src = grid('12100131/11100111/00000000/00000000/00000000')
        dest = grid('02000200/00000000/00000000/00000000/00000000')
        self.assertEqual(_match_parts([src,dest]),grid('12101210/11101110/00000000/00000000/00000000'))
        src = grid('12100121/11100000/00000000/00000000/00000000')
        self.assertIsNone(_match_parts([src,dest]))

    def test_read_control_symbols_as_successive_steps(self):
        self.predict([('02020/22022','00300/02200/02200/00200/00200'),
                      ('303/303','00300/00300/00300/00300/00300')],
                     ['5005/5505'],['00300/00550/00050/00050/00050'])

    def test_vertical_control_symbol_occupies_two_rows(self):
        from rivet.grid_composition import _step_sequence
        s = _Scene(grid('6060/6066'),0)
        self.assertEqual(_step_sequence(s,(5,5)),[[0,0,10,0,0]]+grid('00600/00600/00660/00060'))
        self.assertIsNone(_step_sequence(s,(3,5)))

    def test_pack_square_areas_in_ascending_order(self):
        self.predict([('201/200/220','0022/1022'),('50505/05003','0055/3055')],
                     ['0003/4400/4004'],['0044/3044'])

    def test_equal_sized_bars_have_no_order(self):
        from rivet.grid_composition import _square_bars
        self.assertIsNone(_square_bars(_Scene(grid('110022/110022'),0)))

    def test_compass_layout_allows_neighboring_tiles_to_touch(self):
        from rivet.grid_sampling import _compass_tiles
        tiles = ['155/555/555','525/555/555','553/555/555',
                 '555/455/555','555/555/555','555/556/555',
                 '555/555/755','555/555/585','555/555/559']
        def arrange(order):
            return [sum((grid(tiles[k])[row] for k in order[i:i+3]),[])
                    for i in range(0,9,3) for row in range(3)]
        self.assertEqual(_compass_tiles(_Scene(arrange([1,4,7,2,3,0,8,6,5]),0)),arrange(list(range(9))))
        self.assertIsNone(_compass_tiles(_Scene(arrange([1,4,7,2,3,0,8,6,8]),0)))

    def test_assemble_rotated_negative_space_tiles(self):
        from rivet.grid_sampling import _hole_tiles
        s = _Scene(grid('55555/50555/50055/55555/00000/55000/53000'),0)
        self.assertEqual(_hole_tiles(s),grid('55555/55355/55555/55555'))

    def test_interchangeable_pieces_count_as_one_packing(self):
        from rivet.grid_sampling import _unique_packing
        options = [[(1,[(0,2)]),(2,[(1,2)])]]*2
        self.assertEqual(_unique_packing(options,1,2,7),[[2,2]])
        self.assertIsNone(_unique_packing(options[:1],1,2,7))
        self.assertIsNone(_unique_packing(options*2,1,2,7))

    def test_packing_uses_fewest_rotations_and_rejects_tied_grids(self):
        from rivet.grid_sampling import _unique_packing
        options = [[(1,[(0,4)],1),(2,[(1,4)],1),(4,[(2,4)],0)]]
        self.assertEqual(_unique_packing(options,1,3,6),[[6,6,4]])
        options[0].append((1,[(0,4)],0))
        self.assertIsNone(_unique_packing(options,1,3,6))

    def test_rotate_bars_but_preserve_other_shapes_during_packing(self):
        from rivet.grid_sampling import _pack_fragments
        s = _Scene(grid('0600003/6666003/0600000/0003300/8800000'),0)
        self.assertEqual(_pack_fragments(s,(3,4),8,True),grid('8633/6666/8633'))
        self.assertEqual(_pack_fragments(s,(2,3),8,True),grid('8633/6666/8633'))
        self.assertIsNone(_pack_fragments(s,(1,6),8,True))
        self.assertIsNone(_pack_fragments(s,(3,4),8,False))

    def test_unique_framed_pattern_among_distractors(self):
        from rivet.grid_sampling import _odd_frame
        a,b = grid('4444/4644/4444/4444'),grid('4444/4444/4464/4444')
        scene = _Scene([x+[0]+y+[0]+x for x,y in zip(a,b)],0)
        self.assertEqual(_odd_frame(scene),b)

    def test_marked_axes_use_intersection_color_from_key(self):
        from rivet.grid_sampling import _border_key
        s = _Scene(grid('010800400/232800000/010840004/888800000/888800400'),0)
        self.assertEqual(_border_key(s),grid('00100/00100/22322/00100/00100'))

    def test_restore_largest_blocked_periodic_region(self):
        from rivet.grid_sampling import _period_crop
        s = _Scene(grid('12121212/34343434/12999212/34999434/12999288/34343488'),0)
        self.assertEqual(_period_crop(s),grid('121/343/121'))

    def test_rectangles_show_both_orientations(self):
        from rivet.grid_composition import _double_bars
        s = _Scene(grid('2202/0002/0002'),0)
        self.assertEqual(_double_bars(s,5),grid('220222/000000/002000/202000/202000'))
        self.assertIsNone(_double_bars(s,2))

    def test_cycle_shapes_without_moving_column_colors(self):
        from rivet.grid_sampling import _cycle_glyphs
        s = _Scene(grid('00000/11022/01020/00000/11002/10022/00000'),0)
        self.assertEqual(_cycle_glyphs(s,2),grid('01022/11020'))

    def test_congruence_table_includes_mirrors_and_disjoint_shapes(self):
        from rivet.grid_sampling import _shape_table
        s = _Scene(grid('11002203/10000202/00000001/33300000'),0)
        g = _shape_table(s)
        self.assertEqual([g[0][i] for i in (3,6,9)],[3,2,1])
        self.assertEqual(g,_transpose(g))
        self.assertEqual([g[6][i] for i in (3,6,9)],[10,0,11])
        self.assertIsNone(_shape_table(_Scene(grid('11002/01002'),0)))

    def test_broken_ladder_stops_ascension(self):
        from rivet.grid_sampling import _ladder_chart
        s = _Scene(grid('11111/10100/00000/22222/20200/22200/20204/55555'),0)
        self.assertEqual(_ladder_chart(s,4),grid('0050/2054'))

    def test_count_two_orientations_of_a_tee(self):
        self.predict([('0100111/1110010','300700/000000/000000'),
                      ('0200020/2220222','300000/000000/300000')],
                     ['4440444/0400040'],['000700/000000/000700'])

    def test_object_chart_learns_column_colors_with_missing_categories(self):
        self.predict([('10002/01000/00002','002/102'),('00030/20000/00003','030/032')],
                     ['00301/00000/20100'],['100/132'])

    def test_make_equal_quarters_from_ink_area(self):
        from rivet.grid_sampling import _corner_quartet
        self.assertEqual(_corner_quartet(_Scene(grid('11011/00000/11110'),0),2),
                         grid('00000/11011/00000/00000/11011'))
        self.assertIsNone(_corner_quartet(_Scene(grid('10011/00000/11110'),0),2))

    def test_missing_junctions_select_the_extent(self):
        from rivet.grid_sampling import _missing_junctions
        g = [[int(i%3==1 or j%3==1) for j in range(11)] for i in range(11)]
        for i in (1,7):
            for j in (4,10):
                g[i][j] = 0
        self.assertEqual(_missing_junctions(_Scene(g,0)),[row[4:11] for row in g[1:8]])
        g[1][4] = 1
        self.assertIsNone(_missing_junctions(_Scene(g,0)))

    def test_discard_noise_and_join_equal_tiles(self):
        from rivet.grid_sampling import _compact_panels
        s = _Scene(grid('22322/24342/30303/22322/22342'),0)
        self.assertEqual(_compact_panels(s),grid('2222/2442/2222/2242'))

    def test_repaint_mask_from_the_solid_tile_and_its_left_label(self):
        from rivet.grid_sampling import _frame_lookup
        s = _Scene(grid('888888/511118/512818/518218/511118/888888/711118/714418/714418/711118/888888'),0)
        self.assertEqual(_frame_lookup(s),grid('7777/7487/7847/7777'))

    def test_dictionary_masks_in_labeled_rectangles(self):
        from rivet.grid_sampling import _coded_tiles
        s = _Scene(grid('2000400/0110010/0100011/0000000/5505500/5405200'),0)
        self.assertEqual(_coded_tiles(s),grid('40022/44020'))

    def test_dictionary_mask_may_start_with_a_blank_corner(self):
        from rivet.grid_sampling import _coded_tiles
        s = _Scene(grid('2000400/0010010/0100001/0000000/5505500/5405200'),0)
        self.assertEqual(_coded_tiles(s),grid('40002/04020'))
        bad = _Scene(grid('2000400/0010010/0100001/0000000/5505500/5405700'),0)
        self.assertIsNone(_coded_tiles(bad))

    def test_object_counts_reject_background_palette_collision(self):
        from rivet.grid_sampling import _object_histogram
        self.assertIsNone(_object_histogram(_Scene(grid('100/200'),0),(1,0,2)))

    def test_compact_rings_according_to_the_guide_edge(self):
        from rivet.grid_sampling import _settle_rings
        s = _Scene(grid('1111111/0000000/2220000/2020000/2220000/0000000/4440333/4040303/4440333'),0)
        self.assertEqual(_settle_rings(s),grid('02/43'))
        self.assertEqual(_settle_rings(_Scene(_transpose(s.g[::-1]),0)),grid('40/32'))

    def test_match_bracket_and_content_colors(self):
        from rivet.grid_sampling import _matching_corners
        s = _Scene(grid('220022/200002/002200/002000/200002/220022'),0)
        self.assertEqual(_matching_corners(s),grid('22/20'))

    def test_follow_checker_path_and_ignore_another_branch(self):
        from rivet.grid_sampling import _dotted_path
        s = _Scene(grid('121000333/212404353/121000333/000000000/000006000/000000000/000077700/000078700/000077700'),0)
        self.assertEqual(_dotted_path(s),grid('333/353/333'))

    def test_use_a_direction_symbol_to_place_an_adjacent_shape(self):
        self.predict([('11022033/10002030/00000000/55555555/01100000/01000000/00000000/00000000',
                       '01100000/01000000/03300000/03000000'),
                      ('44002066/04022006/00000000/55555555/00000000/00000000/00440000/00040000',
                       '00660000/00060000/00440000/00040000')],
                     ['77055080/07005088/00000000/33333333/00077000/00007000/00000000/00000000'],
                     ['00077000/00007000/00080000/00088000'])

    def test_lookup_marker_blocks_and_clip_at_edges(self):
        self.predict([('1110222/1110222/1110222/0000000/0500060/0000000/7777777/0500000/0000000/0000060',
                       '1110000/1110222/0000222'),
                      ('4440333/4440333/4440333/0000000/0200080/0000000/7777777/0000000/0020000/0000000',
                       '0444000/0444000/0444000')],
                     ['9990111/9990111/9990111/0000000/0600040/0000000/7777777/0000004/0000000/6000000'],
                     ['0000011/9900011/9900000'])
