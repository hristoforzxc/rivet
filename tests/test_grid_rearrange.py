"""Synthetic examples of transformations that erase and add cells."""
from copy import deepcopy
import unittest

from rivet import grid_rearrange as rr
from rivet import grid_rearrange_motion as motion
from rivet import grid_rearrange_frames as frames
from rivet.grid_search import _Scene, search
from test_grid_search import grid, problem


class RearrangementTests(unittest.TestCase):
    def check(self, fn, src, expected, *args, bg=0, marks=None):
        scene = _Scene(grid(src),bg)
        result = fn(scene,*args)
        self.assertEqual(scene.g,grid(src))
        if marks is not None and result is not None:
            result = [[marks.get(v,v) for v in row] for row in result]
        self.assertEqual(result,grid(expected) if expected else None)

    def predict(self, examples, src, target):
        data = problem(examples,[src])
        before = deepcopy(data)
        result = search(data,timeout_ms=1200)
        self.assertEqual(data,before)
        self.assertIn(result['status'],('unique','ambiguous'),result)
        self.assertEqual(result['candidates'][0]['predictions'],[grid(target)],result)

    def test_intersecting_sweeps_preserve_all_landings(self):
        self.check(motion._sweep,'02200/32230/03300/23333/00000',
                   '00000/30030/00000/02202/02200',2,0)
        self.check(motion._sweep,'220/330/000',None,2,0)

    def test_compaction_counts_both_sides_of_each_marker(self):
        self.check(motion._compact_rows,'02504/40010/20503','08880/00000/08880',5,marks={10:8})
        self.check(motion._compact_rows,'05500',None,5)

    def test_corridor_cannot_turn_while_crossing_a_marker(self):
        self.check(motion._corridor,'10100/10111/14000/11111','18100/18111/14000/11111',marks={10:8})
        self.check(motion._corridor,'101/141/101','181/181/181',marks={10:8})
        self.check(motion._corridor,'101/000/101',None)

    def test_corner_rotation_uses_the_gap_in_the_bracket(self):
        self.check(motion._rotate_to_corner,'00000/04000/00120/40310/00000/40400',
                   '00000/00000/00210/00130/04000/00000',4)
        self.check(motion._rotate_to_corner,'00000/04000/00120/40310/00000/40000',None,4)

    def test_an_object_moves_with_its_lower_corner_on_the_hook(self):
        self.check(motion._transfer_to_hook,'00000/00000/00000/33333/10002/10202/00020',
                   '00102/00102/00020/33333/00000/00000/00000')
        self.check(motion._transfer_to_hook,'00000/00000/00000/33333/10002/10202/00002',None)

    def test_detached_noise_is_counted_away_from_the_indicated_corner(self):
        self.check(motion._noise_triangle,'00000001/00040000/00400000/04040000/00004000/10000000/00000005',
                   '00000000/00040000/00400000/04040000/00004000/00000001/00000011')
        self.check(motion._noise_triangle,'500005/000000/000200/001020/000002/010000',None)

    def test_occlusion_uses_the_visible_overlap_order(self):
        self.check(frames._repair_occlusion,'11100/11222/11822/18882/11822/11100',
                   '11100/11222/11222/11222/11222/11100',8)
        self.check(frames._repair_occlusion,'11100/11222/11822/18882/11022/11100',None,8)

    def test_stretching_a_frame_moves_only_its_outer_edges(self):
        self.check(frames._stretch_frame,'00000000/00222000/00202003/00222000/00000000/00000300',
                   '00000000/00222220/00200023/00200020/00222220/00000300',2)
        self.check(frames._stretch_frame,'0000000/0022200/3020203/0022200/0000000/0003000',
                   '0000000/0222220/3200023/0200020/0222220/0003000',2)
        self.check(frames._stretch_frame,'00003/02220/02020/02220',None,2)

    def test_a_hidden_tile_column_can_be_recovered_from_the_motif(self):
        self.check(frames._self_tiling,'33000/33000/33000/33010/33011',
                   '90000/11000/00000/10010/91019',marks={10:9})
        self.check(frames._self_tiling,'33000/33000/33000/33011/33001',None)

    def test_a_matching_copy_can_have_a_frame_at_the_canvas_boundary(self):
        self.check(frames._matching_patch,'1240000/3040000/4440000/0000000/0000120/0000300/0000000',
                   '1240000/3040000/4440000/0004444/0004124/0004304/0004444')
        self.check(frames._matching_patch,'1240000/3040000/4440000/0000000/0000120/0000200/0000000',None)

    def test_moving_stacks_complete_short_caps_but_keep_stem_lengths(self):
        self.check(motion._align_columns,'00000/10101/20202/03000/03000/04030/04040',
                   '03030/13131/24242/04090/09090/09090/09090',marks={10:9})
        self.check(motion._align_columns,'00000/10101/20202/03000/00000/04030/04040',None)

    def test_reeling_requires_a_bead_in_contact_with_the_line(self):
        self.check(motion._reel,'10000/22220/10030','10000/23000/10000',2)
        self.check(motion._reel,'10000/22200/10030',None,2)

    def test_fork_contents_move_without_flipping(self):
        self.check(motion._fold_forks,'1110000/2011111/1110000/2000000',
                   '0000111/0000201/0000111/2000000',1)
        self.check(motion._fold_forks,'1110000/2011011/1110000/2000000',None,1)

    def test_adjacent_strips_fill_whole_layers_inside_the_well(self):
        self.check(frames._edge_reservoirs,'33222233/11222211/11111111',
                   '11333311/11222211/11111111',3,2,1)
        self.check(frames._edge_reservoirs,'33222231/11222211/11111111',None,3,2,1)

    def test_an_l_shape_transfers_protrusions_and_dents_to_the_far_edge(self):
        self.check(frames._balance_edges,
                   '000001000/011111110/001111110/011111110/011100000/011100000/011100000/000000000',
                   '000001000/011111110/001111111/011110110/011100000/011100000/011100000/000000000')
        self.check(frames._balance_edges,'00000/01010/00100/01010/00000',None)

    def test_palette_changes_do_not_fix_the_canvas_or_marker_to_zero(self):
        self.predict([('888/888/888','444/999/999'),('667/666/666','499/949/994'),
                      ('855/885/866','994/949/499')],
                     '3336/3333/8333/3333','9994/9949/9499/4999')
        self.predict([('8898/9998','3344/3344'),('9888/9899','4433/4433')],
                     '988898/989998','443344/443344')
        self.check(rr._paired_codes,'2772/0770/7447','2772/0330/7447',0,marks={17:3})
        self.check(rr._tally_rows,'16666/66666/36666/22222/21212/24222/22332',
                   '11666/66666/36666/22222/21212/22222/22332')
        self.check(rr._band_holes,'11633/11133/11163','66633/11133/11166',6)
        self.check(frames._edge_reservoirs,'999999/912311/911111/999999',
                   '999999/913111/911111/999999',3,2,1)

    def test_inconsistent_holes_headers_or_borders_must_be_rejected(self):
        self.check(rr._band_holes,'116/231/123',None,6)
        self.check(rr._tally_rows,'16646/66666/36666/22222/21212/24222/22332',None)
        self.check(frames._edge_reservoirs,'999999/912311/911111/998999',None,3,2,1)
        self.check(rr._paired_codes,'2772/0773/7447',None,0)

    def test_forks_can_have_independent_width_depth_and_orientation(self):
        src = '111100000/200100000/020111111/000100000/111100000'
        dst = '000001111/000002001/000000201/000000001/000001111'
        self.check(motion._fold_forks,src,dst,1)
        def transpose(text):
            return '/'.join(''.join(row) for row in zip(*text.split('/')))
        self.check(motion._fold_forks,transpose(src),transpose(dst),1)
        self.check(motion._fold_forks,src.replace('020111111','020101111'),None,1)

    def test_symmetric_cross_may_have_longer_arms(self):
        self.check(frames._repair_occlusion,'1111111/1118111/1118111/1888881/1118111/1118111/1111111',
                   '/'.join(['1111111']*7),8)
        self.check(frames._repair_occlusion,'1111111/1118111/1118111/1888881/1118111/1111111/1111111',None,8)

    def test_long_hook_wings_still_place_the_load_on_the_left_tip(self):
        blank = '0000000/'*5
        self.check(motion._transfer_to_hook,blank+'3333333/1000002/1020002/0002020/0000200/0000000',
                   '0010002/0010002/0002020/0000200/0000000/3333333/'+blank[:-1])
        self.check(motion._transfer_to_hook,blank+'3333333/1000002/1020002/0000020/0000200/0000000',None)

    def test_a_wide_bracket_selects_its_midpoint(self):
        self.check(motion._rotate_to_corner,'000000/004000/400120/000310/000000/000000/400040',
                   '000000/000000/000210/000130/004000/000000/000000',4)
        self.check(motion._rotate_to_corner,'000000/004000/400120/000310/000000/000000/400400',None,4)

    def test_recurring_glyphs_scale_beyond_small_tiles(self):
        n = 7
        def pair(bits):
            src = '/'.join(''.join('1' if i==j==k else '0' for k in bits for j in range(n))
                           for i in range(n))
            dst = '/'.join([''.join(('3' if k==0 else '4')*n for k in bits)]*n)
            return src,dst
        self.predict([pair((0,n-1)),pair((n-1,0))],*pair((0,0)))

    def test_number_of_colors_selects_the_stroke(self):
        self.predict([('222/222/222','777/000/000'),('443/444/444','700/070/007'),
                      ('522/224/225','007/070/700')], '991/393/931','007/070/700')
        self.check(rr._color_count_stroke,'234/234/551',None)

    def test_t_stem_starts_only_after_the_top_row(self):
        self.predict([('000/030/330','999/000/000'),('333/000/300','999/090/000')],
                     '707/070/707','999/090/090')
        self.check(rr._tally_t,'110/111/111',None)

    def test_recurring_rectangular_glyphs_learn_their_own_palette(self):
        self.predict([('1101/0001','3344/3344'),('0111/0100','4433/4433')],
                     '0101/0101','4444/4444')
        self.check(rr._label_glyphs,'0101/1001',None,2,{((1,1),):10})

    def test_crossing_is_preserved_under_the_rim(self):
        self.check(rr._crossing,'00100/22222/00100','04440/24242/04440',marks={10:4})
        self.check(rr._crossing,'01100/22222/00100',None)

    def test_inset_corner_respects_the_shorter_axis(self):
        self.check(rr._inset_elbow,'33333/31111/31111/31111','91111/19333/13199/13919',marks={10:9})
        self.check(rr._inset_elbow,'333/312/311',None)

    def test_reflected_contour_is_excluded_from_the_new_interior(self):
        self.check(rr._mirrored_interior,'111000/100000/010000/000000','000000/011110/001100/000000',False)
        self.check(rr._mirrored_interior,'101000/100000',None,False)

    def test_vertical_stroke_is_occluded_by_each_horizontal_stroke(self):
        self.check(rr._extend_strokes,'02000/02000/00033/44000','02000/02000/33333/44444')
        self.check(rr._extend_strokes,'02200/02000/00033',None)

    def test_pair_substitution_leaves_other_cells_intact(self):
        self.check(rr._paired_codes,'2002/3003/0440','2002/3223/0440',3,marks={10:2})
        self.check(rr._paired_codes,'2002/3000/0440',None,3)

    def test_empty_corner_contributes_no_ink(self):
        self.check(rr._clockwise_corners,'11002/00002/00000/00000/00003',
                   '11011/00002/00000/00002/30002')
        self.check(rr._clockwise_corners,'222/200/200',None)

    def test_overlapping_marker_squares_are_clipped_at_the_frame(self):
        self.check(rr._pips,'10000/00100/00000','22220/22220/02220','square',marks={10:2})

    def test_intersecting_rays_keep_their_pips_at_source_cells(self):
        self.check(rr._pips,'000/070/000','373/727/373','rays',marks={10:3,11:2})
        self.check(rr._pips,'000/070/060',None,'rays')

    def test_rare_color_must_be_unique(self):
        self.check(rr._pips,'440/060/004','777/767/777','rare',marks={10:7})
        self.check(rr._pips,'440/060/054',None,'rare')

    def test_center_chooses_just_one_quadrant(self):
        self.check(rr._quadrant_beacon,'006/060/330','006/060/000')
        self.check(rr._quadrant_beacon,'006/060/600',None)

    def test_distance_is_measured_from_the_nearest_body_cell(self):
        self.check(rr._nearest_dot,'00200/00000/01100/00040','00000/00000/04400/00000')
        self.check(rr._nearest_dot,'00200/00000/01100/00000/00400',None)

    def test_nearest_dot_enters_the_block_others_stop_at_surface(self):
        self.check(rr._magnet,'00300/00000/01100/01100/00000/00000/03000',
                   '00000/00000/06300/06600/03000/00000/00000',marks={10:6})
        self.check(rr._magnet,'30000/00000/01100/01100',None)

    def test_equal_panel_counts_keep_every_winner(self):
        self.check(rr._densest,'20720/20702/77777/00700/02700',
                   '22722/22722/77777/00700/00700')
        self.check(rr._densest,'20720/20702/77777/00700',None)

    def test_cell_location_indexes_the_destination_panel(self):
        self.check(rr._move_panel,'50700/00730/77777/00709/60720',
                   '00709/00720/77777/00700/00700',9)
        self.check(rr._move_panel,'50700/00730/77777/00709/60729',None,9)

    def test_legend_paints_runs_of_equal_columns(self):
        self.check(rr._column_bands,'20301100/20301111/20300011','00002200/00002233/00000033')
        self.check(rr._column_bands,'20301100/20301100/20300000',None)

    def test_exterior_takes_the_innermost_color(self):
        self.check(rr._outer_shell,'00000/01110/01210/01110/00000',
                   '02220/20002/20002/20002/02220')
        self.check(rr._outer_shell,'00000/01110/01220/01110/00000',None)

    def test_holes_stop_at_the_band_boundary(self):
        self.check(rr._band_holes,'11033/11133/11103','00033/11133/11100')
        self.check(rr._band_holes,'1111/1011/3330/3333','1011/1011/3330/3330')

    def test_unlisted_pieces_disappear_before_charting(self):
        self.check(rr._tally_rows,'10000/00000/30000/22222/21212/24222/22332',
                   '11000/00000/30000/22222/21212/22222/22332')

    def test_glyph_shape_chooses_the_paint_of_a_detached_object(self):
        self.predict([('03330/03330/00000/01100/01000','05550/05550/00000/00000/00000'),
                      ('33000/33000/00000/01000/01100','77000/77000/00000/00000/00000'),
                      ('00330/00330/00000/00110/00100','00550/00550/00000/00000/00000')],
                     '33033/33033/00000/00100/00110','77077/77077/00000/00000/00000')

    def test_legend_can_overlap_the_site_of_a_missing_copy(self):
        self.check(rr._stack_legend,'12300/00000/00220/00200/00330/00300',
                   '00110/00100/00220/00200/00330/00300')
        self.check(rr._stack_legend,'12300/00000/00220/00200/00330/00030',None)

