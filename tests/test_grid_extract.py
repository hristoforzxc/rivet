"""Synthetic examples for extraction, aggregation and ambiguity rejection."""
from copy import deepcopy
import unittest

from rivet import grid_extract as extract
from rivet.grid_search import _Scene, _transpose, search
from test_grid_search import grid, problem


class ExtractionTests(unittest.TestCase):
    def predict(self, examples, queries, expected):
        data = problem(examples, queries)
        original = deepcopy(data)
        result = search(data, timeout_ms=1200)
        self.assertEqual(data,original)
        self.assertIn(result['status'], ('unique','ambiguous'), result)
        self.assertIn([grid(g) for g in expected], [c['predictions'] for c in result['candidates']], result)

    def test_trim_then_stretch_keeps_unseen_color(self):
        self.predict([('00000/02000/02200/00000/00000','2200/2200/2222/2222'),
                      ('000000/034000/000000','3344/3344')],
                     ['04000/06000/00000/00000','00000/01000/00000'], ['44/44/66/66','11/11'])

    def test_trim_then_tile(self):
        self.predict([('00000/02000/02200/00000','2020/2222'),
                      ('000000/034000/000000','3434')],
                     ['04000/06000/00000/00000'],['44/66'])

    def test_interval_markers_can_shift_between_rows(self):
        self.predict([('002319/021890/000000','31/18'), ('2224509/0267790','450/677')],
                     ['0234569/2148390/0000000'],['3456/1483'])

    def test_repeated_marker_runs_are_stripped_as_a_whole(self):
        scene = _Scene(grid('7712377/0075437/0000000'),0)
        self.assertEqual(extract._between(scene,7,7),grid('123/543'))
        for g in ('072307/007207', '171717', '777777'):
            self.assertIsNone(extract._between(_Scene(grid(g),0),7,7))

    def test_concentric_layers_with_an_even_or_odd_side(self):
        self.predict([('20203330/20200000/20200000/20200000','2222/2332/2332/2222'),
                      ('007770/010000/000000','777/717/777')],
                     ['888880/000003/022200/000000'], ['88888/82228/82328/82228/88888'])

    def test_trimmed_palettes_are_swapped_relationally(self):
        self.predict([('0000/0120/0110/0000','21/22'),('00000/05530/00000','335')],
                     ['0000/0880/0980/0000'], ['99/89'])

    def test_place_motif_in_a_larger_frame(self):
        g = _Scene(grid('777777000/700007033/700007030/700007000/700007000/777777000'),0)
        self.assertEqual(extract._framed(g),grid('777777/733337/733337/733007/733007/777777'))
        self.assertIsNone(extract._framed(_Scene(grid('77777033/70007030/70007000/77777000'),0)))

    def test_broken_outline_selects_a_single_object_even_if_color_repeats(self):
        g = grid('220777777/220700000/000700220/000700220/000000000')
        for view in (g, g[::-1], _transpose(g)):
            self.assertEqual(extract._broken_frame(_Scene(view, 0)), grid('22/22'))
        extra = grid('220777777/220700003/000700220/000700220/000000000')
        self.assertIsNone(extract._broken_frame(_Scene(extra, 0)))
        self.assertIsNone(extract._broken_frame(_Scene(grid('70007/00200/70007'), 0)))

    def test_each_tile_is_trimmed_before_joining(self):
        s = _Scene(grid('200733/000700/777777/000700/040755'), 0)
        self.assertEqual(extract._trim_panels(s), grid('233/455'))
        bad = _Scene(grid('200733/000700/777777/000700/040705'), 0)
        self.assertIsNone(extract._trim_panels(bad))

    def test_independent_header_marks_shift_the_body(self):
        s = _Scene(grid('90020/01234/25678/09876'), 0)
        self.assertEqual(extract._header_shift(s), grid('7698/3412/7856'))
        self.assertIsNone(extract._header_shift(_Scene(grid('90220/01234/25678/09876'),0)))

    def test_header_mask_ends_the_first_period(self):
        s = _Scene(grid('7272/8222/2222/2222/8222/2222'), 2)
        self.assertEqual(extract._header_band(s), grid('7272/8222/2222')+[[10,2,10,2]])
        self.assertIsNone(extract._header_band(_Scene(grid('7272/8222/2222/2822'), 2)))

    def test_colored_dominoes_specify_a_local_palette(self):
        s = _Scene(grid('44440000/42340062/44440000/00000037'),0)
        self.assertEqual(extract._legend(s),grid('4444/4674/4444'))
        contradictory = _Scene(grid('44440000/42340062/44440000/00000027'),0)
        self.assertIsNone(extract._legend(contradictory))

    def test_combine_only_compatible_patch_inks(self):
        s = _Scene(grid('88800838/82800888'),0)
        self.assertEqual(extract._combine_patches(s),grid('838/828'))
        self.assertIsNone(extract._combine_patches(_Scene(grid('88800888/82800838'),0)))

    def test_center_independent_color_layers(self):
        g = _Scene(grid('300030000/000000400/300030000'),0)
        self.assertEqual(extract._center_colors(g),grid('30003/00400/30003'))
        self.assertIsNone(extract._center_colors(_Scene(grid('300030000/000000440/300030000'),0)))

    def test_component_charts_use_count_or_span(self):
        s = _Scene(grid('30030003/50000000/50040004'),0)
        self.assertEqual(extract._chart(s,'components'),grid('333/044/005'))
        s = _Scene(grid('126/220/100'),0)
        self.assertEqual(extract._chart(s,'vertical span'),grid('126/120/100'))

    def test_keyed_objects_are_joined_in_order(self):
        s = _Scene(grid('22000022/02000020/00000000/70000003'),0)
        self.assertEqual(extract._join(s,'keys'),grid('7733/0730'))
        self.assertEqual(extract._join(_Scene(_transpose(s.g),0),'keys'),_transpose(grid('7733/0730')))

    def test_shared_rulings_and_rectangular_arrays(self):
        g = _Scene(grid('2200333/2200333/0000000/5500666/5500666'),0)
        self.assertEqual(extract._matrix(g,2),grid('23/56'))
        self.assertIsNone(extract._matrix(_Scene(grid('2200333/2200333/0000000/5500000/5500000'),0),2))
        s = _Scene(grid('117822/117222/777777/337444/337444'),0)
        self.assertEqual(extract._summarize_grid(s,False,True),grid('21/43'))

    def test_missing_panel_requires_balanced_evidence(self):
        g = _Scene(grid('01011/11001/00000/11033/10033'),0)
        self.assertEqual(extract._fill_missing_panel(g),grid('10/11'))
        self.assertIsNone(extract._fill_missing_panel(_Scene(grid('01011/11001/00000/11033/11033'),0)))

    def test_stacking_preserves_displacements(self):
        g = _Scene(grid('0007000/2207003/0007000/0007000'),0)
        self.assertEqual(extract._panorama(g,1,2,'stack'),grid('000/000/003/220'))
        self.assertEqual(extract._panorama(_Scene(_transpose(g.g),0),2,1,'stack'),
                         _transpose(grid('000/000/003/220')))

    def test_choose_rank_by_position_instead_of_fixed_column(self):
        s = _Scene(grid('002374005/000070000'), 0)
        self.assertEqual(extract._panorama(s, 1, 2, 'rank'), grid('0025/0000'))
        t = _Scene(_transpose(s.g), 0)
        self.assertEqual(extract._panorama(t, 2, 1, 'rank'), _transpose(grid('0025/0000')))
        self.assertIsNone(extract._panorama(_Scene(grid('100070004/200070002'),0),1,2,'rank'))

    def test_slide_only_to_a_uniquely_nearest_free_position(self):
        a = {(0,0):1, (0,1):1, (1,1):1}
        b = {(0,1):2}
        for layers in ([a,b], [b,a]):
            self.assertEqual(extract._fit_layers(layers, 2, 3, 0), grid('112/010'))
        self.assertEqual(extract._fit_layers([a,b], 2, 2, 0), grid('11/21'))
        self.assertIsNone(extract._fit_layers([a,a], 2, 2, 0))
        self.assertIsNone(extract._fit_layers([a,b], 3, 3, 0))

    def test_piece_cover_rejects_two_different_assemblies(self):
        g = _Scene(grid('333004/303000/333000'),0)
        old = deepcopy(g.g)
        self.assertEqual(extract._exact_cover(g,(3,3)),grid('333/343/333'))
        self.assertEqual(g.g,old)
        self.assertIsNone(extract._exact_cover(_Scene(grid('22033'),0),(2,2)))
        self.assertIsNone(extract._exact_cover(_Scene(grid('22033'),0),(2,3)))

    def test_difference_returns_a_tight_mask(self):
        s = _Scene(grid('44400444/42400444/44400444'),0)
        self.assertEqual(extract._difference(s),[[11]])
        self.assertIsNone(extract._difference(_Scene(grid('22200222/22200222'),0)))

    def test_cross_marker_supplies_the_output_ink(self):
        s = _Scene(grid('30600/00600/66666/00600/00600'),0)
        self.assertEqual(extract._mirror_cross(s),grid('6006/0000/0000/6006'))

    def test_periodic_background_removed_before_compression(self):
        s = _Scene(grid('00000000/02223330/02223330/04445550/00000000'),0)
        self.assertEqual(extract._compact(s),grid('23/45'))
        s = _Scene(grid('00000000/09999990/09229990/09999990/09995590/09999990/00000000'),0)
        self.assertEqual(extract._on_plate(s),grid('20/05'))

    def test_frame_order_requires_unique_evidence(self):
        s = _Scene(grid('222200/200200/203333/223203/003003/003333'),0)
        self.assertEqual(extract._frame_order(s,False),grid('2/3'))
        self.assertIsNone(extract._frame_order(_Scene(grid('2220333/2020303/2220333'),0),False))
