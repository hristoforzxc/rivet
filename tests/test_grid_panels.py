"""Synthetic tests with fresh grid sizes and palettes."""
from copy import deepcopy
import unittest

from rivet.grid_search import search
from test_grid_search import grid, problem


class Cases(unittest.TestCase):
    def predict(self, examples, src, expected):
        data = problem(examples, [src])
        old = deepcopy(data)
        result = search(data, timeout_ms=1200)
        self.assertEqual(data, old)
        self.assertIn(result['status'], ('unique','ambiguous'), result)
        self.assertIn([grid(expected)], [c['predictions'] for c in result['candidates']], result)

    def test_quadrants_select_the_one_different_panel(self):
        self.predict([('11811/11813/88888/11811/11811','11/13'),
                      ('22422/22422/22422/44444/22422/62422/22422','22/62/22')],
                     '3337333/3337333/7777777/3337333/3337393', '333/393')

    def test_fold_halves_over_the_separator(self):
        self.predict([('1008002/0048000', '100/004'),
                      ('700087000/000080012','7007/2100')],
                     '0006004/5006000/0006020', '400/500/020')

    def test_priority_is_inferred_even_when_the_middle_panel_is_topmost(self):
        self.predict([('22281108033/20080018033','112/231'),
                      ('02080108033/00281008333','013/132')],
                     '05580448099/50580008999', '044/595')

    def test_adapt_pooling_cell_size_to_fixed_output_dimensions(self):
        self.predict([('0102/0000/3000/0040','12/34'),
                      ('005000/000000/000600/700080/000000/000000','56/78')],
                     '030090/000000/000004/020000', '39/24')

    def test_derive_stripe_orientation_from_the_input(self):
        self.predict([('1111/1113/3333/7333/7777','1/3/7'), ('88555/88855/88555','85')],
                     '99999/99909/00000/00000/04444/44444', '9/0/4')

    def test_fixed_permutation_preserves_new_colors(self):
        self.predict([('123/456','361/542'), ('345/678','583/764'), ('567/891','715/986')],
                     '920/618', '089/162')

    def test_indistinguishable_sources_do_not_transfer_to_distinct_query_cells(self):
        from rivet.grid_panels import _routes
        from rivet.grid_search import _Scene
        scenes = [(_Scene(grid(a), 0), grid(b)) for a,b in
                  [('122/344','24/31'), ('477/899','79/84'), ('699/855','95/86')]]
        rule = _routes(scenes)
        self.assertIsNotNone(rule)
        self.assertEqual(rule(_Scene(grid('933/855'),0)),grid('35/89'))
        self.assertIsNone(rule(_Scene(grid('934/855'),0)))
        self.assertIsNone(rule(_Scene(grid('93/85'),0)))

    def test_no_table_from_a_constant_picture_or_just_two_examples(self):
        from rivet.grid_panels import _routes
        from rivet.grid_search import _Scene
        scenes = [(_Scene(grid(a), 0), grid('13')) for a in ['15/33','16/37','13/38']]
        self.assertIsNone(_routes(scenes))
        self.assertIsNone(_routes(scenes[:2]))
