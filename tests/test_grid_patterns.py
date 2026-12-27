"""Relational completions use only examples, with varied colors and dimensions."""
from copy import deepcopy
import unittest

from rivet.grid_search import search
from test_grid_search import problem, grid


class PatternTests(unittest.TestCase):
    def predict(self, pairs, src, want):
        data = problem(pairs, [src])
        original = deepcopy(data)
        result = search(data, timeout_ms=1200)
        self.assertEqual(original, data)
        self.assertIn(result['status'], ('unique','ambiguous'), result)
        self.assertIn([grid(want)],[v['predictions'] for v in result['candidates']], result)

    def test_superimpose_on_the_main_diagonal(self):
        self.predict([('024/000/000','024/200/400'), ('070/001/000','070/701/010')],
                     '0300/0000/0004/7000', '0307/3000/0004/7040')

    def test_complete_rotational_pairs_with_marker_color(self):
        self.predict([('0100/0000/0000','0100/0000/0050'),
                      ('000/003/010','050/503/010')], '80000/00000', '80000/00005')

    def test_complete_all_rotations_of_a_motif(self):
        self.predict([('012/000/000','212/101/212'), ('600/000/000','606/000/606')],
                     '0700/0000/0000/0000','0700/0007/7000/0070')

    def test_distinct_colored_stencils_together(self):
        self.predict([('000000/010020/000000','040000/010023/000000'),
                      ('00000/20010/00000','00040/23010/00000')],
                     '000000/020010/100002', '000040/423010/100002')

    def test_all_blank_squares_even_when_they_overlap(self):
        self.predict([('1100/1000/0011','1188/1088/0011'),
                      ('0000/0000/1010','8888/8888/1010')],
                     '33000/30000/00333','33888/30888/00333')

    def test_complete_diagonal_sequence_from_nonzero_phases(self):
        self.predict([('0000/0004/0045/0451','1451/4514/5145/1451'),
                      ('000/009/097','797/979/797')],
                     '003/032/321/210','213/132/321/213')

    def test_grid_parity_paints_only_requested_class(self):
        self.predict([('000/030/000','202/030/202'), ('0000/0000','2020/0202')],
                     '50000/00000/00050','50202/02020/20252')

    def test_latin_completion_uses_the_local_palette(self):
        self.predict([('034/340/420','234/342/423'), ('076/687/760','876/687/768')],
                     '1204/2340/3012/0123','1234/2341/3412/4123')

    def test_latin_completion_abstains_on_ambiguous_and_unknown_symbols(self):
        from rivet.grid_patterns import _latin
        from rivet.grid_search import _Scene
        for rows in ('076/607/760', '133/300/021', '100/010/001',
                     '1234/3412/0043/0034'):
            self.assertIsNone(_latin(_Scene(grid(rows), 0)))

    def test_repeat_the_complete_prefix_including_gaps(self):
        self.predict([('020020000/030030000','020020020/030030030'),
                      ('4004000000/1001000000','4004004004/1001001001')],
                     '0070007000000/0080008000000','0070007000700/0080008000800')
