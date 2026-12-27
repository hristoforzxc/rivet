"""Geometric constraints on templates with overlapping copies."""
from copy import deepcopy
import unittest

from rivet import grid_rules as rules
from rivet.grid_search import _GEOMETRY, search
from test_grid_search import grid


class SolidWindowTests(unittest.TestCase):
    def choose(self, source, *, height=2, width=2):
        before = deepcopy(source)
        result = rules._largest_windows(source, old=8, new=0, height=height, width=width)
        self.assertEqual(before, source)
        return result

    def test_unique_extension_ignores_side_branch_and_counts_separate_clusters(self):
        src = grid('8811188/8881188/8881111/8811888/8811888')
        dst = grid('0011100/0081100/0081111/0011000/0011000')
        for label, orient in _GEOMETRY:
            with self.subTest(frame=label):
                self.assertEqual(self.choose(orient(src)), orient(dst))

    def test_equal_area_incompatible_extensions_are_ambiguous(self):
        for text in ('888/888/881', '888888/888888/888111/888111'):
            for _, orient in _GEOMETRY:
                self.assertIsNone(self.choose(orient(grid(text))))

    def test_anisotropic_minimum_and_small_grids(self):
        self.assertEqual(self.choose(grid('881888/881888'), width=3), grid('881000/881000'))
        for text in ('8888', '8/8/8', '888/181/888', '88/81'):
            self.assertEqual(self.choose(grid(text)), grid(text))

    def test_inference_requires_evidence_against_the_union_rule(self):
        simple = dict(input=grid('88188/88188'), output=grid('00100/00100'))
        long = dict(input=grid('888/888'), output=grid('000/000'))
        fork = dict(input=grid('881/888/888/881'), output=grid('001/008/008/001'))
        self.assertFalse(any('largest' in name for name, _ in rules._motifs([simple, long])))
        query = grid('111118/188888/188888/111881')
        target = grid('111118/100000/100000/111881')
        for train in ([simple, long, fork], [fork, long, simple]):
            for _, orient in _GEOMETRY:
                pairs = [{k: orient(v) for k, v in p.items()} for p in train]
                data = dict(train=pairs, test=[dict(input=orient(query))])
                result = search(data, timeout_ms=1200, extra_rules=rules.rules(pairs))
                self.assertEqual(result['candidates'][0]['predictions'], [orient(target)])

    def test_wide_windows_can_overlap_without_neighboring_anchors(self):
        # The two 3x3 windows intersect at a single corner.
        for _, orient in _GEOMETRY:
            src = orient(grid('88811/88811/88888/11888/11888'))
            self.assertIsNone(self.choose(src, height=3, width=3))
            src = orient(grid('888811/888811/888888/111888/111888'))
            expected = orient(grid('000011/000011/000088/111888/111888'))
            self.assertEqual(self.choose(src, height=3, width=3), expected)

    def test_single_global_winner_and_square_only_demos_do_not_infer_local_rectangles(self):
        simple = dict(input=grid('88188/88188'), output=grid('00100/00100'))
        square = dict(input=grid('888/888/881'), output=grid('008/008/881'))
        wide = dict(input=grid('8881188/8881188'), output=grid('0001188/0001188'))
        for train in ([simple, square], [square, wide]):
            self.assertFalse(any('largest solid' in name for name, _ in rules._motifs(train)))

    def test_one_contradiction_disqualifies_the_whole_prediction(self):
        train = [dict(input=grid('881/888/888/881'), output=grid('001/008/008/001')),
                 dict(input=grid('88188/88188'), output=grid('00188/00188'))]
        data = dict(train=train, test=[dict(input=grid('888/888'))])
        result = search(data, timeout_ms=1200, extra_rules=rules.rules(train))
        self.assertFalse(any('largest solid rectangles' in c['rule'] for c in result['candidates']))
