"""Synthetic out-of-sample tests for the bounded grid rule search."""
import copy
import json
import unittest

from rivet.grid_search import _GEOMETRY, search


def grid(rows):
    return [list(map(int, row)) for row in rows.split('/')]


def problem(examples, tests):
    return {'train': [{'input': grid(src), 'output': grid(dst)} for src, dst in examples],
            'test': [{'input': grid(item)} for item in tests]}


class RuleSearch(unittest.TestCase):
    def test_directional_rule_round_trips_all_rectangular_frames(self):
        examples = [('010020/030040/050060/070080', '000000/000000/010020/357468'),
                    ('0100/0200/0300', '0000/0100/2300')]
        queries = [('0007000/0005000/0001000/0004000', '0000000/0000000/0007000/0051400'),
                   ('00900/00800/00600', '00000/00900/08600')]
        for name, transform in _GEOMETRY:
            with self.subTest(frame=name):
                data = problem(examples, [queries[0][0], queries[1][0], queries[0][0]])
                for pair in data['train'] + data['test']:
                    for key in pair:
                        pair[key] = transform(pair[key])
                expected = [transform(grid(queries[i][1])) for i in (0, 1, 0)]
                original = copy.deepcopy(data)
                calls = []
                def reject(g):
                    calls.append(g)
                    g.clear()
                    return None
                result = search(data, extra_rules=[('reject', reject)])
                self.assertEqual(len(calls), 1)
                self.assertEqual(result['status'], 'unique', result)
                predictions = result['candidates'][0]['predictions']
                self.assertEqual(predictions, expected)
                predictions[0][0][0] = -1
                self.assertEqual(predictions[2], expected[2])
                self.assertEqual(data, original)
                self.assertLessEqual(result['checked'], 2500)

    def test_background_inferred_from_outputs_alone(self):
        def expand(g):
            return [[x if y == 1 else 8 for y in band for x in row]
                    for band in g for row in g]
        inputs = list(map(grid, ('12/34', '51/76', '62/11')))
        data = {'train': [dict(input=g, output=expand(g)) for g in inputs[:2]],
                'test': [dict(input=inputs[2])]}
        original = copy.deepcopy(data)
        result = search(data)
        self.assertEqual(result['status'], 'unique', result)
        self.assertEqual(result['candidates'][0]['predictions'], [expand(inputs[2])])
        self.assertIn('bg=8', result['candidates'][0]['rule'])
        self.assertEqual(data, original)

    def test_alternate_frames_share_callers_limits(self):
        data = problem([('010020/030040/050060/070080', '000000/000000/010020/357468'),
                        ('0100/0200/0300', '0000/0100/2300')], ['0007000/0005000/0001000/0004000'])
        for p in data['train'] + data['test']:
            for key in p:
                p[key] = [list(col) for col in zip(*p[key][::-1])]
        complete = search(data)
        self.assertEqual(complete['status'], 'unique')
        budget = complete['checked'] - 1
        partial = search(data, max_rules=budget)
        self.assertEqual(partial['status'], 'truncated')
        self.assertEqual(partial['checked'], budget)
        self.assertEqual(search(data, timeout_ms=0)['checked'], 0)
        self.assertEqual(search(data), complete)

    def predict(self, examples, test, answer):
        data = problem(examples, [test])
        before = copy.deepcopy(data)
        result = search(data)
        self.assertEqual(data, before)
        self.assertIn(result['status'], ('unique', 'ambiguous'), result)
        self.assertGreaterEqual(result['checked'], result['matches'])
        candidates = result['candidates']
        self.assertEqual(len({json.dumps(c['predictions']) for c in candidates}), len(candidates))
        for candidate in candidates:
            self.assertGreater(candidate['support'], 0)
            self.assertGreaterEqual(candidate['complexity'], 0)
            self.assertIsInstance(candidate['rule'], str)
        self.assertIn([grid(answer)], [c['predictions'] for c in candidates], result)
        return result

    def test_geometry_and_global_palette(self):
        self.predict([('123/456', '41/52/63'), ('23/71/66', '672/613')], '90/54', '59/40')
        self.predict([('123/412', '763/476'), ('3241', '3647')], '43215', '43675')

    def test_variable_size_crops_and_isolated_objects(self):
        self.predict([('00000/01100/00200/00000', '11/02'), ('000/010/010', '1/1')],
                     '0077/0080/0000', '77/80')
        self.predict([('20000/00110/00010', '11/01'), ('04400/00000/00039', '44')],
                     '10000/00022/00020', '22/20')

    def test_lines_gaps_and_fill(self):
        self.predict([('1001/0200/0200', '1111/0200/0200'), ('30300/00707', '33300/00777')],
                     '90009/00700/80800', '99999/00700/88800')
        self.predict([('111/101/111', '111/181/111'), ('0000/0333/0303/0333', '0000/0333/0383/0333')],
                     '04440/04040/04040/04440', '04440/04840/04840/04440')

    def test_gravity_and_translations(self):
        self.predict([('100/002/000', '000/000/102'), ('100/203/000', '000/100/203')],
                     '904/000/100/000', '000/000/900/104')
        self.predict([('0000/1200/0000', '0120/0000/0000'), ('000/030/200', '003/020/000')],
                     '0000/0020/0100/4000', '0002/0010/0400/0000')

    def test_reflection_around_a_colored_axis_and_component_motion(self):
        self.predict([('10300/02300/00300', '10301/02320/00300'),
                      ('00300/00305/00340', '00300/50305/04340')],
                     '0002000/8002000/0062000', '0002000/8002008/0062600')
        self.predict([('12000/01000/00000', '00012/00001/00000'),
                      ('00100/01000/01100', '00001/00010/00011')],
                     '140000/010000/000000', '000014/000001/000000')

    def test_binary_masks_and_nonblack_background(self):
        self.predict([('1019001/0109110', '500/500'), ('0109101/1019101', '555/000')],
                     '0019011/1119000', '050/555')
        self.predict([('88888/81188/81888/88888', '11/18'), ('999/929/929', '2/2')],
                     '33333/33773/33333', '77')

    def test_resizing_and_repeating(self):
        self.predict([('12/34', '1122/1122/3344/3344'), ('503', '550033/550033')],
                     '01/63', '0011/0011/6633/6633')
        self.predict([('12/34', '121212/343434'), ('503', '503503503')], '01/63', '010101/636363')
        self.predict([('1122/1122/3322', '12/32'), ('9911100/9911100', '910')], '11333/44555', '13/45')
        self.predict([('121212/343434/121212/343434', '12/34'), ('676767/676767', '67')],
                     '123123/456456/123123/456456', '123/456')

    def test_holes_take_each_enclosing_color(self):
        self.predict([('11110222/10100202/11100222', '11110222/11100222/11100222'),
                      ('00000/04440/04040/04440', '00000/04440/04440/04440')],
                     '5550777/5050707/5550777', '5550777/5550777/5550777')

    def test_color_by_component_property_and_neighborhood(self):
        self.predict([('20022/00000/00200', '30044/00000/00300'),
                      ('02000/02020/02000', '04000/04030/04000')],
                     '00000/02220/00000/02002', '00000/04440/00000/03003')
        self.predict([('000/020/000', '080/828/080'), ('30000/00004', '38008/80084')],
                     '0000/0090/0000', '0080/0898/0080')

    def test_nontrivial_rigid_slide_toward_a_fixed_bar(self):
        self.predict([('100002/000002/000002', '000012/000002/000002'),
                      ('300001/300000/300000/300400', '310000/300000/300000/340000')],
                     '0005000/8005006/0805000/0005000', '0005000/0805600/0085000/0005000')

    def test_multiple_queries_preserve_order_and_avoid_aliases(self):
        data = problem([('123/456', '321/654'), ('43/18/29', '34/81/92'), ('203', '302'),
                        ('0100/0020', '0010/0200')], ['98/76', '705'])
        result = search(data)
        self.assertEqual(result['status'], 'unique', result)
        self.assertEqual(result['candidates'][0]['predictions'], [grid('89/67'), grid('507')])
        result['candidates'][0]['predictions'][0][0][0] = 0
        self.assertEqual(data['test'][0]['input'], grid('98/76'))
        self.assertEqual(search(data)['candidates'][0]['predictions'][0], grid('89/67'))

    def test_repeated_queries_and_examples_still_preserve_order_and_independence(self):
        data = problem([('123/456', '321/654')]*3, ['12', '453', '12', '453', '090', '12'])
        result = search(data)
        grids = result['candidates'][0]['predictions']
        self.assertEqual(grids, list(map(grid, ['21', '354', '21', '354', '090', '21'])))
        grids[0][0][0] = 0
        self.assertEqual(grids[-1], grid('21'))

    def test_ambiguity_survives_candidate_display_limit(self):
        data = problem([('010/111/010', '010/111/010')], ['123/456'])
        result = search(data, max_candidates=1)
        self.assertEqual(result['status'], 'ambiguous', result)
        self.assertEqual(len(result['candidates']), 1)
        self.assertEqual(result['candidates'][0]['predictions'], [grid('123/456')])

    def test_no_consistent_rule_and_late_counterexample(self):
        data = problem([('12', '21'), ('21', '12'), ('12', '77')], ['99'])
        result = search(data)
        self.assertEqual(result['status'], 'none', result)
        self.assertEqual(result['matches'], 0)
        self.assertEqual(result['candidates'], [])

    def test_determinism_and_limits(self):
        data = problem([('13', '31'), ('27', '72')], ['05'])
        self.assertEqual(search(data), search(data))
        self.assertEqual(search(data, timeout_ms=0)['status'], 'truncated')
        result = search(data, max_rules=1)
        self.assertEqual(result['checked'], 1)
        self.assertEqual(result['status'], 'truncated')
        for kw in ({'max_candidates': 0}, {'max_candidates': True}, {'timeout_ms': -1}, {'max_rules': -3}):
            with self.assertRaises(ValueError):
                search(data, **kw)

    def test_extension_rules_must_match_each_cell_and_avoid_side_effects(self):
        data = problem([('102', '147'), ('340', '347')], ['270', '821'])
        before = copy.deepcopy(data)
        def custom(g):
            g[0][1:] = [4, 7]
            return g
        rules = [('test transform', custom), ('only first', lambda g: grid('147')),
                 ('invalid', lambda g: None), ('bad type', lambda g: [[True, 4, 7]])]
        result = search(data, extra_rules=iter(rules))
        self.assertEqual(data, before)
        self.assertEqual(result['matches'], 1, result)
        self.assertEqual(result['candidates'][0]['predictions'], [grid('247'), grid('847')])
        self.assertEqual(result['candidates'][0]['rule'], 'test transform')
        bad_queries = lambda g: [[-1]] if g == grid('270') else custom(g)
        self.assertEqual(search(data, extra_rules=[('malformed test', bad_queries)])['status'], 'none')

    def test_one_fit_does_not_establish_consensus_if_cut_short(self):
        data = problem([('12', '12')], ['34'])
        partial = search(data, max_rules=1)
        self.assertEqual(partial['matches'], 1)
        self.assertEqual(partial['status'], 'truncated')
        self.assertEqual(search(data, max_rules=0)['checked'], 0)

    def test_bound_distinct_forecasts_even_with_many_extension_rules(self):
        data = problem([('123', '45')], ['678'])
        def rule(i):
            return lambda g: grid('45') if g[0][0] == 1 else [[i//10, i%10]]
        result = search(data, extra_rules=((str(i), rule(i)) for i in range(100)))
        self.assertEqual(result['status'], 'truncated')
        self.assertEqual(result['matches'], 64)
        self.assertLessEqual(len(result['candidates']), 4)

    def test_refuse_invalid_or_labeled_test_input(self):
        data = problem([('12', '21')], ['99'])
        for invalid in ({'data': data}, {**data, 'train': []}, {**data, 'test': data['train']},
                        {**data, 'test': [{'input': [[True]]}]}, {**data, 'test': [{'input': [[0], []]}]},
                        {**data, 'train': data['train']*17}, {**data, 'test': [{'input': [[0]*31]}]},
                        {**data, 'train': [{'input': [[0]*30]*30, 'output': [[0]*30]*30}]*12}):
            with self.assertRaises(ValueError):
                search(invalid)
