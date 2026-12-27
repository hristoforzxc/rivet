"""Independent synthetic checks of public and predicted Python values."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from rivet import evidence
from rivet.agent import _requested_api, solve
from rivet.workspace import Workspace
from test_agent import Script, edit


class EvidencePrecision(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.ws = Workspace(Path(folder))

    def task(self, text, signature='def value(x):'):
        return 'Create values.py. Implement this function.\n' + signature + '\n' + text

    def examples(self, text, signature='def value(x):'):
        task = self.task(text, signature)
        return evidence.collect(task, _requested_api(self.ws, task))

    def evaluate(self, text, source):
        cases = self.examples(text)
        self.assertIsNotNone(cases)
        self.ws.write('values.py', source)
        return cases.run(self.ws, 2)

    def test_explicit_rounding_is_applied_only_to_the_result(self):
        rows = ('>>> round(value(2), 2) # displayed precision\n0.67\n'
                'assert round(value(x=1), ndigits=1) == 0.3\n'
                '3 == round(value(10))\nround(value(59), -1) -> 20\n'
                'assert value(9) == 3')
        report = self.evaluate(rows, 'def value(x): return x / 3')
        self.assertEqual(report, dict(passed=5, total=5, mismatches=[]))

    def test_report_includes_requested_precision(self):
        report = self.evaluate('round(value(1), 2) == 0.33\nvalue(3) == 1',
                               'def value(x): return .999 if x==3 else .349')
        self.assertEqual(report['passed'], 0)
        self.assertEqual(report['mismatches'][0], dict(call='round(value(1), 2)',expected='0.33',actual='0.35'))
        self.assertEqual(report['mismatches'][1]['actual'], '0.999')

    def test_rounding_never_evaluates_expressions_or_custom_numeric_objects(self):
        for expression in ['round(value(1), int(2))', 'round(value(3), True)', 'round(value(1), 1000)',
                           'round(value(1), precision=2)', 'round(helper(), 2)', 'abs(value(1))',
                           'round(value(1)+1, 2)', 'round(value(1), 1+1)', 'round(round(value(2)))',
                           'round(value(1), **opts)', 'module.round(value(1))', 'round(value(f()), 1)']:
            with self.subTest(expression=expression):
                self.assertIsNone(self.examples(expression+' == 1'))
        report = self.evaluate('round(value(1)) == 1\nround(value(2)) == 1',
                               'class A:\n    def __round__(self): return 1\ndef value(x): return A() if x==1 else True')
        self.assertEqual(report['passed'], 0)

    def test_observations_are_grouped_by_input_and_precision(self):
        rows = ('round(value(1),2) == 0.25\nround(value(x=1),2) == 0.27\n'
                'round(value(2),2) == 0.67\nround(value(2),1) == 0.7\n'
                'round(value(x=2),ndigits=1) == 0.7\nvalue(3) == 1')
        report = self.evaluate(rows, 'def value(x): return x / 3')
        self.assertEqual((report['passed'],report['total']), (3,3))

    def test_round_named_function_and_predictions_keep_the_direct_call_contract(self):
        rows = self.examples('round(3) == 4',signature='def round(x):')
        self.assertEqual(rows.cases, (((3,),{},4),))
        subject = self.examples('value(1) == 1')
        with self.assertRaises(ValueError):
            evidence.predictions(subject, [{'call':'round(value(3),2)','expected':'1'}])

    def test_set_elements_and_mapping_keys_require_real_booleans_at_any_depth(self):
        report = self.evaluate(
            'value(0) -> {True: "ok"}\nvalue(1) -> {0: "ok"}\n'
            'value(2) -> {"data": [{(2, False)}]}\nvalue(3) -> {1, (2, True)}\n'
            'value(4) -> {("a", True): (3,)}\nvalue(5) -> [{1: {False}}]',
            'def value(x):\n    return [{1: "ok"}, {False: "ok"}, {"data": [{(2, 0)}]}, '
            '{1, (2, 1)}, {("a", 1): (3,)}, [{1: {False}}]][x]')
        self.assertEqual((report['passed'], report['total']), (1, 6))
        self.assertEqual(len(report['mismatches']), 3)

    def test_container_types_are_strict_but_numerically_equal_reals_still_match(self):
        report = self.evaluate(
            'value(0) -> {"a": [1.0, {2.0}], "b": True}\nvalue(1) -> [1]\n'
            'value(2) -> {1, 2}\nvalue(3) -> None\nvalue(4) -> False',
            'class Always:\n    def __eq__(self, other): return True\n'
            'def value(x):\n    return [{"b": True, "a": [1, {2}]}, (1,), '
            'frozenset({1, 2}), Always(), 0][x]')
        self.assertEqual((report['passed'], report['total']), (1, 5))

    def test_duplicate_expectations_agree_with_execution_semantics(self):
        rows = self.examples('value(4) -> {"a": [1, {2.0}], "b": True}\n'
                             'value(x=4) -> {"b": True, "a": [1.0, {2}]}\n'
                             'value(5) -> {(1, 0): [1]}\nvalue(x=5) -> {(True, 0): [1]}\n'
                             'value(6) -> {True}\nvalue(6) -> {1}\nvalue(7) -> 7')
        self.assertEqual([args for args, _, _ in rows.cases], [(4,), (7,)])

    def test_equal_nested_blind_predictions_survive_deduplication(self):
        task = self.task('Return the requested mapping.')
        subject = evidence.target(task, _requested_api(self.ws, task))
        cases = [{'call': 'value(1)', 'expected': '{"a": [1], "b": {2}}'},
                 {'call': 'value(x=1)', 'expected': '{"b": {2.0}, "a": [1.0]}'}]
        rows = evidence.predictions(subject, cases)
        self.assertEqual(rows.cases, (((1,), {}, {'a': [1], 'b': {2}}),))
        cases[1]['expected'] = '{"b": {2}, "a": [True]}'
        with self.assertRaises(ValueError):
            evidence.predictions(subject, cases)

    def test_distinguish_typed_inputs_and_preserve_order_sensitive_mapping_calls(self):
        rows = self.examples('value(0) -> 1\nvalue(False) -> 2\nvalue(0.0) -> 3\n'
                             'value({"a": 1, "b": 2}) -> "a"\nvalue({"b": 2, "a": 1}) -> "b"')
        self.assertEqual([expected for _, _, expected in rows.cases], [1, 2, 3, 'a', 'b'])

    def test_false_doctest_comparison_does_not_become_a_positive_example(self):
        rows = self.examples('>>> value(1) == 2\nFalse\n>>> value(2) is True\nFalse\n'
                             '>>> value(3) == 4\nTrue\n>>> value(4)\nFalse')
        self.assertEqual(rows.cases, (((3,), {}, 4), ((4,), {}, False)))

    def test_reversed_literal_comparisons_require_one_unambiguous_expression(self):
        rows = self.examples('1 == value(0)\nNone is value(1)\n(True, [3]) == value(2)\n'
                             '2 == value(3) == 7\n3 == value(other())\n"a" == value(5); extra()\n'
                             'this does not mean 5 == value(6)\nvalue(7) == 8')
        self.assertEqual([r[-1] for r in rows.cases], [1, None, (True, [3]), 8])

    def test_empty_set_is_literal_but_constructor_expressions_are_not(self):
        rows = self.examples('value(set()) == set()\nassert value(0) == [set()]\n'
                             'set() == value(1)\nvalue(2) -> set([1])\nvalue(3) -> thing.set()\n'
                             'value(set([1])) -> set()\nvalue(4) -> 4')
        self.assertEqual(rows.cases, (((set(),), {}, set()), ((0,), {}, [set()]),
                                      ((1,), {}, set()), ((4,), {}, 4)))

    def test_a_standalone_example_cannot_borrow_the_previous_module_state(self):
        report = self.evaluate('value(5) -> [5]\nvalue(6) -> [5, 6]',
                               'history = []\ndef value(x):\n    history.append(x)\n    return history[:]')
        self.assertEqual((report['passed'], report['total']), (1, 2))
        self.assertEqual(report['mismatches'][0]['actual'], '[6]')

    def test_an_explicit_doctest_session_preserves_its_state(self):
        report = self.evaluate('>>> value(5)\n[5]\n>>> value(6)\n[5, 6]',
                               'history = []\ndef value(x):\n    history.append(x)\n    return history[:]')
        self.assertEqual(report['passed'], 2)

    def test_isolate_local_helpers_but_reuse_them_within_a_doctest_session(self):
        self.ws.write('helpers.py', 'history = []')
        report = self.evaluate('value(3) -> [3]\n>>> value(5)\n[5]\n>>> value(6)\n[5, 6]\nvalue(7) -> [7]',
                               'from helpers import history\ndef value(x):\n    history.append(x)\n    return history[:]')
        self.assertEqual(report['passed'], 4)

    def test_explicitly_stateful_contract_retains_repeated_calls_in_order(self):
        report = self.evaluate('A stateful counter.\n>>> value(2)\n2\n>>> value(2)\n4\n>>> value(1)\n5',
                               'n = 0\ndef value(x):\n    global n\n    n += x\n    return n')
        self.assertEqual(report, dict(passed=3, total=3, mismatches=[]))

    def test_explicit_immutable_input_detects_nested_positional_and_keyword_mutation(self):
        report = self.evaluate('Do not change the given array.\nvalue([[1]]) -> 1\nvalue(x=[[2]]) -> 2',
                               'def value(x): return x[0].pop()')
        self.assertEqual((report['passed'], report['total']), (0, 2))
        self.assertIn('mutated', report['mismatches'][0]['actual'])
        self.assertEqual(report['mismatches'][0]['call'], 'value([[1]])')

    def test_in_place_tasks_remain_valid(self):
        report = self.evaluate('Sort the list in place.\nvalue([2,1]) -> [1,2]',
                               'def value(x):\n    x.sort()\n    return x')
        self.assertEqual(report, dict(passed=1, total=1, mismatches=[]))

    def test_input_mutation_is_sensitive_to_types_and_mapping_order(self):
        report = self.evaluate('The input dictionary must remain unchanged.\n'
                               'value({"a": 2}) -> 1\nvalue({"b": 1, "a": 2}) -> 1',
                               'def value(x):\n    if "b" in x: x["b"] = x.pop("b")\n'
                               '    else: x["a"] = 2.0\n    return 1')
        self.assertEqual(report['passed'], 0)
        self.assertTrue(all('mutated input' == m['actual'] for m in report['mismatches']))

    def test_qualified_mutation_instruction_does_not_ban_all_changes(self):
        report = self.evaluate('Do not mutate the list until it has been validated.\nvalue([2, 1]) -> [1, 2]',
                               'def value(x):\n    assert all(map(bool, x))\n    x.sort()\n    return x')
        self.assertEqual(report['passed'], 1)

    def test_incomplete_or_unframed_json_never_counts_as_a_report(self):
        subject = self.examples('value(5) -> 5')
        for output in ('[null]', 'unrelated\n[null]', 'examples=[null]', '\nexamples=[null, null]'):
            with self.subTest(output=output):
                ws = Mock()
                ws.check.return_value = {'ok': True, 'output': output}
                report = subject.run(ws, 1)
                self.assertEqual(report['passed'], 0)
                self.assertIn('error', report)

    def test_import_diagnostics_disclose_exception_class_only(self):
        report = self.evaluate('value(0) -> 0', 'raise ValueError("private detail")')
        self.assertEqual(report['passed'], 0)
        self.assertIn('ValueError', str(report))
        self.assertNotIn('private detail', str(report))

    def test_exit_after_one_success_discards_every_result(self):
        report = self.evaluate('value(1) -> 1\nvalue(2) -> 2',
                               'def value(x):\n    if x == 1: return x\n    raise SystemExit(0)')
        self.assertEqual(report['passed'], 0)
        self.assertIn('error', report)

    def test_more_than_three_large_unicode_failures_fit_the_output_budget(self):
        report = self.evaluate('\n'.join(f'value({x}) -> 1' for x in range(12)),
                               'def value(x): return "\\U0001f600" * 155')
        self.assertEqual((report['passed'], report['total']), (0, 12))
        self.assertEqual(len(report['mismatches']), 3)

    def test_large_mismatches_pinpoint_the_first_different_element(self):
        expected = list(range(60))
        report = self.evaluate(f'value(0) -> {expected}', 'def value(x): return [*range(59), 99]')
        self.assertEqual((report['passed'], report['total']), (0, 1))
        mismatch, = report['mismatches']
        self.assertNotEqual(mismatch['expected'], mismatch['actual'])
        self.assertIn('[59]', str(mismatch))
        self.assertLessEqual(len(mismatch['actual']), 160)

    def test_long_strings_identify_the_first_mismatched_character(self):
        expected = {'entry': 'p' * 190 + 'a'}
        report = self.evaluate(f'value(0) -> {expected}', 'def value(x): return {"entry": "p" * 190 + "b"}')
        mismatch, = report['mismatches']
        self.assertIn("['entry'][190]", mismatch['actual'])
        self.assertIn("'b'", mismatch['actual'])
        self.assertIn("'a'", mismatch['actual'])

    def test_public_mismatch_overrides_passing_generated_test_until_repair(self):
        task = self.task('value(1) -> {True: "valid"}')
        bad = 'def value(x): return {1: "valid"}'
        good = 'def value(x): return {True: "valid"}'
        check = 'from values import value\nassert value(1) == {True: "valid"}'
        client = Script([edit(1, 'values.py', bad, check=check)], 'Done',
                        [edit(2, 'values.py', good, check=check)], 'Fixed')
        result = solve(self.ws, task, client=client, execute=True, limit=4)
        self.assertEqual(result['answer'], 'Fixed')
        self.assertTrue(result['verified'])
        self.assertEqual(result['public_examples']['passed'], 1)
        self.assertEqual(self.ws.read('values.py'), good)
        self.assertFalse((self.ws.root / 'values.py').exists())
