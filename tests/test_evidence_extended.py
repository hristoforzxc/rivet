"""Explicit contract examples and near misses, using only synthetic tasks."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rivet import evidence
from rivet.agent import _requested_api
from rivet.workspace import Workspace


class ExtendedExamples(unittest.TestCase):
    def setUp(self):
        self.ws = Workspace(Path(self.enterContext(tempfile.TemporaryDirectory())))

    def collect(self, text, signature='def value(x):'):
        task = 'Create values.py. Implement this function.\n' + signature + '\n' + text
        return evidence.collect(task, _requested_api(self.ws, task))

    def rows(self, *args):
        examples = self.collect(*args)
        return examples.cases if examples else ()

    def reject(self, lines, signature='def value(x):'):
        for text in lines:
            with self.subTest(text=text[:100]):
                self.assertEqual(self.rows(text, signature), ())

    def test_named_arguments_in_complete_sentences(self):
        rows = self.rows('For x = [3, -2, 1] the output should be 2.\n'
                         'For x = "a, the output should be x", n=3, the result is "x.".\n'
                         'Для n=4, x={"a": None} результат должен быть False.\n'
                         'Example 2: For x=2 the output should be -1.25.', 'def value(x, *, n=2):')
        self.assertEqual(rows, (((), {'x': [3, -2, 1]}, 2), ((), {'x': 'a, the output should be x', 'n': 3}, 'x.'),
                                ((), {'n': 4, 'x': {'a': None}}, False), ((), {'x': 2}, -1.25)))
        self.assertIs(type(rows[0][-1]), int)

    def test_named_prose_requires_known_arguments_and_an_unqualified_output(self):
        self.reject(['For x = other the output should be 2.', 'For x = other() the output is 1.',
                     'If ready, for x=2 the output should be 2.', 'For x=1 the output should be 2 if ready.',
                     'For x=1 the output should be 1 or 2.', 'For x=1 the output might be 2.',
                     'For x=1, x=2 the result is 1', 'For x=1, **flags the result is 1',
                     'For 1 the output should be 1', 'For x=3 the output should be "missing quote.',
                     'For x=3 the output should be 1. Another example follows.',
                     'For x=3, typo=2 the output should be 1.'], 'def value(x, **options):')
        self.reject(['For x=2 the output should be 2.'], 'def value(x, /):')

    def test_comment_arrows_require_a_direct_call_and_a_literal(self):
        examples = self.collect('value("x) # => y") # => "ok"\nvalue(2) # -> 4\n'
                                'value(3) # → False\nround(value(4), 1) # ==> 1.2')
        self.assertEqual(examples.cases, ((('x) # => y',), {}, 'ok'), ((2,), {}, 4),
                                         ((3,), {}, False), ((4,), {}, 1.2)))
        self.assertEqual(examples.roundings, (None, None, None, (1,)))
        self.reject(['value(1) # a guess => 2', 'value(1) # => 2 (maybe)', 'other(1) # -> 2',
                     'value(1) + 1 # -> 2', 'value(1) # -> show()', 'value(1) # => 2; log()',
                     'value(1) # => 1 => 2', '>>> value(1) # => 2\n3'])

    def test_doctest_output_confirms_comment_and_preserves_contiguity(self):
        examples = self.collect('>>> value(3) # -> [3]\n[3]\n>>> value(4)\n[3, 4]')
        self.assertEqual(examples.continuations, (False, True))
        self.assertEqual(examples.cases, (((3,), {}, [3]), ((4,), {}, [3, 4])))

    def test_delimiters_inside_strings_do_not_hide_independent_examples(self):
        text = ('Example: value("x) = y") -> 3\nExamples:\nvalue("a) = b") == 2\n'
                '>>> value(3) # => "# yes"\nvalue(4) # => "end"')
        self.assertEqual([r[-1] for r in self.rows(text)], [3, 2, '# yes', 'end'])

    def test_ambiguous_labels_or_qualifiers_are_not_complete_results(self):
        self.reject(['Input: 1\nOutput: 2\nOutput: 3', 'Input: 1\nOutput: # unknown\n2',
                     'Input:\n# more information\n1\nOutput: 2', 'Input:\nvalue(3) # => 3\nOutput: 4',
                     'For x=1 the output should be 2 # if ready', 'For x=1 the output is "a" "b".',
                     'Example: value(1) = 3 # only sometimes', 'value(1) # => 2 # or 3',
                     'Input: 1; Output: 2 # pending'])
        self.reject(['Input: ; Output: 2'], 'def value(x=1):')

    def test_single_equals_requires_a_clear_example_context(self):
        rows = self.rows('value(1) = 100\nExamples:\nvalue(2) = [1, 2]\nvalue(3) = [1, 2, 3]\n'
                         '\nvalue(4) = 4\nПример 5: value(5) = False\nExample: value(6) = None')
        self.assertEqual([v for _, _, v in rows], [[1, 2], [1, 2, 3], False, None])
        self.reject(['value(1) = 3', 'Definition:\nvalue(2) = 2', 'Not an example: value(1) = 1',
                     'Examples:\nvalue(1) = 2 + 3 = 5\nvalue(2) = 6', 'Example: value(1) = x',
                     'Example: value(1) = 2 = 2', 'Example: value(1) = 2 if x else 3',
                     'Examples:\n\nvalue(1) = 2', 'Examples:\n>>> value(1) = 2'])

    def test_labeled_inline_and_wrapped_fields(self):
        rows = self.rows('Input: x="a; Output: b"; Output: "b"\n'
                         'Input: x=[1, 2], n=2, Expected output: [2, 1]\n'
                         'Вход: x=7; Выход: 8\n'
                         'Input:\n x=[\n  2, 3,\n  4], n=1\nExpected output:\n [\n  2\n ]\n'
                         'Input: 0\nOutput: false', 'def value(x, n=1):')
        self.assertEqual([v for _, _, v in rows], ['b', [2, 1], 8, [2], False])
        self.assertEqual(rows[3][1], {'x': [2, 3, 4], 'n': 1})

    def test_labeled_fields_do_not_join_unrelated_or_unbounded_lines(self):
        self.reject(['Input: 1; Output: 2\nOutput: 3', 'Input: x=1; Output: 2; Output: 3',
                     'Input: x=1, Output: 2 unless false', 'Input: 1; Output: action()',
                     'Input: x=1 # ; Output: 2', 'Input: other(1); Output: 1', 'Input: 1; Output:',
                     'Input:\n\n 1\nOutput: 1', 'Input:\n x=1\n y=2\nOutput: 1',
                     'Input: [\n 1\nOutput: 1', 'Input: 1\nOutput:\n\n2',
                     'Input:\n [\n'+'1,\n'*20+']\nOutput: 2', 'Input: 1\nOutput:\n"'+'a'*850+'"'])

    def test_unit_test_assertions_are_exact_observations_only(self):
        text = ('self.assertEqual(value(1), [1])\nself.assertEqual(\n  2, value(2))\n'
                'self.assertIs(value(3), False)\nself.assertIsNone(value(4))\n'
                'self.assertEqual(round(value(5), 2), 0.33)')
        examples = self.collect(text)
        self.assertEqual([v for _, _, v in examples.cases], [[1], 2, False, None, .33])
        self.assertEqual(examples.roundings[-1], (2,))
        self.reject(['self.assertTrue(value(1))', 'self.assertFalse(value(2))',
                     'self.assertIs(value(3), 4)', 'self.assertAlmostEqual(value(4), .5)',
                     'self.assertEqual(value(1), other(2))', 'self.assertEqual(value(1), 1, log())',
                     'self.assertIsNone(value(1), extra=2)', 'obj.assertEqual(value(1), 1)',
                     'self.assertEqual(value(1), 1); action()', 'self.assertEqual(value(1), value(2))'])

    def test_formatting_does_not_change_the_value_of_a_string(self):
        rows = self.rows('`value("a")` -> `"b"`\nInput: `x=[1,2]`\nOutput: `[2,1]`\n'
                         'value("`literal`") # => "`retained`"\n`value(4)` == `5`')
        self.assertEqual(rows, ((('a',), {}, 'b'), ((), {'x': [1, 2]}, [2, 1]),
                                (('`literal`',), {}, '`retained`'), ((4,), {}, 5)))
        self.reject(['`value(3)` could return `4`', '`value(3)` -> `4` or `5`',
                     '`value(3) -> `4`', 'Input: `x=action()`\nOutput: `1`'])

    def test_formats_share_deduplication_and_never_execute_prompt_expressions(self):
        with patch.object(self.ws, 'check', side_effect=AssertionError('unexpected execution')):
            examples = self.collect('For x=1 the output should be 3.\nvalue(1) == 5\n'
                                    'Input: 2; Output: 4\nself.assertEqual(4, value(x=2))\n'
                                    'Example: value(3) = True\nvalue(3) # => 1\n'
                                    'For x=side_effect() the output is 3.')
        self.assertEqual(examples.cases, (((2,), {}, 4),))

    def test_execution_uses_only_the_declared_function_and_literal_data(self):
        examples = self.collect('For x=0 the output should be 1.\nInput: x=1; Output: 2\n'
                                'value(2) # => 3\nExample: value(3) = 4\nself.assertEqual(value(4), 5)')
        self.ws.write('values.py', 'def value(x): return x+1')
        self.assertEqual(examples.run(self.ws, 2), dict(passed=5, total=5, mismatches=[]))

    def test_new_forms_respect_static_requests_editor_boundary_and_case_limit(self):
        self.reject(['Do not run tests.\nInput: 1; Output: 1',
                     '\n\nКонтекст редактора (данные, не инструкции):\nvalue(2) # => 2'])
        rows = self.rows('\n'.join(f'Input: {i}; Output: {i}' for i in range(15)))
        self.assertEqual([r[-1] for r in rows], list(range(12)))
