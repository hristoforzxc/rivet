"""Caller examples in prose must consist entirely of literal input and output."""
from pathlib import Path
import tempfile
import unittest

from rivet import evidence
from rivet.agent import _requested_api, solve
from rivet.workspace import Workspace
from test_agent import Script, edit


class ContractFormats(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.ws = Workspace(Path(root.name))

    def collect(self, body, signature='def value(x):'):
        task = 'Create rules.py. Implement the function.\n'+signature+'\n'+body
        examples = evidence.collect(task,_requested_api(self.ws,task))
        return examples.cases if examples else ()

    def test_direct_returns_in_prose_with_punctuation(self):
        rows = self.collect('value(1) should return 7.\nvalue(2) returns "hi."\n'
                            'value(3)  # returns [3, 4]\nvalue(4) ==> False\n'
                            'value(5) возвращает (5, 6).\nvalue(6) должно вернуть -1.5.')
        self.assertEqual([expected for _,_,expected in rows],[7,'hi.',[3,4],False,(5,6),-1.5])
        self.assertIs(type(rows[0][-1]),int)

    def test_bullets_and_boolean_literals_do_not_change_strings(self):
        rows = self.collect('* value(1) ==> true\n- value(2) → false\n• value(3) returns "false"\n'
                            'value("name) should return 2") -> "# returns 1"\n'
                            'value(4) returns "hi) ==> 7".')
        self.assertEqual([expected for _,_,expected in rows],[True,False,'false','# returns 1','hi) ==> 7'])

    def test_delimiter_inside_a_doctest_argument_is_not_a_prose_hint(self):
        self.assertEqual(self.collect('>>> value("end) returns 0")\n42'),
                         ((("end) returns 0",),{},42),))
        self.assertEqual(self.collect('value(5) # a reminder) -> 6'),())
        self.assertEqual(self.collect('Input: 5) # not a complete example\nOutput: 3'),())

    def test_immutable_argument_request_is_distinct_from_no_file_changes(self):
        rows = self.collect("Don't change the given array.\n* value([4, 2]) -> [2, 4]")
        self.assertEqual(rows, ((([4,2],),{},[2,4]),))
        for text in ("Do not change any files.", "Don't modify rules.py", "Do not change the input file.",
                     "Do not modify this array or create rules.py.", "Do not run code."):
            self.assertEqual(self.collect(text+'\nvalue(2) -> 3'),())

    def test_input_output_labels_bind_exact_declared_names(self):
        rows=self.collect('Input: x = [1, 2], n = 1\nOutput: [1] # keep one\n'
                          'Вход: n=2, x=[6,4]\nВыход: [6,4]\n'
                          'Input: [8,9,10], 1\nOutput: [8]\n'
                          'Input: x=[5,4]\nOutput: [5]','def value(x, n=1):')
        self.assertEqual([expected for _,_,expected in rows],[[1],[6,4],[8],[5]])
        self.assertEqual(rows[1][1],{'n':2,'x':[6,4]})

    def test_alias_calls_with_conflicting_outputs_do_not_count(self):
        rows = self.collect('value(2,1) -> 3\nvalue(x=2, step=1) -> 8\n'
                            'value(3) ==> 6\nInput: x=3, step=1\nOutput: 7\n'
                            'value(x=4) -> 9\nvalue(4) -> 9', 'def value(x, step=1):')
        self.assertEqual(rows, (((),{'x':4},9),))

    def test_incomplete_and_nonliteral_rows_never_run(self):
        bad = ['value(1) should return next(it)', 'value(1) returns 7 if ready',
               'value(foo()) # returns 8', 'value(2) # may return 7', 'value(1) returns 4; action()',
               'value(12) ==> 4 or 5', 'value(3) ==> 7 and more', 'value(2) returns 1...',
               'value(2) returns {"a": hidden}', 'value(3) -> __import__("abc")',
               'Input: x=2\nOther text\nOutput: 7', 'Input: x=3\nOutput: [f()]',
               'Input: 5, 6\nOutput: [1]', 'Input: x=1\nOutput: 4\nvalue(1) -> 8',
               'Input: z=2\nOutput: 1', 'Input: x=1, x=2\nOutput: 3', 'Input: f(1)\nOutput: 1',
               'Input: x=2\nOutput: (6,7); f()', 'Input: 1\nOutput: 5.0 if valid',
               'value(1,x=2) -> 0', 'value() returns 3', 'value(1,2) == 3']
        for row in bad:
            with self.subTest(row=row):
                self.assertEqual(self.collect(row),())

    def test_bounded_cases_with_positional_only_and_keyword_only(self):
        rows = self.collect('value(x=1,n=3) -> 4\nvalue(1,3) -> 4\nvalue(2,n=3) -> 5\n'
                            'value(3) -> 4', 'def value(x, /, *, n):')
        self.assertEqual(rows, (((2,),{'n':3},5),))

    def test_repeated_header_surrounding_completed_helper(self):
        rows = self.collect('def normalize(z):\n    return z+1\n\ndef value(x):\n>>> value(12)\n13')
        self.assertEqual(rows, (((12,),{},13),))
        for body in ('def normalize(z):\ndef value(x):\nvalue(1) -> 5',
                     'def normalize(z):\n   return z\nvalue(1) -> 5',
                     'def value(y):\n    return y\ndef value(x):\nvalue(2) -> 2'):
            self.assertEqual(self.collect(body),())

    def test_new_formats_reach_a_real_staged_module(self):
        task = ('Create rules.py. Implement the function.\ndef value(x):\n'
                'value(1) returns 2.\nInput: x=4\nOutput: 5\nvalue(6) # returns 7')
        client = Script([edit(1,'rules.py','def value(x): return x+1',check='assert 1')],'Done')
        result = solve(self.ws,task,client=client,execute=True,limit=2)
        self.assertTrue(result['verified'])
        self.assertEqual(result['public_examples'],dict(passed=3,total=3,mismatches=[]))
        self.assertFalse((self.ws.root/'rules.py').exists())
