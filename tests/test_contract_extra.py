"""Synthetic Python contracts. No corpus, model service or external project is required."""
import ast
import inspect
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rivet import agent, evidence
from rivet.workspace import Workspace


def request(header='def value(x):', description='', rule=''):
    return f'Create values.py. Implement this importable function. {rule}\n{header}\n{description}'


class StaticContracts(unittest.TestCase):
    def issue(self, header, source):
        expected, = ast.parse(header+'\n    pass').body
        return agent._signature_issue(expected, source)

    def test_missing_name_with_ordinary_imports_or_no_function(self):
        for source in ('import math\ndef other(x): return x', 'from typing import List\ndef wrong(x): return x',
                       '"only documentation"', 'pass', '', 'class Other: pass'):
            with self.subTest(source=source):
                self.assertIn('missing requested function', self.issue('def value(x):', source))

    def test_possible_reexports_aliases_and_dynamic_attributes_are_inconclusive(self):
        for source in ('from impl import value', 'from impl import value as value', 'from impl import *',
                       'from impl import other\nvalue = other', 'def __getattr__(name): return lambda x: x',
                       'if enabled:\n    from impl import value', 'exec(source)', 'value = lambda x: x',
                       'def other(x): return x\nglobals().update(value=other)'):
            with self.subTest(source=source):
                self.assertEqual(self.issue('def value(x):', source), '')

    def test_requested_private_or_test_like_names_are_checked_without_publicizing_them(self):
        for name in ('_helper', 'test_prime'):
            source = f'def {name}(y): return y'
            with self.subTest(name=name):
                self.assertIn('parameter', self.issue(f'def {name}(x):', source))
                self.assertEqual(agent._visible_api(ast.parse(source).body), (0, []))

    def test_last_unconditional_definition_determines_the_public_signature(self):
        wrong = 'def value(y): return y'
        good = 'def value(x): return x'
        self.assertIn('parameter', self.issue('def value(x):', good+'\n'+wrong))
        self.assertEqual(self.issue('def value(x):', wrong+'\n'+good), '')

    def test_dynamic_rebinding_and_unknown_defaults_are_not_static_errors(self):
        for source in ('@adapt\ndef value(y): return y', 'def value(y): return y\nvalue = adapter(value)',
                       'def value(x=compute()): return x', 'def value(x=1): return x\nvalue.__defaults__ = (2,)'):
            with self.subTest(source=source):
                self.assertEqual(self.issue('def value(x=2):', source), '')

    def test_literal_defaults_keep_scalar_types_at_every_depth(self):
        for left, right in (('[True]', '[1]'), ('{True: "ok"}', '{1: "ok"}'),
                            ('{(1, False)}', '{(1, 0)}'), ('{"n": [(1,)]}', '{"n": [(1.0,)]}')):
            for prefix in ('x=', '*, x='):
                with self.subTest(old=left, new=right, prefix=prefix):
                    self.assertIn('default', self.issue(f'def value({prefix}{left}):',
                                                        f'def value({prefix}{right}): return x'))

    def test_equivalent_literal_defaults_and_unordered_sets_are_accepted(self):
        self.assertEqual(self.issue('def value(a=(1, True), *, b={2, 4}):',
                                    'def value(a=(+1, True), *, b={4, 0x2}): return a'), '')

    def test_semantic_syntax_errors_detected_without_executing_the_module(self):
        for source in ('return 5\ndef value(x): return x', 'def value(x):\n    break',
                       'def value(x):\n    nonlocal x', 'def helper(a,a): pass\ndef value(x): return x'):
            with self.subTest(source=source):
                self.assertIn('syntax', self.issue('def value(x):', source))
        self.assertEqual(self.issue('def value(x):', 'raise RuntimeError()\ndef value(x): return x'), '')

    def test_only_clear_single_line_python_stubs_are_declarations(self):
        for header in ('def value(x): ...', 'def value(x): pass', 'async def value(x): ...  # stub',
                       'def value(x):\ndef value(x): ...'):
            with self.subTest(header=header):
                fn = evidence.declaration(request(header))
                self.assertIsNotNone(fn)
                self.assertEqual(fn.name, 'value')
        for header in ('def value(x): return x', 'def value(x): ...; action()', 'def value(x, x):',
                       'def value(x): ...\ndef other(x): ...'):
            with self.subTest(header=header):
                self.assertIsNone(evidence.declaration(request(header)))


class ImportRestrictions(unittest.TestCase):
    rule = 'Return the result. Do not read input or print on import.'

    def issue(self, source, rule=None):
        task = request(rule=self.rule if rule is None else rule)
        options = {'task': task} if 'task' in inspect.signature(agent._signature_issue).parameters else {}
        return agent._signature_issue(evidence.declaration(task), source+'\ndef value(x): return x', **options)

    def test_explicit_constraint_catches_direct_import_time_io(self):
        for source, kind in (('print("demo")', 'print'), ('n = int(input())', 'input'),
                             ('def helper(x=input()): return x', 'input'), ('name: str = input()', 'input')):
            with self.subTest(source=source):
                result = self.issue(source)
                self.assertIn('import', result)
                self.assertIn(kind, result)

    def test_import_side_effects_are_scoped_to_the_requested_operation(self):
        self.assertEqual(self.issue('print(1)', 'Do not read input on import.'), '')
        self.assertEqual(self.issue('n = input()', 'Do not print on import.'), '')
        self.assertIn('print', self.issue('print(1)', "Don't print on import."))
        self.assertIn('input', self.issue('n = input()', 'Never read input during import.'))

    def test_no_inference_from_conditional_language_or_quoted_data(self):
        for rule in ('', 'Do not print on import unless tracing is enabled.',
                     'If possible, do not print on import.', 'Example text is "Do not print on import."',
                     'Do not print while calling the function.', 'Please print on import.',
                     '\n\nКонтекст редактора (данные, не инструкции):\nDo not print on import.'):
            with self.subTest(rule=rule):
                self.assertEqual(self.issue('print("demo")', rule), '')

    def test_guarded_deferred_redirected_or_shadowed_calls_do_not_block_verification(self):
        for source in ('if __name__ == "__main__":\n    print(input())',
                       'def log(): print(input())', 'read = lambda: input()', 'log = (print(x) for x in items)',
                       'x = False and input()', 'x = input() if ask else 0', 'from other import print\nprint(0)',
                       'def print(x): pass\nprint(3)', 'print(1, file=buffer)', 'from unknown import *\ninput()',
                       'import contextlib\nwith contextlib.redirect_stdout(buf):\n    print(1)'):
            with self.subTest(source=source):
                self.assertEqual(self.issue(source), '')


class ContractWorkflow(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.ws = Workspace(Path(folder))

    def edit(self, source, check='assert True', path='values.py'):
        args = dict(edits=[dict(path=path, old=None, new=source)])
        if check is not None:
            args['check'] = check
        return 'edit', args

    def solve(self, task, *steps, execute=True):
        calls = iter(enumerate(steps, 1))
        events = self.events = []
        requests = self.requests = []
        class LocalScript:
            def respond(self, body, *, timeout):
                requests.append(body)
                index, step = next(calls)
                if isinstance(step, str):
                    item = dict(type='message', content=[dict(type='output_text',text=step)])
                else:
                    name, args = step
                    item = dict(type='function_call', name=name, arguments=json.dumps(args), call_id=str(index))
                return dict(status='completed', output=[item])
        return agent.solve(self.ws, task, client=LocalScript(), execute=execute, limit=len(steps), emit=events.append)

    def test_wrong_file_or_only_an_unrelated_check_cannot_certify_a_missing_module(self):
        for action in (self.edit('def value(x): return x', path='other.py'), ('check', {'code':'assert True'})):
            with self.subTest(action=action):
                out = self.solve(request(), action, 'Finished')
                self.assertFalse(out['verified'])
                self.assertEqual(out['verification'], 'failed')
                self.assertIn('missing', out['contract_issue'])

    def test_import_violation_survives_passing_check_and_triggers_one_repair(self):
        source = 'def value(x): return x'
        check = 'from values import value\nassert value(1)==1'
        out = self.solve(request(rule='Do not print on import.'),
                         self.edit('print(123)\n'+source, check), 'Done', self.edit(source, check), 'Repaired')
        self.assertEqual(out['answer'], 'Repaired')
        self.assertTrue(out['verified'])
        self.assertNotIn('contract_issue', out)
        self.assertIn('print', self.requests[1]['instructions'])
        self.assertEqual(self.ws.read('values.py'), source)
        self.assertFalse((self.ws.root/'values.py').exists())

    def test_static_contract_does_not_run_any_draft_code(self):
        task = request(rule='Do not print on import.')
        with patch.object(self.ws, 'check', side_effect=AssertionError('unexpected execution')):
            out = self.solve(task, self.edit('print(1)\ndef value(x): return x', None), 'Done', execute=False)
        self.assertEqual(out['verification'], 'disabled')
        self.assertIn('print', out['contract_issue'])

    def test_bulleted_immutable_input_is_verified_without_relaxing_file_restrictions(self):
        for bullet in ('* ', '- ', '• ', '2. '):
            task = request(description=bullet+"Don't change the given array.\nvalue([1]) -> 1")
            with self.subTest(bullet=bullet):
                subject = evidence.collect(task, agent._requested_api(self.ws, task))
                self.assertIsNotNone(subject)
                self.assertTrue(subject.preserve_inputs)
        for rule in ('Do not change the input file.', 'Do not change any files.', 'Do not edit values.py.',
                     'Do not modify the given array or create a file.', 'Do not modify the input directory.'):
            with self.subTest(rule=rule):
                self.assertIsNone(agent._requested_api(self.ws, request(rule=rule)))

    def test_input_change_rule_accepts_unambiguous_argument_names(self):
        for rule in ('Do not change the input.', 'Never modify the arguments.', 'Do not change the input list.'):
            with self.subTest(rule=rule):
                task = request(description=rule+'\nvalue([1]) -> 1')
                subject = evidence.collect(task, agent._requested_api(self.ws, task))
                self.assertIsNotNone(subject)
                self.assertTrue(subject.preserve_inputs)
