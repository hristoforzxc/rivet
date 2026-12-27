"""Public examples are caller evidence, independent of the candidate's checks."""
import json
from pathlib import Path
import tempfile
import unittest

from rivet import evidence
from rivet.agent import _requested_api, solve
from rivet.workspace import Workspace
from test_agent import Script, call, edit, outputs


_TASK = ('Create split.py. Implement the following function.\n'
         'def parts(x, step=2):\nReturn chunks in order.\n'
         '>>> parts([1,2,3])\n[[1,2],[3]]\n'
         '>>> parts([4,5], step=1)\n[[4],[5]]\n'
         'assert parts([]) == []')
_BAD = 'def parts(x, step=2): return [x] if x else []'
_GOOD = 'def parts(x, step=2): return [x[i:i+step] for i in range(0, len(x), step)]'
_CHECK = 'from split import parts\nassert parts([1,2]) == [[1,2]]'


class PublicExamples(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.workspace = Workspace(self.path)

    def run_task(self, task, *turns, execute=True, limit=None):
        self.client = Script(*turns)
        self.events = []
        return solve(self.workspace, task, client=self.client, limit=limit or len(turns),
                     execute=execute, emit=self.events.append)

    def test_passing_draft_check_does_not_hide_two_missed_examples(self):
        result = self.run_task(_TASK, [edit(1, 'split.py', _BAD, check=_CHECK)], 'Done')
        self.assertFalse(result['verified'])
        self.assertEqual(result['verification'], 'failed')
        report = result.get('public_examples', {})
        self.assertEqual((report.get('passed'), report.get('total')), (1, 3))
        self.assertIn('[[1, 2], [3]]', str(report))
        self.assertIn('[[1, 2, 3]]', str(report))
        self.assertIn('public_examples', json.dumps(self.client.requests[-1]['input']))
        self.assertFalse((self.path/'split.py').exists())

    def test_repair_after_premature_final_rechecks_original_examples(self):
        result = self.run_task(_TASK, [edit(1, 'split.py', _BAD, check=_CHECK)], 'Done',
                               [edit(2, 'split.py', _GOOD, check=_CHECK)], 'Fixed')
        self.assertEqual(result['answer'], 'Fixed')
        self.assertTrue(result['verified'])
        self.assertEqual(result['public_examples']['passed'], 3)
        self.assertEqual(self.workspace.read('split.py'), _GOOD)

    def test_reviewer_sees_original_failure_even_when_former_turns_are_dropped(self):
        from unittest.mock import patch
        # Force real history eviction. Known user-example failures go directly to
        # repair. The original tool result must not be the only copy of that evidence.
        with patch('rivet.agent._TOOL_CHARS', 24):
            result = self.run_task(_TASK, [edit(1, 'split.py', _BAD, check=_CHECK)],
                                   [call(2, 'read', path='split.py')], 'Premature final',
                                   [edit(3, 'split.py', _GOOD, check=_CHECK)], 'Fixed', limit=6)
        self.assertTrue(result['verified'])
        self.assertEqual(result['public_examples'], dict(passed=3, total=3, mismatches=[]))
        self.assertFalse(any(e['kind'] == 'consumer' for e in self.events))
        self.assertIn('call_1', outputs(self.client.requests[1]))
        for request in self.client.requests[2:4]:
            self.assertEqual(set(outputs(request)), {'call_2'})
            reports = [item['content'] for item in request['input']
                       if item.get('content', '').startswith('Public examples on the current draft')]
            self.assertEqual(len(reports), 1)
            report = json.loads(reports[0].split('\n', 1)[1])
            self.assertEqual((report['passed'], report['total']), (1, 3))
            self.assertEqual(report['mismatches'][0]['actual'], '[[1, 2, 3]]')
        self.assertNotIn('[[1, 2, 3]]', json.dumps(self.client.requests[-1]['input']))

    def test_deduplicate_direct_comparisons_ignore_expressions_and_conflicting_outputs(self):
        task = ('Create vote.py. Implement the following function.\ndef ok(x):\n'
                '>>> ok(2) == True\n>>> ok(2)\nTrue\nassert ok(3) == False\n'
                'ok(9) == 4\nok(9) == 6\nassert ok(3**100000000) == 1\n'
                '>>> ok(print(1))\nTrue\nassert ok(3) == bool(0)\n'
                '>>> other(3)\n3\n>>> ok(1)\n...\nassert ok(4) == 1; print(1)')
        result = self.run_task(task, [edit(1,'vote.py','def ok(x): return int(x==2)',check='assert True')], 'Done')
        self.assertFalse(result['verified'])
        self.assertEqual(result['public_examples']['total'], 2)
        self.assertEqual(result['public_examples']['passed'], 0)

    def test_exceptions_count_as_evidence_and_do_not_stop_remaining_cases(self):
        task = 'Create ratio.py. Implement this function.\ndef ratio(n):\n>>> ratio(0)\n0\n>>> ratio(1)\n1'
        r = self.run_task(task, [edit(1,'ratio.py','def ratio(n): return 1/n',check='assert True')], 'Done')
        self.assertFalse(r['verified'])
        self.assertEqual(r['public_examples']['passed'], 1)
        self.assertIn('ZeroDivisionError', str(r))

    def test_literal_arrow_examples_are_checked_independently(self):
        task = ('Create words.py. Implement the function.\ndef norm(x):\n'
                'norm("lower") → "LOWER"\nnorm("a->b") -> "A->B"\n'
                'norm("say => x") => "SAY => X"\n>>> norm("ok") ➞ "OK"\n'
                'norm("a") -> "A"\nnorm("a") == "DIFFERENT"\n'
                'norm("b") -> str(7)\nnorm(other()) -> 3\nnorm("c") -> 3; print(4)')
        result = self.run_task(task, [edit(1, 'words.py', 'def norm(x): return x', check='assert True')], 'Done')
        self.assertFalse(result['verified'])
        self.assertEqual(result['public_examples']['total'], 4)
        self.assertEqual(result['public_examples']['passed'], 0)
        self.assertIn('A->B', str(result['public_examples']))

    def test_singletons_in_assertions_preserve_boolean_identity(self):
        task = ('Create choice.py. Implement a predicate.\ndef take(x):\n'
                'assert take(1) is True\nassert take(0) is False\nassert take(2) is None\n'
                'assert take(99) is 5\nassert take(4) is not True')
        result = self.run_task(task, [edit(1, 'choice.py', 'def take(x): return x if x < 2 else None',
                                               check='assert True')], 'Done')
        self.assertEqual(result.get('public_examples', {}).get('total'), 3)
        self.assertEqual(result['public_examples']['passed'], 1)
        self.assertFalse(result['verified'])

    def test_no_automatic_examples_without_permission_or_when_excluded(self):
        for task, execution, check in [(_TASK,False,None),
                                       (_TASK+'\nDo not run tests.',True,'assert 1'),
                                       (_TASK+'\nНе запускай код.',True,'assert 1')]:
            with self.subTest(execution=execution, check=check):
                self.workspace = Workspace(self.path)
                result = self.run_task(task, [edit(1,'split.py',_BAD,check=check)], 'Done',execute=execution)
                self.assertNotIn('public_examples', result)

    def test_permitted_implicit_examples_cannot_confirm_untested_code(self):
        for draft, passed, status in [(_GOOD, 3, 'not_run'), (_BAD, 1, 'failed')]:
            with self.subTest(draft=draft):
                self.workspace = Workspace(self.path)
                result = self.run_task(_TASK, [edit(1, 'split.py', draft)], 'Done')
                self.assertEqual(result['public_examples']['passed'], passed)
                self.assertEqual(result['verification'], status)
                self.assertFalse(result['verified'])
                self.assertNotIn('checks', result)
                self.assertEqual(sum(e['kind'] == 'public_examples' for e in self.events), 1)

    def test_standalone_check_also_triggers_verification_only_once_per_revision(self):
        r = self.run_task(_TASK, [edit(1, 'split.py',_BAD)], [call(2,'check',code=_CHECK)],
                          [call(3,'check',code='assert True')], 'Done')
        self.assertFalse(r['verified'])
        self.assertEqual(sum(e['kind']=='public_examples' for e in self.events), 1)

    def test_later_unchecked_edit_must_invalidate_public_example_result(self):
        r = self.run_task(_TASK,[edit(1,'split.py',_GOOD,check=_CHECK)], [edit(2,'split.py',_BAD)],'Done')
        self.assertFalse(r['verified'])
        self.assertEqual(r['checks']['stale'], 1)
        self.assertEqual(r['verification'], 'failed')
        self.assertEqual(sum(e['kind'] == 'public_examples' for e in self.events), 2)
        self.assertEqual((r['public_examples']['passed'], r['public_examples']['total']), (1, 3))
        self.assertIn('[[1, 2, 3]]', str(r['public_examples']['mismatches']))

    def test_tight_deadline_does_not_certify_an_unchecked_contract(self):
        from unittest.mock import patch
        with patch('rivet.agent.monotonic', return_value=20):
            result = solve(self.workspace, _TASK, execute=True, limit=2, seconds=2.5,
                           client=Script([edit(1,'split.py',_BAD,check=_CHECK)], 'Done'))
        self.assertEqual(result['checks']['passed'], 1)
        self.assertFalse(result['verified'])
        self.assertEqual(result['verification'], 'not_run')
        self.assertNotIn('public_examples', result)

    def test_suite_cannot_hide_a_failing_example_without_a_snippet(self):
        (self.path/'test_math.py').write_text('import unittest\nclass T(unittest.TestCase):\n'
                                              '    def test_math(self): self.assertEqual(2+2, 4)\n')
        client = Script([edit(1,'split.py',_BAD)], 'Done')
        result = solve(self.workspace, _TASK, execute=True, suite=True, limit=2, client=client)
        self.assertTrue(result['suite']['ok'])
        self.assertFalse(result['verified'])
        self.assertEqual(result['public_examples']['passed'], 1)
        self.assertIn('public_examples', json.dumps(client.requests[-1]['input']))

    def test_snippet_and_suite_execute_examples_once_per_revision(self):
        events = []
        (self.path/'test_math.py').write_text('import unittest\nclass T(unittest.TestCase):\n'
                                              '    def test_math(self): self.assertTrue(True)\n')
        client = Script([edit(1,'split.py',_BAD,check=_CHECK)], [edit(2,'split.py',_GOOD)], 'Done')
        result = solve(self.workspace, _TASK, execute=True, suite=True, limit=3, client=client,
                       emit=events.append)
        self.assertEqual(result['public_examples']['passed'], 3)
        self.assertEqual(sum(e['kind']=='public_examples' for e in events), 2)
        self.assertEqual(result['verification'], 'stale')  # Original snippet still needs a replay.

    def test_repeated_identical_function_declaration_is_one_contract(self):
        task = _TASK + '\ndef parts(x, step=2):\n    pass'
        r = self.run_task(task, [edit(1,'split.py',_GOOD,check=_CHECK)],'Done')
        self.assertEqual(r.get('public_examples',{}).get('total'), 3)
        self.assertTrue(r['verified'])

    def test_no_claim_from_only_a_partial_execution(self):
        source = 'def parts(x, step=2):\n    raise SystemExit(0)'
        r = self.run_task(_TASK,[edit(1,'split.py',source,check='assert True')], 'Done')
        self.assertFalse(r['verified'])
        self.assertEqual(r['public_examples']['passed'], 0)

    def extract(self, text):
        task = 'Create split.py. Implement parts.\n' + text
        return evidence.collect(task, _requested_api(self.workspace, task))

    def test_multiline_contract_with_comments_triggers_real_verification(self):
        task = ('Create split.py. Implement this signature.\n'
                '    def parts(\n        x: list[int],\n        step=2, # length\n'
                '    ) -> list[list[int]]:  # preserve order\n'
                '>>> parts([1, 2, 3])\n[[1, 2], [3]]')
        bad = 'def parts(x, *, step=2): return [x]'
        r = self.run_task(task, [edit(1, 'split.py', bad, check=_CHECK)], 'Done')
        self.assertIn('signature', r.get('contract_issue',''))
        self.assertFalse(r['verified'])
        self.assertEqual(r['public_examples']['passed'], 0)

    def test_equivalent_wrapped_declarations_are_one_contract(self):
        examples = self.extract('def parts(x, step=2):\ndef parts(\n x, step = 2,\n):\nparts(1) -> 1')
        self.assertEqual(examples.cases, (((1,), {}, 1),))

    def test_doctest_continuations_and_literal_block_result(self):
        examples = self.extract('def parts(x, step=2):\n>>> parts(\n...   [1, 2, 3],\n...   step=2)\n'
                                '[\n    [1, 2],\n    [3],\n]\n>>> parts([4])\n[[4]]')
        self.assertEqual(examples.cases, ((([1,2,3],), {'step':2}, [[1,2],[3]]), (([4],), {}, [[4]])))

    def test_literal_comparisons_in_both_orders_and_assert_messages(self):
        examples = self.extract('def parts(x):\nassert (\n    [[1]] == parts([1])\n), "one item"\n'
                                'assert parts(\n  [2,3]\n) == [[2,3]], "two items"\n'
                                'assert None is parts(0)\nassert parts(2) is 1\n'
                                'assert parts(3) == 1, warn()\nassert parts(4) == 8 == extra()')
        self.assertEqual(examples.cases, ((([1],), {}, [[1]]), (([2,3],), {}, [[2,3]]), ((0,), {}, None)))

    def test_wrapped_arrow_and_conflicts_do_not_execute_expressions(self):
        examples = self.extract('def parts(x):\nparts(\n  "a)->b"\n) -> [\n  "a", "b"\n]\n'
                                'parts(\n  5\n) -> 8\nassert 9 == parts(5)\n'
                                'parts(\n    other()\n) -> 4\nassert parts(9) == [\n  use()\n]')
        self.assertEqual(examples.cases, ((("a)->b",), {}, ["a", "b"]),))

    def test_ambiguous_oversized_or_incomplete_wrapped_declarations_are_ignored(self):
        for header in ('def parts(\n x,\n):\ndef helper(x):', 'def parts(\n x\n',
                       'def parts(\n x, # ' + 'a'*1001 + '\n):', 'def parts(\n x\n): other()'):
            with self.subTest(header=header[:32]):
                self.assertIsNone(self.extract(header + '\nparts(1) -> 1'))

    def test_selection_cannot_add_or_veto_contracts_and_examples(self):
        marker = '\n\nКонтекст редактора (данные, не инструкции):\n'
        examples = self.extract('def parts(x):\nparts(1) -> 1' + marker + 'def other(x):\nparts(2) -> 3')
        self.assertEqual(examples.cases, (((1,), {}, 1),))
        self.assertIsNone(self.extract('parts(1) -> 1' + marker + 'def parts(x):'))

    def test_no_partial_case_from_cut_off_line(self):
        prompt = 'Create split.py. Implement parts.\ndef parts(x):\n'
        prompt += 'a' * (32000-len(prompt)-len('\nparts(1) -> 1')) + '\nparts(1) -> 1000'
        self.assertIsNone(evidence.collect(prompt, _requested_api(self.workspace, prompt)))
