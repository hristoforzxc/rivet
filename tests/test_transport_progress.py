"""Completed empty responses consume a real turn but must never replay a tool."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rivet.agent import solve
from rivet.provider import Failure
from rivet.workspace import Workspace
from test_agent import Script, call, edit, outputs


class ProgressTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ws = Workspace(self.root)

    def test_single_empty_completion_after_tool_is_recoverable_without_second_execution(self):
        for empty in ([], [{'type':'reasoning', 'summary':[]}], '   '):
            with self.subTest(empty=empty):
                script = Script([edit(1, 'out.py', 'value=42', check='from out import value\nassert value == 42')], empty, 'Ready')
                events = []
                result = solve(Workspace(self.root), 'Create out.py.', execute=True, client=script, limit=3, emit=events.append)
                self.assertEqual([result[k] for k in ('calls','input','output','answer','verified')], [3,57,21,'Ready',True])
                self.assertEqual(sum(e['kind']=='edit' for e in events), 1)
                self.assertEqual(sum(e['kind']=='check_passed' for e in events), 1)
                self.assertEqual(outputs(script.requests[-1]), outputs(script.requests[-2]))
                self.assertEqual(script.requests[-1]['tool_choice'], 'none')
                self.assertFalse((self.root/'out.py').exists())

    def test_no_recovery_of_corrupt_responses_refusals_or_repeated_empty_results(self):
        invalid = ([{'type': 'function_call', 'arguments':'{}'}], [{'type':'message', 'content':[None]}],
                   [{'type':'message', 'content':[{'type':'refusal','refusal':''}]}],
                   [{'type':'unknown_event'}], [None])
        for broken in invalid:
            with self.subTest(broken=broken):
                script = Script([call(1,'files', query='')], broken, 'must not be returned')
                with self.assertRaises(Failure):
                    solve(self.ws, 'inspect', client=script, limit=5)
                self.assertEqual(len(script.requests), 2)
        for limit, turns in [(2, 2), (5, 3)]:
            script = Script([call(1,'files', query='')], [], [], 'must not be returned')
            with self.assertRaises(Failure) as raised:
                solve(self.ws, 'inspect', client=script, limit=limit)
            self.assertEqual(raised.exception.reason, 'empty_answer')
            self.assertEqual(len(script.requests), turns)

    def test_empty_challenge_preserves_review_and_does_not_grant_an_extra_probe(self):
        script = Script([edit(1,'letters.py','def first(s): return s[0]',check="from letters import first\nassert first('ar') == 'a'")],[], 'Done')
        result = solve(self.ws, 'Implement letters.first.', client=script, execute=True,limit=7)
        self.assertEqual(result['calls'],3)
        self.assertEqual([t['name'] for t in script.requests[1]['tools']], ['observe'])
        self.assertIn('edit',[t['name'] for t in script.requests[2]['tools']])
        self.assertIn('return s[0]', json.dumps(script.requests[2]['input']))

    def test_empty_first_turn_and_empty_last_turn_remain_failures(self):
        script = Script([], 'unsolicited')
        with self.assertRaises(Failure):
            solve(self.ws, 'inspect', client=script, limit=2)
        self.assertEqual(len(script.requests), 1)

    def test_unchanged_deadline_and_prior_check_evidence_on_recovery(self):
        now = 0
        def empty(body):
            nonlocal now
            now = 95
            return []
        script = Script([call(1,'files',query='')], empty, 'ok')
        with patch('rivet.agent.monotonic', lambda: now):
            reply = solve(self.ws,'inspect', client=script, limit=3, seconds=100)
        self.assertEqual(reply['calls'], 3)
        self.assertEqual(script.timeouts,[100,100,5])

    def test_pending_named_data_file_cannot_be_forgotten_after_observation(self):
        script = Script([call(1,'observe',code='print(6*7)')], 'answer is 42',
                        [call(3,'generate',path='values.json',code="open('values.json','w').write('42')",
                              check="assert open('values.json').read()=='42'")], 'ready')
        reply = solve(self.ws,'Calculate six times seven. Write values.json.',client=script, limit=4, execute=True)
        self.assertEqual(reply['calls'],4)
        self.assertEqual(self.ws.read('values.json'),'42')
        self.assertTrue(reply['verified'])
        self.assertIn('values.json',script.requests[2]['instructions'])

