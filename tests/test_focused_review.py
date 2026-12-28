"""One concise review after successful differential tests. All other paths stay diagnostic."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rivet import agent
from rivet.workspace import Workspace
from test_agent import Script, call, edit, outputs
from test_function_reference import TASK, GOOD, CODE, CHECK
from test_script_reference import SCRIPT, SOURCE, REF, CHECK as SCRIPT_CHECK


class FocusedReviewTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))

    def run_flow(self, *, source=GOOD, check=CHECK, ref=CODE, actions=('Done',), script=False):
        task, path, probe = TASK, 'counter.py', dict(code=ref)
        if script:
            task, path = SCRIPT, 'tally.py'
            probe = dict(code=REF, inputs=['1 2 3', '3', '4 5 6'])
        client = Script([edit(1, path, source, check=check)], [call(2, 'examples', **probe)], *actions)
        events = []
        ws = Workspace(self.home)
        result = agent.solve(ws, task, execute=True, client=client, emit=events.append)
        return ws, client.requests, result, [e['kind'] for e in events]

    def test_only_successful_independent_round_is_replaced(self):
        for script in (False, True):
            with self.subTest(script=script):
                args = dict(script=script, source=SOURCE.replace('return 0', 'return values[0]'),
                            check=SCRIPT_CHECK) if script else dict(source=GOOD)
                _, calls, result, events = self.run_flow(**args)
                self.assertEqual(events.count('focused_review'), 1)
                reviewer = calls[-1]
                self.assertEqual({t['name'] for t in reviewer['tools']}, {'edit', 'check', 'observe'})
                snapshot, task = reviewer['input']
                self.assertEqual(task, calls[0]['input'][-1])
                self.assertEqual(task, calls[1]['input'][0])
                data = json.loads(snapshot['content'].split('\n', 1)[1])
                self.assertEqual(list(data['contents'].values()), [args['source']])
                self.assertEqual(data['independent_examples'], result['independent_examples'])
                self.assertEqual(data['public_examples'], result['public_examples'])
                self.assertTrue(data['passing_assertions'])
                self.assertIn('advisory', reviewer['instructions'])
                self.assertNotIn('def reference', str(reviewer))
                with patch.object(agent._Run, 'focused_review', return_value=False):
                    _, control, original, _ = self.run_flow(**args)
                self.assertEqual(result, original)
                self.assertEqual(control[0]['input'], calls[0]['input'])
                self.assertEqual(control[1], calls[1])
                self.assertLess(len(json.dumps(reviewer)), len(json.dumps(control[-1])) * .7)

    def test_an_advisory_disagreement_or_changed_input_keeps_the_full_record(self):
        wrong = CODE.replace('for n in nums:', 'for n in set(nums):')
        for changes in (dict(ref=wrong), dict(source=GOOD.replace('return sum(nums, start)',
                                                               'n = sum(nums, start); nums.clear(); return n')),
                        dict(ref=CODE.replace('return start', 'return start + 1'))):
            with self.subTest(changes=changes):
                _, calls, _, events = self.run_flow(**changes)
                self.assertNotIn('focused_review', events)
                self.assertIn('call_2', outputs(calls[-1]))
                self.assertIn('def reference', str(calls[-1]))

    def test_adjacent_files_still_get_full_navigation(self):
        (self.home / 'README.md').write_text('One file already exists.')
        _, calls, _, events = self.run_flow()
        self.assertNotIn('focused_review', events)
        self.assertIn('read', {tool['name'] for tool in calls[-1]['tools']})
        self.assertIn('call_2', outputs(calls[-1]))

    def test_a_new_counterexample_can_still_trigger_repair_and_replay(self):
        source = GOOD.replace('return sum(nums, start)', 'return sum(nums, start) if len(nums) != 3 else 0')
        check = 'from counter import Tally\nassert Tally().total([1, 2, 3]) == 6'
        actions = ([call(3, 'observe', code=check)], [edit(4, 'counter.py', GOOD, check=check)], 'Fixed')
        ws, calls, result, events = self.run_flow(source=source, actions=actions)
        self.assertEqual(events.count('focused_review'), 1)
        self.assertFalse(outputs(calls[3])['call_3']['ok'])
        self.assertIn('read', {tool['name'] for tool in calls[3]['tools']})
        self.assertEqual(ws.read('counter.py'), GOOD)
        self.assertEqual(result['checks']['passed'], 2)
        self.assertEqual(result['independent_examples']['passed'], 3)
        self.assertTrue(result['verified'])
