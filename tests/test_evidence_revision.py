"""A check, its public examples and a generalization probe must refer to the same files."""
from pathlib import Path
import tempfile
from time import monotonic
import unittest
from unittest.mock import patch

from rivet import agent, streams
from rivet.workspace import Workspace
from test_agent import Script, call, edit
from test_blind_cases import GOOD, CHECK as MERGE_CHECK, PREDICTION, TASK, challenge
from test_program_contracts import SCRIPT
from test_script_reference import CHECK, REF, SOURCE


class EvidenceRevisionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.ws = Workspace(self.root)
        self.dep = self.root / 'config.py'
        self.dep.write_bytes(b'n = 1')
        self.log = []
        self.run = agent._Run(self.ws, True, self.log.append, None, monotonic() + 60)

    def modify(self):
        self.dep.write_bytes(b'n = 2')

    def test_edit_during_public_examples_invalidates_the_original_snippet(self):
        run = self.run
        self.ws.write('tally.py', SOURCE)
        run._changed('tally.py')
        run.examples = streams.collect(SCRIPT, 'tally.py')
        original = streams.Samples.run

        def changing(samples, *args, **kwargs):
            self.modify()
            return original(samples, *args, **kwargs)

        with patch.object(streams.Samples, 'run', changing):
            reply = run._check(CHECK)
        self.assertTrue(reply['ok'])
        self.assertTrue(reply['stale'])
        self.assertEqual(reply['stale_checks'], 1)
        self.assertNotIn('public_examples', reply)
        self.assertEqual(run.public_examples['passed'], 2)
        self.assertEqual(run.verification, 'stale after edit')
        self.assertTrue(run._check(CHECK)['ok'])
        self.assertEqual(run.verification, 'passed')

    def test_editor_save_while_draining_stale_probes_does_not_certify_old_passes(self):
        run = self.run
        self.assertTrue(run._check('from config import n\nassert n == 1')['ok'])
        self.ws.write('notes.txt', 'New draft')
        run._changed('notes.txt')
        actual = self.ws.check

        def changing(source, **kwargs):
            if 'config' in source:
                self.modify()
            return actual(source, **kwargs)

        with patch.object(self.ws, 'check', changing):
            reply = run._check('assert 1 + 2 == 3')
        self.assertTrue(reply['stale'])
        self.assertEqual(reply['stale_checks'], 1)
        self.assertEqual(reply['unresolved_checks'], 1)
        self.assertEqual(run.check_summary()['regressions'], 1)
        self.assertEqual(run.verification, 'failed')
        self.assertFalse(run.conflicting_checks)

    def test_blind_function_examples_check_dependency_versions(self):
        def change_and_predict(_):
            self.modify()
            return [challenge(PREDICTION)]

        client = Script([edit(1, 'values.py', GOOD, check=MERGE_CHECK)], change_and_predict, 'Review', 'Report')
        result = agent.solve(self.ws, TASK, client=client, execute=True, limit=7, emit=self.log.append)
        self.assertIn('workspace_changed', [e['kind'] for e in self.log])
        self.assertEqual(result['independent_examples']['passed'], 1)
        self.assertEqual(result['verification'], 'stale')
        self.assertEqual(result['checks']['stale'], 1)
        self.assertFalse(result['verified'])

    def test_script_probe_detects_new_version_without_marking_it_verified(self):
        def change_and_predict(_):
            self.modify()
            return [call(2, 'examples', code=REF, inputs=['3 3 2'])]

        client = Script([edit(1, 'tally.py', SOURCE, check=CHECK)], change_and_predict, 'Review', 'Report')
        result = agent.solve(self.ws, SCRIPT, client=client, execute=True, limit=7, emit=self.log.append)
        self.assertEqual(result['independent_examples']['passed'], 1)
        self.assertTrue(result['independent_examples']['advisory'])
        self.assertNotIn('public_examples', result)
        self.assertEqual(result['verification'], 'stale')
        self.assertEqual(result['checks']['stale'], 1)
        self.assertFalse(result['verified'])

    def test_incorrect_new_case_cannot_fail_a_valid_program(self):
        correct = SOURCE.replace('return 0', 'return values[0]')
        bad = REF.replace('return str(', 'return "0" if data.strip() == "5" else str(')
        client = Script([edit(1, 'tally.py', correct, check=CHECK)],
                        [call(2, 'examples', code=bad, inputs=['5'])], 'Reference is wrong')
        result = agent.solve(self.ws, SCRIPT, execute=True, client=client)
        self.assertTrue(result['verified'])
        self.assertEqual(result['independent_examples']['passed'], 0)
        self.assertEqual(result['independent_examples']['mismatches'][0]['actual'], '5')
        self.assertEqual(result['checks']['failed'], 0)
        self.assertEqual(result['calls'], 3)

    def test_observe_can_invalidate_but_cannot_certify(self):
        run = self.run
        run._check('from config import n\nassert n == 1')
        self.modify()
        observed = run._dispatch('observe', {'code': 'from config import n\nprint(n)'}, None)
        self.assertEqual(observed['output'].strip(), '2')
        self.assertEqual(run.verification, 'stale after edit')
        self.assertEqual(run.check_summary()['passed'], 0)
        self.assertEqual(run.check_summary()['stale'], 1)
