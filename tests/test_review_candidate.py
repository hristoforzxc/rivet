"""A speculative reviewer must not destroy the only draft that fits the request."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest import TestCase
from unittest.mock import patch

from rivet import agent, drafts, evidence, streams
from rivet.workspace import Workspace
from test_agent import Script, call, edit, outputs
from test_function_reference import BUG, CHECK, CODE, TASK
from test_program_contracts import GOOD, PROGRAM, SCRIPT


class CandidateTests(TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.root = self.home / 'src'
        self.root.mkdir()
        self.ws = Workspace(self.root)
        self.log = []
        self.path = self.home / 'checked.json'
        self.recorder = drafts.Recorder(self.ws, self.path)
        self.emit = self.recorder.wrap(self.log.append)

    def ready(self, script=False):
        run = agent._Run(self.ws, True, self.emit, None, monotonic() + 120)
        if script:
            run.examples = streams.collect(SCRIPT, 'tally.py')
        else:
            run.examples = evidence.collect(TASK, agent._requested_api(self.ws, TASK))
        self.target = run.examples.path
        self.original = PROGRAM if script else GOOD
        self.ws.write(self.target, self.original)
        run._changed(self.target)
        self.assertTrue(run._check_examples())
        self.assertEqual(run.public_examples['passed'], 2)
        run.review_started = True
        return run

    def send(self, run, *args):
        result = run.tools(list(args), agent._tools(True))
        return outputs(dict(input=result))

    def retained(self):
        self.assertEqual(self.ws.read(self.target), self.original)
        self.assertEqual(drafts.restore(self.root, self.path).read(self.target), self.original)
        self.assertFalse((self.root / self.target).exists())
        self.assertEqual(sum(e['kind'] == 'edit' for e in self.log), 1)

    def test_regression_leaves_first_passing_draft_intact_even_on_interruption(self):
        run = self.ready()
        broken = GOOD.replace('sum(nums, start)', '0')
        result = self.send(run, edit(3, self.target, broken, check='assert False'))['call_3']
        self.assertFalse(result['ok'])
        self.assertEqual(result['candidate_examples']['passed'], 1)
        self.assertNotIn('check', result)
        self.assertIn('kept', result['error'].lower())
        self.assertTrue(run.edit_error)
        self.assertNotEqual(run.verification, 'passed')
        self.assertEqual(run.public_examples['passed'], 2)
        self.retained()

    def test_real_review_can_retry_the_rejected_change_in_place(self):
        broken = GOOD.replace('sum(nums, start)', 'sum(nums)')
        client = Script([edit(1, 'counter.py', BUG, check=CHECK)], [call(2, 'examples', code=CODE)],
                        [edit(3, 'counter.py', broken, check=CHECK)],
                        [edit(4, 'counter.py', 'nums', old='set(nums)', check=CHECK)], 'Done')
        result = agent.solve(self.ws, TASK, client=client, execute=True, limit=7, emit=self.emit)
        self.assertTrue(result['verified'], result)
        self.assertEqual(result['calls'], 5)
        self.assertEqual(outputs(client.requests[3])['call_3']['candidate_examples']['passed'], 1)
        self.assertEqual(self.ws.read('counter.py'), GOOD)
        self.assertEqual(drafts.restore(self.root, self.path).read('counter.py'), GOOD)
        self.assertEqual(sum(e['kind'] == 'edit' for e in self.log), 2)
        self.assertEqual(result['independent_examples']['passed'], result['independent_examples']['total'])

    def test_stdin_revision_is_atomic_across_intermediate_syntax_errors(self):
        run = self.ready(True)
        edits = [dict(path=self.target, old='print(sum(', new='print(BROKEN('),
                 dict(path=self.target, old='BROKEN(', new='sum(  ')]
        with patch.object(streams.Samples, 'run', autospec=True, side_effect=streams.Samples.run) as execute:
            result = self.send(run, call(2, 'edit', edits=edits))['call_2']
            self.assertTrue(result['ok'], result)
            self.assertFalse(run._check_examples())
            self.assertEqual(execute.call_count, 1)
        self.assertEqual(self.ws.read(self.target), PROGRAM.replace('sum(', 'sum(  '))
        self.assertEqual(sum(e['kind'] == 'edit' for e in self.log), 2)
        self.assertEqual(run.public_examples['passed'], 2)
        self.assertEqual(run.verification, 'not run')

    def test_conflict_in_second_replacement_does_not_checkpoint_the_first(self):
        run = self.ready()
        edits = [dict(path=self.target, old='return', new='yield'),
                 dict(path=self.target, old='missing text', new='return')]
        result = self.send(run, call(2, 'edit', edits=edits))['call_2']
        self.assertFalse(result['ok'])
        self.assertEqual(result['completed'], [])
        self.assertEqual(result['failed_index'], 1)
        self.retained()

    def test_candidate_cannot_depend_on_an_unobserved_external_edit(self):
        source = self.root / 'setting.py'
        source.write_bytes(b'n = 0')
        run = self.ready()
        real = evidence.Examples.run

        def change(examples, *args, **kwargs):
            source.write_bytes(b'n = 1')
            return real(examples, *args, **kwargs)

        with patch.object(evidence.Examples, 'run', change):
            result = self.send(run, edit(4, self.target, GOOD + '\n'))['call_4']
        self.assertFalse(result['ok'])
        self.assertFalse(run.public_examples)
        self.assertIsNone(run.checked_versions)
        self.retained()

    def test_noop_or_different_target_does_not_run_speculative_tests(self):
        run = self.ready()
        with patch.object(evidence.Examples, 'run', side_effect=AssertionError):
            self.assertTrue(self.send(run, edit(1, self.target, GOOD))['call_1']['ok'])
            self.assertTrue(self.send(run, edit(2, 'notes.txt', 'keep'))['call_2']['ok'])
        self.assertEqual(self.ws.read('notes.txt'), 'keep')
        self.assertFalse(run.public_examples)

    def test_public_api_break_is_rejected_before_the_candidate_can_run(self):
        broken = GOOD.replace('start=0', 'start=0, required=0').replace('self, nums,', 'self, nums, *,')
        client = Script([edit(1, 'counter.py', GOOD, check=CHECK)], [call(2, 'examples', code=CODE)],
                        [edit(3, 'counter.py', broken)], 'I did not change the file.',
                        'Signature change rejected. The first draft remains.')
        with patch.object(evidence.Examples, 'run', autospec=True, side_effect=evidence.Examples.run) as execute:
            result = agent.solve(self.ws, TASK, client=client, execute=True, limit=6, emit=self.emit)
        self.assertIn('signature check', outputs(client.requests[3])['call_3']['error'])
        self.assertEqual(result['calls'], 5)  # One recovery after the failed edit.
        self.assertEqual(execute.call_count, 2)  # Public cases and the independent check, both on the original.
        self.assertEqual(self.ws.read('counter.py'), GOOD)
        self.assertFalse(result['verified'])

    def test_external_save_before_review_invalidates_old_checks_without_running_new_source(self):
        run = self.ready()
        target = self.root / self.target
        target.write_bytes(b'# editor save')
        with patch.object(evidence.Examples, 'run', side_effect=AssertionError):
            reply = self.send(run, edit(2, self.target, GOOD + '\n'))['call_2']
        self.assertFalse(reply['ok'])
        self.assertIn('Project changed', reply['error'])
        self.assertFalse(run.public_examples)
        self.assertIsNone(run.checked_versions)
        self.assertEqual(self.ws.read(self.target), GOOD)
        self.assertEqual(target.read_bytes(), b'# editor save')
        self.assertEqual(sum(e['kind'] == 'edit' for e in self.log), 1)

    def test_provider_failure_after_rejecting_a_revision_keeps_the_durable_draft(self):
        self.target, self.original = 'counter.py', GOOD

        def offline(_):
            raise agent.Failure('transport', 'connection_reset')

        client = Script([edit(1, self.target, GOOD, check=CHECK)], [call(2, 'examples', code=CODE)],
                        [edit(3, self.target, GOOD.replace('sum(nums, start)', '0'))], offline)
        with self.assertRaisesRegex(agent.Failure, 'connection_reset'):
            agent.solve(self.ws, TASK, client=client, execute=True, limit=6, emit=self.emit)
        self.assertFalse(outputs(client.requests[3])['call_3']['ok'])
        self.retained()

    def test_unfinished_candidate_cannot_displace_a_working_file(self):
        run = self.ready(True)
        with patch.object(streams.Samples, 'run', return_value=dict(error='timeout', passed=0, total=2)):
            reply = self.send(run, edit(2, self.target, PROGRAM + '\n'))['call_2']
        self.assertFalse(reply['ok'])
        self.assertEqual(reply['candidate_examples']['error'], 'timeout')
        self.retained()

    def test_less_than_three_seconds_left_retains_working_file(self):
        run = self.ready()
        run.deadline = monotonic() + 2
        with patch.object(evidence.Examples, 'run', side_effect=AssertionError):
            reply = self.send(run, edit(2, self.target, GOOD + '\n'))['call_2']
        self.assertFalse(reply['ok'])
        self.assertIn('Insufficient time', reply['error'])
        self.retained()

    def test_cancellation_between_examples_and_publication_preserves_checkpoint(self):
        from threading import Event
        run = self.ready()
        run.cancel = Event()
        real = evidence.Examples.run

        def cancel(*args, **kwargs):
            report = real(*args, **kwargs)
            run.cancel.set()
            return report

        with patch.object(evidence.Examples, 'run', cancel), self.assertRaises(agent.Failure):
            self.send(run, edit(2, self.target, GOOD + '\n'))
        self.retained()

    def test_normal_edit_still_supports_incomplete_work(self):
        run = self.ready()
        run.review_started = False
        broken = GOOD.replace('return', 'break')
        self.assertTrue(self.send(run, edit(1, self.target, broken))['call_1']['ok'])
        self.assertEqual(self.ws.read(self.target), broken)
        self.assertFalse(run.public_examples)
