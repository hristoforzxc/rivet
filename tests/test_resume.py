import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from bench import study
from tools import paired


def outage(kind='rate', reason='http_429', http=429, retry=1):
    attempt = dict(http=http, failure=kind, reason=reason, retry_after=retry)
    event = dict(attempts=[attempt], completed=False, failure=kind, reason=reason, model=None,
                 sent_effort=None, effort=None, usage={}, max_output_tokens=8192)
    return dict(elapsed=1.0, files={}, api=dict(input=0, output=0, calls=1, events=[event],
                failure=kind, reason=reason), client=dict(detail='client_error', timeout=False, final=False, code=1))


def loss():
    # A client error consumes a slot. It must never re-enter the queue.
    return dict(elapsed=1.0, files={}, api=dict(input=0, output=0, calls=0, events=[], failure=None, reason=''),
                client=dict(detail='client_error', timeout=False, final=False, code=1))


class ResumeTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(tmp) / 'plan'
        self.enterContext(patch.object(study.native, 'identity', return_value={}))
        self.enterContext(patch.object(study, 'load_key', return_value='offline'))
        self.plan = study.freeze(self.root, 'calibration')
        study.audit(self.root)
        self.limits, self.waits = [], []
        self.trial = self.enterContext(patch.object(study, 'trial', return_value=loss()))

    def batch(self, root, limit):
        self.limits.append(limit)
        order = []
        def capture(row, *_):
            order.append(study._filename(row['key'], row['attempt']))
        study.run(root, limit, progress=capture)
        study.audit(root)
        return order

    def cli(self, attempts, resumes=1, launch=None, wait=None):
        from tools import resume
        out = io.StringIO()
        with (patch.object(resume, '_launch', side_effect=launch or self.batch),
              patch.object(resume, '_wait', side_effect=wait or self.waits.append),
              redirect_stdout(out), redirect_stderr(out)):
            return resume.main([str(self.root), '--attempts', str(attempts), '--resumes', str(resumes)])

    def test_cap_includes_every_attempt_and_keeps_first_loss(self):
        self.trial.side_effect = [loss(), outage(retry=83), outage(), outage(), loss(), loss()]
        self.assertEqual(self.cli(6), 3)
        self.assertEqual(self.limits, [6, 2])
        self.assertEqual(self.waits, [83])
        result, _ = paired.verify(self.root)
        self.assertEqual((result['valid'], result['infra']), (3, 3))
        first = self.plan['slots'][0]['key']
        self.assertEqual(len(list((self.root / 'scores').glob(first + '.*'))), 1)

    def test_transient_batch_can_complete_and_complete_plan_is_a_noop(self):
        self.trial.side_effect = [outage('protocol', 'response_failed', 200), outage('transport', 'http_524', 524),
                                  outage('timeout', 'upstream_timeout', None)] + [loss()] * 18
        self.assertEqual(self.cli(24), 0)
        self.assertEqual(self.cli(1), 0)
        self.assertEqual(self.limits, [24, 21])
        self.assertEqual(self.waits, [30])
        self.assertTrue(paired.verify(self.root)[0]['complete'])

    def test_hollow_stream_rate_failures_resume_with_backoff_and_consume_attempts(self):
        limited = outage('rate', 'gateway_concurrency_limit', 200, retry=34)
        limited['api']['events'][0].update(model=self.plan['model'], effort='high')
        queued = outage('rate', 'gateway_queue_full', 200)
        self.trial.side_effect = [limited, queued, limited, loss()]
        self.assertEqual(self.cli(4), 3)
        self.assertEqual(self.limits, [4, 1])
        self.assertEqual(self.waits, [34])
        result, _ = paired.verify(self.root)
        self.assertEqual(result['infra_by_reason'], {'gateway_concurrency_limit': 2, 'gateway_queue_full': 1})
        self.assertEqual(result['totals']['effort'], {})

    def test_hollow_stream_rate_failures_must_be_incomplete_and_consistent(self):
        from tools import resume
        for reason in ('gateway_concurrency_limit', 'gateway_queue_full'):
            for changes in ({'completed': True}, {'sent_effort': 'high'}, {'effort': False},
                            {'failure': 'protocol'}, {'model': 'other'}):
                api = outage('rate', reason, 200)['api']
                api['events'][0].update(changes)
                with self.subTest(reason=reason, changes=changes), self.assertRaises(ValueError):
                    resume._retry_after(api, reason)
            with self.assertRaises(ValueError):
                resume._retry_after(outage('rate', reason, 429)['api'], reason)

    def test_restart_cap_and_backoff_even_when_zero_new_valid(self):
        self.trial.return_value = outage()
        self.assertEqual(self.cli(12, 2), 3)
        self.assertEqual(self.limits, [12, 9, 6])
        self.assertEqual(self.waits, [30, 60])
        self.assertEqual(self.trial.call_count, 9)

    def test_two_workers_can_finish_one_extra_slot_after_pause(self):
        from tools import resume
        self.trial.side_effect = [outage(), outage(), outage(), loss()]
        order = self.batch(self.root, 4) + self.batch(self.root, 1)
        self.assertEqual(resume._pause(self.root, order, 2), 1)
        for sequence, jobs in [(order, 1), (order[:2] + order[3:] + order[2:3], 2)]:
            with self.subTest(jobs=jobs), self.assertRaises(ValueError):
                resume._pause(self.root, sequence, jobs)

    def test_permanent_unknown_and_contradictory_failures_never_restart(self):
        wrong = outage()
        wrong['api']['events'][0]['attempts'][0]['http'] = 401
        missing = outage()
        missing['api'].update(events=[], calls=0)
        bad_model = outage('protocol', 'response_failed', 200)
        bad_model['api']['events'][0]['model'] = 'other'
        for value in (outage('auth', 'http_401', 401), outage('quota', 'http_402', 402),
                      outage('transport', 'certificate', None), outage('protocol', 'response_effort', 200),
                      outage('transport', 'unknown', 500), wrong, missing, bad_model, outage(retry=900)):
            with self.subTest(value=value):
                self.trial.return_value = value
                self.limits.clear()
                self.assertNotEqual(self.cli(12), 0)
                self.assertEqual(self.limits, [12])
                self.assertFalse(self.waits)

    def test_refuses_unverified_paths_before_start(self):
        for name in ('checkpoint.json', 'attempts/incomplete.pending', 'frozen/bench/extra.py', 'audit.json',
                     'frozen/rivet/agent.py', 'report.md'):
            with self.subTest(name=name):
                file = self.root / name
                original = file.read_bytes() if file.exists() else None
                file.write_bytes(b'changed')
                try:
                    self.assertEqual(self.cli(2), 1)
                    self.assertEqual(self.limits, [])
                finally:
                    if original is None:
                        file.unlink()
                    else:
                        file.write_bytes(original)

    def test_interrupted_batch_or_changed_state_stops_before_next_start(self):
        self.trial.return_value = outage()
        self.assertEqual(self.cli(10, launch=lambda *_: []), 1)
        self.assertEqual(self.cli(10, launch=lambda *args: self.batch(*args)[:-1]), 1)
        self.assertFalse(self.waits)
        self.limits.clear()
        self.assertEqual(self.cli(10, wait=lambda _: (self.root / 'audit.json').unlink()), 1)
        self.assertEqual(self.limits, [10])

    def test_actual_isolated_child_uses_only_the_frozen_runner(self):
        from tools import freeze_like, resume
        from test_freeze_like import baseline
        old = self.root.with_name('synthetic')
        new = self.root.with_name('new')
        baseline(old, extra_code=f'''
def load_key(): return 'offline'
def trial(*args):
    assert sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode
    return {loss()!r}
''')
        freeze_like.freeze_like(old, new)
        order = resume._launch(new, 2)
        self.assertEqual(len(order), 2)
        self.assertEqual(set(order), {p.name for p in (new / 'scores').iterdir()})
        self.assertEqual(paired.verify(new)[0]['valid'], 2)
