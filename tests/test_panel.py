"""Exercise the comparison journal without sending requests or loading any test sets."""

from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from bench import panel, panel_plan as plan, panel_trial as trial, study
from bench.panel_journal import Journal
from bench.questions import Question, Questions
from rivet import provider


def event(output=provider.OUTPUT_TOKENS):
    return dict(attempts=[dict(http=200, elapsed=1.0)], failure=None, completed=True, reason='',
                tool_calls=0, model=provider.MODEL, sent_effort=None, effort='medium', max_output_tokens=output,
                usage=dict(input_tokens=20, output_tokens=4, input_tokens_details={'cached_tokens': 8}))


def response(text='B', *, failure=False):
    api = dict(events=[event()], calls=1, input=20, output=4, failure=None, reason='')
    client = dict(final=True, code=0, detail='', timeout=False)
    if failure:
        api.update(failure='rate', reason='gateway_queue_full')
        client.update(final=False, code=1, detail='client_error')
    return dict(api=api, client=client, files={}, reply=text, elapsed=1.25, images=0)


def judge_result(verdict='A'):
    return dict(event=event(plan.JUDGE['output']), utc=plan.now(), elapsed=2, reply=verdict or 'unreadable',
                verdict=verdict, failure=None if verdict else 'protocol', reason='' if verdict else 'invalid_verdict')


class JournalTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name in plan.FOLDERS:
            (self.root / name).mkdir()
        self.enterContext(redirect_stdout(io.StringIO()))
        self.keys = self.enterContext(patch.object(panel, 'credential', return_value='fixture'))
        self.capture = self.enterContext(patch.object(trial, 'capture', return_value=response()))
        self.grader = self.enterContext(patch.object(trial, 'call_judge', return_value=judge_result()))
        self.prepare('mmlu')

    def prepare(self, *suites, clients=2, max_attempts=3):
        questions = Questions.__new__(Questions)
        questions.aa_grader = 'Question={question} Reference={target} Submitted={predicted_answer}'
        rows = {}
        slots = []
        for i, suite in enumerate(suites, 1):
            name = f'{suite}-{i}'
            rows[name] = Question(suite, name, 'dev', 'Choose', 'B', raw_question='Which?')
            for p in plan.PRODUCTS[:clients]:
                slots.append(dict(task=name, key=f'{name}.{p}', suite=suite, product=p))
        self.inv = SimpleNamespace(rows=rows, questions=questions)
        self.plan = study._seal(dict(slots=slots, max_attempts=max_attempts))
        self.j = self.restore()

    def restore(self, repair=False):
        return Journal(self.root, self.plan, self.inv, repair=repair)

    def run_stage(self, *, limit=None, ceiling=None, judge=False):
        return panel.run(self.j, limit=limit, ceiling=ceiling, ask=False, judge=judge)

    def only(self, folder):
        path, = (self.root / folder).glob('*.json')
        return path

    def test_full_journal_blinded_dedup_and_replay(self):
        self.prepare('mmlu', 'aa')
        self.assertTrue(self.run_stage())
        self.assertEqual(self.capture.call_count, 4)
        snapshot = panel.status(self.j)
        self.assertEqual(snapshot['scored'], 2)
        self.assertEqual(snapshot['matched_tasks'], 1)
        self.assertEqual(snapshot['remaining_grader_requests'], 1)
        panel.score(self.j)
        self.assertEqual(len(self.j.grades), 2)
        self.assertTrue(self.run_stage(judge=True))
        self.assertEqual(self.grader.call_count, 1)
        body = self.grader.call_args.args[1]
        self.assertNotIn('tools', body)
        self.assertNotIn('rivet', json.dumps(body))
        self.assertNotIn('freehand', json.dumps(body))
        panel.score(self.j)
        self.assertTrue(panel.status(self.j)['complete'])
        self.assertEqual(panel.status(self.j)['matched_tasks'], 2)
        self.assertEqual(self.j.verify(replay=True), self.restore().verify(replay=True))
        self.assertEqual(panel.status(self.j), panel.status(self.restore()))
        self.assertTrue(self.run_stage(judge=True))
        self.assertTrue(self.run_stage())
        self.assertEqual(self.keys.call_count, 2)

    def test_first_result_is_locked_even_if_wrong_and_infra_spend_survives(self):
        self.capture.side_effect = [response(failure=True), response('C'), response('B')]
        self.assertTrue(self.run_stage(limit=2))
        self.j = self.restore()
        self.assertEqual(self.j.next_slot()['product'], 'rivet')
        self.run_stage()
        self.assertEqual([r['attempt'] for r in self.j.rows], [1, 1, 2])
        self.assertEqual([r['result']['points'] for r in self.j.grades.values()], [0, 1])
        totals = panel.status(self.j)
        self.assertEqual(totals['agent_usage']['input'], 60)
        self.assertEqual(totals['infra'], 1)
        self.assertEqual(totals['estimated_usd'], 3 * (20*20 - 19*8 + 80*4) / 4e6)
        self.restore().verify(replay=True)
        with self.assertRaises(ValueError):
            self.j.score(self.j.rows[0])
        with self.assertRaises(ValueError):
            self.j.score(self.j.rows[1])

    def test_no_credential_or_reservation_after_cost_stop(self):
        self.run_stage(ceiling=0.00001)
        self.assertEqual(self.capture.call_count, 1)
        self.j = self.restore()
        self.run_stage(ceiling=0.00001)
        self.assertEqual(self.capture.call_count, 1)
        self.assertEqual(self.keys.call_count, 1)
        self.assertEqual(len(self.j.rows), 1)

    def test_early_rate_stop_and_exhaustion_keep_incomplete_tasks_visible(self):
        self.prepare('mmlu', clients=1, max_attempts=3)
        self.capture.return_value = response(failure=True)
        self.assertFalse(self.run_stage())
        self.assertEqual(self.capture.call_count, 3)
        self.j = self.restore()
        self.assertIsNone(self.j.next_slot())
        self.assertFalse(panel.status(self.j)['complete'])
        self.assertEqual(panel.status(self.j)['exhausted'], 1)
        self.assertFalse(self.j.verify()['complete'])

    def test_retries_rotate_in_prescribed_blocks_and_skip_scored_misses(self):
        self.prepare('mmlu', 'mmlu', 'mmlu', clients=2, max_attempts=4)
        self.plan = study._seal(dict(slots=self.plan['slots'], max_attempts=4,
                                     attempts_per_block=2, retry_block_tasks=2))
        self.j = self.restore()
        infra = response(failure=True)
        self.capture.side_effect = [infra, response('C'), response(), response(), infra, response(), response(), response()]
        for _ in range(8):
            self.run_stage(limit=1)
            self.j = self.restore()
        self.assertEqual([r['key'] for r in self.j.rows], ['mmlu-1.rivet', 'mmlu-1.freehand', 'mmlu-2.rivet',
                          'mmlu-2.freehand', 'mmlu-1.rivet', 'mmlu-3.rivet', 'mmlu-3.freehand', 'mmlu-1.rivet'])
        self.assertIsNone(self.j.next_slot())
        self.assertFalse(self.j.grades['mmlu-1.freehand']['result']['passed'])
        self.assertTrue(self.j.verify()['complete'])

    def test_interruption_after_reservation_is_not_a_success(self):
        self.capture.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.run_stage()
        with self.assertRaisesRegex(ValueError, 'Missing submission'):
            self.restore()
        self.j = self.restore(repair=True)
        self.assertEqual(panel.status(self.j)['interrupted'], 1)
        self.capture.side_effect = None
        self.run_stage()
        self.assertEqual([r['attempt'] for r in self.j.rows], [1, 1, 2])
        self.assertTrue(self.restore().verify()['complete'])

    def test_missing_historical_submission_cannot_be_repaired_by_relabeling(self):
        self.run_stage()
        path = self.root / 'attempts' / 'mmlu-1.rivet.01.json'
        path.unlink()
        with self.assertRaisesRegex(ValueError, 'historical'):
            self.restore(repair=True)
        self.assertFalse(path.exists())

    def test_pending_publication_recovers_but_conflicts_and_truncation_stop(self):
        self.run_stage(limit=1)
        path = self.only('attempts')
        raw = path.read_bytes()
        pending = path.with_suffix('.pending')
        path.rename(pending)
        with self.assertRaisesRegex(ValueError, 'Uncommitted'):
            self.restore()
        self.assertEqual(len(self.restore(repair=True).accepted), 1)
        self.assertEqual(path.read_bytes(), raw)
        os.link(path, pending)
        self.restore(repair=True)
        self.assertFalse(pending.exists())
        pending.write_bytes(study._bytes(study._seal(dict(abc=1))) + b'\n')
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            self.restore(repair=True)
        pending.write_bytes(b'{')
        with self.assertRaises(ValueError):
            self.restore(repair=True)

    def test_inconsistent_attempts_and_chain_are_rejected(self):
        self.run_stage(limit=1)
        path = self.only('attempts')
        raw = path.read_bytes()
        path.write_bytes(raw.replace(b'"reply":"B"', b'"reply":"A"'))
        with self.assertRaisesRegex(ValueError, 'Checksum'):
            self.restore()
        path.write_bytes(raw.replace(b'"reply":"B"', b'"reply":"B","reply":"B"'))
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            self.restore()
        path.write_bytes(raw)
        reservation = self.only('reservations')
        data = study._read(reservation)
        del data['id']
        data['previous'] = 'x' * 64
        study._write(reservation, study._seal(data), replace=True)
        with self.assertRaisesRegex(ValueError, 'chain'):
            self.restore()

    def test_replay_detects_a_resealed_but_incorrect_verdict(self):
        self.run_stage(limit=1)
        path = self.only('scores')
        data = study._read(path)
        del data['id']
        data['result'] = dict(passed=False, points=0)
        study._write(path, study._seal(data), replace=True)
        with self.assertRaisesRegex(ValueError, 'Verdict changed'):
            self.restore().verify()

    def test_judge_retries_malformed_answers_and_charges_each_call(self):
        self.prepare('aa')
        self.run_stage()
        self.grader.side_effect = [judge_result(None), judge_result('B')]
        self.run_stage(judge=True, limit=1)
        self.j = self.restore()
        self.assertEqual(len(self.j.judges), 0)
        panel.score(self.j)
        self.assertFalse(self.j.grades)
        self.run_stage(judge=True)
        panel.score(self.j)
        self.assertEqual(panel.status(self.j)['judge_usage']['calls'], 2)
        self.assertEqual([g['result']['points'] for g in self.j.grades.values()], [-1, -1])
        self.assertTrue(self.restore().verify()['complete'])

    def test_judge_interruption_has_no_verdict_or_phantom_tokens(self):
        self.prepare('aa')
        self.run_stage()
        self.grader.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.run_stage(judge=True)
        with self.assertRaisesRegex(ValueError, 'Missing judge response'):
            self.restore()
        self.j = self.restore(repair=True)
        self.assertEqual(panel.status(self.j)['grader_interruptions'], 1)
        self.assertFalse(self.j.judges)
        self.grader.side_effect = None
        self.run_stage(judge=True)
        panel.score(self.j)
        self.assertEqual(panel.status(self.j)['judge_usage']['calls'], 1)
        self.assertTrue(self.restore().verify()['complete'])

    def test_blind_request_may_not_be_reassigned(self):
        self.prepare('aa')
        self.run_stage()
        self.run_stage(judge=True)
        path = self.only('judges')
        data = study._read(path)
        del data['id']
        data['request'] = 'a' * 64
        study._write(path, study._seal(data), replace=True)
        with self.assertRaisesRegex(ValueError, 'Wrong judge request'):
            self.restore()

    def test_grades_require_observed_usage_and_the_image(self):
        row = dict(response(), suite='charxiv')
        with self.assertRaisesRegex(ValueError, 'Image missing'):
            trial.classify(row)
        row.update(images=1)
        self.assertEqual(trial.classify(row)[0], 'score')
        row['api']['events'][0]['completed'] = False
        with self.assertRaisesRegex(ValueError, 'completion evidence'):
            trial.classify(row)

    def test_file_deadline_snapshot_is_frozen_and_grader_error_is_recoverable(self):
        self.prepare('lcb', clients=1)
        row = response('')
        row['files'] = {'solution.py': 'print(5)'}
        row['client'].update(code=124, timeout=True, final=False, detail='deadline')
        self.inv.lcb = 'independent-test-input'
        self.capture.return_value = row
        self.run_stage()
        self.assertFalse(self.j.grades)
        with patch.object(trial.coding_eval, 'grade', side_effect=OSError('interrupted')):
            with self.assertRaises(OSError):
                panel.score(self.j)
        self.j = self.restore()
        good = dict(passed=True, reason='', tests=3, evaluated=3, elapsed=1.2)
        with patch.object(trial.coding_eval, 'grade', return_value=good) as evaluate:
            panel.score(self.j)
            self.assertTrue(self.restore().verify()['complete'])
            self.assertEqual(evaluate.call_count, 1)
            good['elapsed'] = 2.2
            self.assertTrue(self.restore().verify(replay=True)['complete'])
            self.assertEqual(evaluate.call_count, 2)
        self.assertEqual(self.capture.call_count, 1)


class MetricsAndPlan(unittest.TestCase):
    def test_williams_order_and_unique_ids(self):
        group = [SimpleNamespace(id=str(i)) for i in range(10)]
        slots = plan.schedule({'aa': group})
        self.assertEqual(len(slots), 50)
        rows = [[s['product'] for s in slots[i:i+5]] for i in range(0, 50, 5)]
        for col in zip(*rows):
            self.assertEqual(Counter(col), {name: 2 for name in plan.PRODUCTS})
        pairs = Counter(pair for row in rows for pair in zip(row, row[1:]))
        self.assertEqual(len(pairs), 20)
        self.assertEqual(set(pairs.values()), {2})
        with self.assertRaises(ValueError):
            plan.schedule({'aa': group, 'mmlu': group})

    def test_cache_uncertainty_and_queue_refusals_are_explicit(self):
        a, b = event(), event()
        del a['usage']['input_tokens_details']
        b['usage'] = {}
        b['attempts'].append({'queue_refusal': True})
        totals = panel.accounting([a, b])
        self.assertEqual((totals['input'], totals['output'], totals['cached']), (20, 4, 0))
        self.assertEqual((totals['missing_cache'], totals['missing_usage'], totals['queue_refusals']), (2, 1, 1))
        self.assertEqual((totals['calls'], totals['requests']), (2, 3))
        for cached in (-1, True, 21):
            bad = deepcopy(a)
            bad['usage']['input_tokens_details'] = {'cached_tokens': cached}
            with self.assertRaises(ValueError):
                panel.accounting([bad])

    def test_judge_syntax_and_type(self):
        self.assertEqual(trial.parse_verdict('aa', ' C\n'), 'C')
        for invalid in ('AA', 'Correct', 'A.', 'A or B'):
            with self.assertRaises(ValueError):
                trial.parse_verdict('aa', invalid)
        self.assertEqual(trial.parse_verdict('charxiv', '{"extract_answer":"2","score":1}'), 1)
        self.assertEqual(trial.parse_verdict('charxiv', '{"extracted_answer":"3","score":0}'), 0)
        with self.assertRaises(ValueError):
            trial.parse_verdict('charxiv', '{"extracted_answer":"3","extract_answer":"2","score":1}')
        for invalid in ('{"score":1}', '{"extract_answer":0,"score":true}',
                        '{"extract_answer":"2","score":1,"score":0}', '{"extract_answer":2,"score":0.0}'):
            with self.assertRaises(ValueError):
                trial.parse_verdict('charxiv', invalid)

    def test_invalid_limits_fail_before_any_inference(self):
        with patch.object(panel, 'credential', side_effect=AssertionError), redirect_stdout(io.StringIO()):
            from contextlib import redirect_stderr
            with redirect_stderr(io.StringIO()):
                for arg, value in [('--ceiling', 'nan'), ('--ceiling', '0'), ('--limit', '0'), ('--limit', '-1')]:
                    with self.assertRaises(SystemExit):
                        panel.main(['run', 'empty', '--data', '.', arg, value])
