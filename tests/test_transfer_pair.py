"""Exercise six-suite freeze, real journal, grading, public replay and paired statistics offline."""

from contextlib import redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from bench import coding_eval, native, panel, panel_trial, questions, study
from bench.panel_journal import Journal
from tests.test_panel import judge_result, response
from tools import reasoning_eval, reasoning_pair, transfer_pair as pair, transfer_split as split


def _sample():
    groups = {}
    for suite, size in split.COUNTS.items():
        rows = []
        for i in range(size):
            task = f'{suite}-{i}'
            label = {'mmlu': 'B', 'aime': 42, 'ifeval': {'key': i}}.get(suite, 'private reference')
            image = f'image {i}'.encode() if suite == 'charxiv' else None
            rows.append(questions.Question(suite, task, '1', 'private question ' + task, label, image, task))
        groups[suite] = rows
    corpus = questions.Questions.__new__(questions.Questions)
    corpus.aa_grader = '{question} {target} {predicted_answer}'
    corpus.chart = SimpleNamespace(REASONING_GRADING_INST={1: '<|question|> <|ground_truth|> <|response|>'},
                                   REASONING_GRADING_PREFIX='chart ')
    corpus.ifeval = SimpleNamespace(InputExample=dict, test_instruction_following_strict=lambda example, answers:
                                   SimpleNamespace(follow_all_instructions=True, follow_instruction_list=[True, True]))
    metadata = [dict(id=q.id, public=1, private=2) for q in groups['lcb']]
    return corpus, groups, metadata


def _capture(inv, slot, token):
    suite = slot['suite']
    text = {'lcb': '', 'aime': '42', 'mmlu': 'B' if slot['product'] == 'rivet' else 'C'}.get(suite, 'private guess')
    if suite == 'aa' and slot['product'] == 'freehand':
        text = 'private abstention'
    files = {'solution.py': 'print(42)'} if suite == 'lcb' else {}
    return dict(response(text), files=files, images=int(suite == 'charxiv'), elapsed=0.0)


def _judge(suite, body, token):
    if suite == 'charxiv':
        return dict(judge_result(1), reply='{"score":1,"extract_answer":"private text"}')
    return judge_result('C' if 'abstention' in body['input'][0]['content'] else 'B')


class TransferJournal(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root, self.dest = self.tmp / 'private', self.tmp / 'export'
        lock = self.tmp / 'engine.json'
        study._write(lock, reasoning_eval.manifest())
        corpus, groups, metadata = _sample()
        selection = split.protocol(groups, metadata)
        deps = study._read(split.BASE)['dependencies']
        peer = dict(version=native._VERSIONS['freehand'], sha256='f' * 64, source_sha256='4' * 64, path='private')
        runtime = SimpleNamespace(platform='win32', executable=sys.executable, modules=sys.modules)
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.object(pair, 'sys', runtime))
        self.enterContext(patch.object(pair, 'sampling', return_value=selection))
        self.enterContext(patch.object(split, 'draw', return_value=(corpus, groups, metadata)))
        self.enterContext(patch.object(reasoning_pair, 'LOCK', lock))
        self.enterContext(patch.object(native, 'identity', return_value={'freehand': peer}))
        self.version = self.enterContext(patch.object(pair, 'version', side_effect=deps.__getitem__))
        self.keys = self.enterContext(patch.object(panel, 'credential', return_value='private token'))
        self.capture = self.enterContext(patch.object(panel_trial, 'capture', side_effect=_capture))
        self.judge = self.enterContext(patch.object(panel_trial, 'call_judge', side_effect=_judge))
        self.grade = self.enterContext(patch.object(coding_eval, 'grade', return_value=dict(
            passed=True, reason='', tests=3, evaluated=3, elapsed=1.2)))
        self.assertEqual(pair.freeze(self.root, self.tmp)['planned'], 152)
        self.plan, self.inv = pair.load(self.root, self.tmp, live=True)
        self.j = Journal(self.root, self.plan, self.inv)

    def test_six_suite_replay_binary_holm_and_signed_index(self):
        self.assertTrue(panel.run(self.j, ask=False, limit=None, ceiling=1))
        self.assertEqual(self.capture.call_count, 152)
        self.assertEqual(panel.status(self.j)['remaining_grader_requests'], 32)
        args = [str(self.root), '--data', str(self.tmp)]
        self.assertEqual(pair.main(['judge', *args, '--ceiling', '1']), 0)
        self.assertEqual(self.judge.call_count, 32)  # 8 identical chart replies and 24 distinct AA replies
        for call in self.judge.call_args_list:
            text = call.args[1]['input'][0]['content']
            self.assertNotIn('rivet', text)
            self.assertNotIn('freehand', text)
        restored = Journal(self.root, self.plan, self.inv)
        self.assertTrue(restored.verify(replay=True)['complete'])
        stats = pair.export(restored, self.dest)
        self.assertEqual(stats, pair.summary(pair.read_public(self.dest)))
        self.assertEqual(stats['matched'], 76)
        self.assertEqual(stats['products']['rivet']['total'], 64)
        self.assertEqual(stats['products']['rivet']['macro'], 100)
        self.assertEqual(stats['products']['freehand']['macro'], 80)
        self.assertEqual(stats['products']['freehand']['correct'], 50)
        signed = stats['suites']['aa']
        self.assertEqual(signed['products']['rivet']['score'], -100)
        self.assertEqual(signed['products']['freehand']['grades'], {'C': 12})
        self.assertEqual(signed['delta'], -100)
        self.assertEqual(signed['losses'], 12)
        self.assertNotIn('exact_p', signed)
        self.assertEqual(stats['suites']['mmlu']['exact_p'], 2 / (2 ** 14))
        self.assertEqual(stats['suites']['mmlu']['holm_p'], 10 / (2 ** 14))
        self.assertEqual(stats['suites']['lcb']['holm_p'], 1)
        self.assertEqual(self.grade.call_count, 3 * 24)
        for path in self.dest.iterdir():
            self.assertNotIn(b'private ', path.read_bytes())
            self.assertNotIn(b'print(42)', path.read_bytes())
        self.assertEqual(pair.main(['report', str(self.dest)]), 0)
        with self.assertRaisesRegex(ValueError, 'new export'):
            pair.export(restored, self.dest)
        path = self.dest / 'judges.jsonl'
        path.write_bytes(path.read_bytes().replace(b'"verdict":"B"', b'"verdict":"A"', 1))
        with self.assertRaisesRegex(ValueError, 'checksum'):
            pair.read_public(self.dest)

    def test_partial_journal_excludes_missing_grades_costs_survive_retries(self):
        first = self.plan['slots'][0]
        self.assertEqual(first['suite'], 'aa')
        self.capture.side_effect = [dict(response(failure=True), elapsed=0.0),
                                    *[_capture(self.inv, s, '') for s in self.plan['slots'][1:16]],
                                    _capture(self.inv, first, '')]
        self.assertTrue(panel.run(self.j, ask=False, limit=17, ceiling=1))
        self.assertEqual(self.j.rows[-1]['key'], first['key'])
        self.assertEqual(self.j.rows[-1]['attempt'], 2)
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            pair.export(self.j, self.dest)
        result = pair.export(self.j, self.dest, partial=True)
        self.assertFalse(result['complete'])
        self.assertEqual(result['accepted'], 16)
        self.assertEqual(result['attempts'], 17)
        self.assertEqual(result['suites']['aa']['matched'], 0)
        self.assertIsNone(result['suites']['aa']['delta'])
        self.assertIsNone(result['suites']['mmlu']['holm_p'])
        self.assertIsNone(result['products']['rivet']['macro'])
        stats = result['products'][first['product']]
        self.assertEqual(stats['infrastructure'], 1)
        self.assertEqual(stats['all_usage']['calls'], 9)
        self.assertEqual(stats['matched_usage']['calls'], result['matched'])
        self.keys.assert_called_once()
        self.judge.assert_not_called()

    def test_resealed_changes_to_limits_questions_or_order_are_rejected(self):
        for key in ('slots', 'questions', 'limits', 'judge', 'dependencies'):
            plan = deepcopy(self.plan)
            del plan['id']
            if key in ('slots', 'questions'):
                plan[key].reverse()
            elif key == 'limits':
                plan[key]['lcb']['calls'] += 1
            elif key == 'judge':
                plan[key]['attempts'] += 1
            else:
                plan[key]['nltk'] = '1.0'
            with self.subTest(key=key), self.assertRaises(ValueError):
                pair.validate_plan(study._seal(plan))
        self.version.side_effect = lambda name: 'unknown'
        with self.assertRaisesRegex(ValueError, 'dependencies'):
            pair.load(self.root, self.tmp, live=True)
        self.keys.assert_not_called()
        self.capture.assert_not_called()

    def test_source_drift_fails_before_an_api_call(self):
        path = self.root / 'frozen/tools/transfer_split.py'
        path.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'changed'):
            pair.main(['run', str(self.root), '--data', str(self.tmp), '--ceiling', '1'])
        self.keys.assert_not_called()
        self.capture.assert_not_called()
