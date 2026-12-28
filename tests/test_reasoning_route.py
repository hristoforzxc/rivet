"""Check routing at the same public entry point as the CLI, without provider credentials."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from bench.questions import Question
from tools import reasoning_route as routing


def inputs():
    return [Question('bbeh', str(i), 'example', prompt, target) for i, (prompt, target) in enumerate([
        ('2+2', '4'), ('12/4', 'deliberately wrong label'), ('Tell me a private story.', 'x'),
        ('Only one is true.\n(A) (It is cold.)\n(B) (It is hot.)', 'y')])]


class LocalRouting(TestCase):
    def test_real_local_first_and_no_project_model_or_execution(self):
        times = []
        grade = Mock(side_effect=lambda a, b: a == b)
        summary, rows = routing.measure(inputs(), grade, times)
        self.assertEqual(summary, dict(total=4, local=2, outcomes=dict(correct=1, incorrect=1, needs_model=2, error=0)))
        self.assertEqual(len(times), 2)
        self.assertEqual([c.args for c in grade.call_args_list], [('4', '4'), ('3', 'deliberately wrong label')])
        self.assertEqual([r['outcome'] for r in rows], ['correct', 'incorrect', 'needs_model', 'needs_model'])
        self.assertNotIn('private', json.dumps(rows))

    def test_errors_are_visible_without_exporting_answers_or_exception_details(self):
        run = Mock(side_effect=[RuntimeError('sensitive details'), routing.NeedsModel, '3', '4'])
        summary, rows = routing.measure(inputs(), lambda a, b: False, [], run=run)
        self.assertEqual(summary['outcomes'], dict(correct=0, incorrect=2, needs_model=1, error=1))
        self.assertNotIn('sensitive', json.dumps(rows))
        self.assertEqual([c.args for c in run.call_args_list], [(q.prompt,) for q in inputs()])
        with self.assertRaisesRegex(ValueError, 'Repeated'):
            routing.measure(inputs() * 2, lambda a, b: False, [])
        with self.assertRaisesRegex(ValueError, 'boolean'):
            routing.measure(inputs(), lambda a, b: 1, [])
        with self.assertRaisesRegex(ValueError, 'reserved'):
            routing.report(None, 'paired', None, [])

    def test_bad_usage_and_attempted_network_cannot_be_reported_as_local(self):
        response = dict(answer='4', format_warnings=[], model=None, usage=dict(calls=1))
        with patch.object(routing.answer, 'answer', return_value=response):
            summary, _ = routing.measure(inputs(), self.fail, [])
            self.assertEqual(summary['outcomes']['error'], 4)
        with patch.object(routing.answer, 'answer', side_effect=lambda *a, **kw: routing.answer.Client()):
            summary, _ = routing.measure(inputs(), self.fail, [])
            self.assertEqual(summary['outcomes']['error'], 4)

    def test_replay_excludes_machine_timings_and_rejects_mutation(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        target = root / 'route.json'
        args = ['development', '--data', str(root)]
        with (patch.object(routing.evaluation, 'inventory', return_value=inputs()),
              patch.object(routing.evaluation, 'grader', return_value=lambda a, b: a == b),
              redirect_stdout(io.StringIO()) as out):
            self.assertEqual(routing.main([*args, '--out', str(target)]), 0)
            self.assertEqual(routing.main([*args, '--check', str(target)]), 0)
            self.assertIn('local_median_ms', out.getvalue())
            self.assertNotIn('median', target.read_text(encoding='utf8'))
            with self.assertRaises(FileExistsError):
                routing.main([*args, '--out', str(target)])
            target.write_bytes(target.read_bytes() + b' ')
            with self.assertRaisesRegex(ValueError, 'replay'):
                routing.main([*args, '--check', str(target)])
