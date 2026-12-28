"""Opt-in local routing must leave the regular API comparison and permissions unchanged."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
from threading import Event
from unittest import TestCase
from unittest.mock import patch

from rivet import answer, calculation, cli, constraints
from rivet.provider import Failure
from tests.test_answer import Client, text
from tests.test_calculation import ORDER


class LocalFirstTests(TestCase):
    def test_cold_short_calculation_does_not_import_the_project_engine(self):
        script = '''
import sys
sys.path.insert(0, sys.argv[1])
from rivet import cli
assert cli.main(['--local-first', '--json', '90 * 3']) == 0
for name in ('agent', 'workspace', 'record_linkage', 'grids', 'rule_text', 'geometry'):
    assert 'rivet.' + name not in sys.modules, name
'''
        done = subprocess.run([sys.executable, '-B', '-I', '-S', '-X', 'utf8', '-c', script,
                               str(Path(__file__).resolve().parents[1])], check=True,
                              capture_output=True, timeout=20)
        self.assertEqual(json.loads(done.stdout)['answer'], '270')

    def test_exact_answer_uses_no_model_project_or_subprocess(self):
        with (patch('rivet.answer.Client', side_effect=AssertionError),
              patch.object(cli, '_project', side_effect=AssertionError),
              patch('subprocess.Popen', side_effect=AssertionError)):
            for task, expected in [('11/3 + 1/3', '4'), ('2.75 kg to g', '2750'),
                                   ('Сколько секунд в 3 неделях?', '1814400')]:
                with redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(cli.main(['--local-first', '--json', task]), 0)
                result = json.loads(out.getvalue())
                self.assertIsNone(result['model'])
                self.assertEqual(result['skill'], 'calculate')
                self.assertEqual(result['answer'], expected)
                self.assertEqual(result['usage']['calls'], 0)
                self.assertEqual(result['usage']['local_checks'], 1)
                self.assertEqual(result['trace'], [dict(kind='local_answer', method=result['calculation']['method'])])

    def test_assisted_mode_still_uses_model_and_isolates_evidence(self):
        client = Client(text('42'))
        got = answer.answer('21 * 2', compute=True, client=client)
        self.assertEqual(got['usage']['calls'], 1)
        self.assertTrue(client.calls[0]['tools'])
        self.assertEqual(len(client.calls[0]['input'][0]['content']), 2)

    def test_partial_evidence_never_returns_in_place_of_an_answer(self):
        task = 'Only one is true.\n(A) (The station is open.)\n(B) (I am home.)'
        for compute in (False, True):
            client = Client(text('(A)'))
            result = answer.answer(task, client=client, local_first=True, compute=compute)
            self.assertEqual(result['answer'], '(A)')
            first, = client.calls
            self.assertEqual('tools' in first, compute)
            self.assertEqual(len(first['input'][0]['content']), 2)
            self.assertEqual(result['usage']['calls'], 1)
        client = Client(text('Four.'))
        answer.answer('2 + 2\nDo not use tools.', local_first=True, client=client, compute=True)
        self.assertNotIn('tools', client.calls[0])
        self.assertEqual(len(client.calls[0]['input'][0]['content']), 1)

    def test_require_explicit_short_output_for_complex_results(self):
        def route(task, value='3'):
            return calculation.direct_result(task, constraints.directives(task), calculation.Calculation('analysis', {}, value))
        for invalid in ('Explain. ', 'Give your reasoning. ', 'Return JSON. ', 'Answer in markdown. ',
                        '> An example\n', '~~~\ncode\n~~~\n'):
            self.assertIsNone(route(invalid + 'Give only the final answer.'))
        self.assertIsNone(route('What is the total?'))
        self.assertIsNone(route('Return only an integer.', '3.5'))
        self.assertEqual(route('Return only an integer.'), '3')
        self.assertEqual(route('Find an error in reasoning. Give only the final answer.'), '3')
        self.assertEqual(route('Here is a table converted to markdown. Give only the final answer.'), '3')
        self.assertEqual(answer.answer(ORDER + '\nGive only the final answer.', local_first=True,
                                       client=Client())['answer'], 'cba, cab, a, abc')

    def test_reject_ambiguous_routing(self):
        for other in [('--local',), ('--skill', 'choose'), ('--image', 'one.png'), ('--suite',), ('--apply',)]:
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(cli.main(['--json', '--local-first', *other, '2+2']), 2)
            self.assertEqual(json.loads(out.getvalue())['kind'], 'usage')
        for opts in (dict(local_first=1), dict(local_first=True, image=b'x'), dict(local_first=True, skill=None)):
            with self.assertRaises(ValueError):
                answer.answer('2 + 2', client=Client(), **opts)

    def test_local_result_must_be_on_time_and_not_cancelled(self):
        stop = Event()
        with patch('rivet.answer.monotonic', side_effect=[0, 1, 12]), self.assertRaises(Failure) as caught:
            answer.answer('2 + 3', local_first=True, client=Client(), seconds=10)
        self.assertEqual(caught.exception.kind, 'timeout')
        stop.set()
        with (patch.object(calculation, 'inspect', return_value=calculation.Calculation('exact arithmetic', {}, '5')),
              self.assertRaises(Failure) as caught):
            answer.answer('2 + 3', local_first=True, client=Client(), cancel=stop)
        self.assertEqual(caught.exception.kind, 'cancelled')
