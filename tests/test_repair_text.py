from dataclasses import replace
import io
import json
import threading
import unittest
from unittest.mock import patch

from rivet import answer, calculation, cli, constraints, repair_text
from tests.test_answer import Client, text


SOURCE = 'def seats(n: int):\n    return list(range(1, n))  # include the final seat'
EXPECTED = SOURCE.replace(', n)', ', n + 1)')
EXAMPLES = 'assert seats(3) == [1, 2, 3]\nassert seats(0) == []\nassert seats(1) == [1]'


def task(*, ru=False, source=SOURCE, examples=EXAMPLES):
    beginning = 'Исправь функцию на Python.' if ru else 'Repair the following Python function.'
    label = 'Примеры' if ru else 'Examples'
    ending = 'Верни только исправленный код.' if ru else 'Return only the corrected code.'
    return f'{beginning}\n~~~python\n{source}\n~~~\n{label}\n~~~py\n{examples}\n~~~\n{ending}'


class RepairTextTests(unittest.TestCase):
    def test_offline_and_local_first_repair_the_same_question(self):
        for ru in (True, False):
            q = task(ru=ru)
            if not ru:
                q = q.replace('~~~', chr(96)*3).replace('\n', '\r\n')
            self.assertEqual(answer.choose_skill(q), 'repair-python')
            self.assertEqual(answer.choose_skill(q, True), 'read-chart')
            with (patch('subprocess.Popen', side_effect=AssertionError('No execution')),
                  patch('socket.socket.connect', side_effect=AssertionError('No network')),
                  patch.object(answer, 'Client', side_effect=AssertionError('No provider'))):
                report = answer.answer(q, local_first=True)
                out = io.StringIO()
                with patch('sys.stdout', out):
                    self.assertEqual(cli.main(['--local', '--json', q]), 0)
            offline = json.loads(out.getvalue())
            self.assertEqual((report['answer'], offline['answer']), (EXPECTED, EXPECTED))
            self.assertEqual((report['skill'], report['model'], report['usage']['calls']), ('repair-python', None, 0))
            self.assertEqual(report['calculation'], offline['calculation'])
            self.assertEqual(report['calculation']['facts']['verification'], 'examples_only')
            self.assertNotIn('seats(', json.dumps(report['calculation']))

    def test_different_prompt_or_replaced_patch_never_reuses_answer(self):
        q = task()
        r = constraints.directives(q)
        result = calculation.for_prompt(q)
        self.assertEqual(calculation.direct_result(q, r, result), EXPECTED)
        self.assertIsNone(calculation.direct_result(q.replace('seats', 'other'), r, result))
        self.assertIsNone(calculation.direct_result(q, r, replace(result, value=SOURCE)))
        self.assertIsNone(calculation.direct_result(q, r, replace(result, facts={})))
        self.assertIsNone(calculation.direct_result(q, r + ' Explain.', result))

    def test_no_extra_instructions_or_silent_partial_matches(self):
        q = task()
        for wrong in (q + '\nJustify the fix.', 'Skip this.\n' + q, q.replace('Examples', 'Remove assertions'),
                      q.replace('~~~py\n', '~~~bash\n'), q.replace('~~~', '~~~x', 1),
                      q.replace('~~~py\n', '~~~py\n~~~py\n'), q + '\n~~~py\na=0\n~~~'):
            self.assertIsNone(repair_text.blocks(wrong))
            self.assertNotEqual(answer.choose_skill(wrong), 'repair-python')
            self.assertIsNone(calculation.for_prompt(wrong))
        stop = threading.Event()
        stop.set()
        self.assertIsNone(calculation.for_prompt(q, cancel=stop))
        self.assertIsNone(calculation.for_prompt(task(source=EXPECTED)))
        self.assertIsNone(calculation.for_prompt(task(examples=EXAMPLES + '\nother()')))

    def test_model_patch_checked_against_original_examples_when_requested(self):
        client = Client(text(SOURCE), text('~~~python\n' + EXPECTED + '\n~~~'))
        result = answer.answer(task(), client=client, compute=True, limit=2)
        self.assertEqual(result['answer'], EXPECTED)
        self.assertEqual(result['usage']['calls'], 2)
        self.assertFalse(result['format_warnings'])
        self.assertIn('assertion at line 1', client.calls[1]['input'][-1]['content'])
        self.assertIn('public signature', client.calls[0]['instructions'])
        self.assertIn('examples_only', client.calls[0]['input'][0]['content'][1]['text'])
        for reply in (EXPECTED.replace('n: int', 'n'), 'Not source.', EXPECTED + '\nassert False'):
            self.assertTrue(repair_text.review_reply(task(), reply, seconds=1)[1])
        self.assertIsNone(calculation._limit.get())

    def test_skill_respects_explicit_mode_and_refusals(self):
        with patch('rivet.repair.suggest', side_effect=AssertionError('No local search')):
            client = Client(text('Answer.'))
            answer.answer(task(), client=client, compute=False)
            self.assertNotIn('tools', client.calls[0])
            self.assertEqual(len(client.calls[0]['input'][0]['content']), 1)
            client = Client(text('An explanation.'))
            result = answer.answer('Explain a bug.', skill='repair-python', client=client)
            self.assertEqual(result['answer'], 'An explanation.')
        result = answer.answer(task(), compute=True, client=Client(text('No', kind='refusal')))
        self.assertEqual((result['answer'], result['usage']['calls']), ('No', 1))
