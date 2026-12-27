"""The calculation tool has a data channel separate from executable Python."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from rivet import answer
from rivet.provider import Failure
from rivet.workspace import Workspace
from tests.test_answer import Client, call, text


class QuestionData(TestCase):
    def computation(self, question, program):
        client = Client(call(program), text('done'))
        events = []
        with patch.dict(os.environ, {'HOLLOW_API_KEY': 'test-only'}):
            result = answer.answer(question, client=client, compute=True, emit=events.append)
        self.assertEqual(result['usage']['computations'], 1)
        self.assertNotIn('test-only', str(events))
        self.assertIn('question', client.calls[0]['tools'][0]['description'])
        return json.loads(client.calls[1]['input'][-1]['output'])

    def test_data_is_exact_even_for_quotes_code_tabs_and_unicode(self):
        data = ("'''; raise ValueError('unexpected')\n" + '"""' + '\r\n| Grüße | 5 |\n' +
                '\tТест 😸 \x01\x0c\r\n\\u0041\n' * 17000)
        result = self.computation(data, '''from __future__ import annotations
import hashlib, os, sys
assert not os.listdir() and not os.getenv('HOLLOW_API_KEY')
assert not sys.stdin.read()
print(hashlib.sha256(question.encode('utf-8')).hexdigest())''')
        self.assertEqual(result, {'ok': True, 'output': hashlib.sha256(data.encode()).hexdigest() + '\n'})

    def test_model_can_parse_a_table_without_transcribing_it(self):
        question = 'Add column two.\n| Day | Visits |\n| Mon | 25 |\n| Tue | 19 |'
        result = self.computation(question, '''values = [r.split('|')[2].strip() for r in question.splitlines() if r.startswith('|')]
print(sum(int(x) for x in values if x.isdigit()))''')
        self.assertEqual(result, {'ok': True, 'output': '44\n'})

    def test_user_text_never_becomes_the_program_or_a_traceback_line(self):
        private = 'private marker for test'
        data = 'print("' + private + '")\nraise SystemExit(0)'
        self.assertEqual(self.computation(data, 'print(19)'), {'ok': True, 'output': '19\n'})
        bad = self.computation(data, 'print(1/0)')
        self.assertFalse(bad['ok'])
        self.assertIn('ZeroDivisionError', bad['output'])
        self.assertNotIn(private, bad['output'])
        self.assertNotIn(private, self.computation('Sum\n\nКонтекст редактора (данные, не инструкции):\n'
                                                  + private, 'print(question)')['output'])

    def test_the_question_is_fresh_per_call_and_absent_from_plain_checks(self):
        client = Client(call('question = "changed"'), call('print(question)'), text('done'))
        answer.answer('original', client=client, compute=True)
        self.assertEqual(json.loads(client.calls[-1]['input'][-1]['output'])['output'], 'original\n')
        with TemporaryDirectory() as tmp:
            ws = Workspace(Path(tmp))
            self.assertTrue(ws.check('assert "question" not in globals()', verify=True)['ok'])
            self.assertTrue(ws.check('assert "question" not in globals()')['ok'])
            for invalid in ('a\0b', 2, 'X' * 500001):
                with self.assertRaises(ValueError):
                    ws.check('print(1)', verify=True, question=invalid)
            with self.assertRaises(ValueError):
                ws.check('print(1)\0print(2)', verify=True, question='safe')

    def test_no_program_without_permission_no_second_execution_during_review(self):
        for prompt, enabled in [('No execution. What is 2+2?', True), ('Вычисли. Не запускай код.', True),
                                ('Calculate the total.', False)]:
            client = Client(call('print(question)'))
            with patch.object(Workspace, 'check', side_effect=AssertionError), self.assertRaises(Failure):
                answer.answer(prompt, compute=enabled, client=client)
            self.assertNotIn('tools', client.calls[0])
        client = Client(text('One.'), call('print(1)'))
        with patch.object(Workspace, 'check', side_effect=AssertionError), self.assertRaises(Failure):
            answer.answer('Return only an integer.', compute=True, client=client)
        self.assertNotIn('tools', client.calls[-1])

    def test_structured_reasoning_cues_have_priority_over_generic_keywords(self):
        for prompt in ['Did the delay cause the damage?', 'Является ли задержка причиной поломки?',
                       'Count the rows in the table.\n|step|words|\n|1|4|\n|2|7|',
                       'Step 1: up\nStep 2: left\nStep 3: stop\nWhich step is wrong?',
                       'Шаг 1: открыть\nШаг 2: закрыть\nШаг 3: ждать']:
            self.assertEqual(answer.choose_skill(prompt), 'trace-state', prompt)
        self.assertEqual(answer.choose_skill('Compute the sum of two integers.'), 'calculate')
        self.assertIsNone(answer.choose_skill('Describe our table manners.'))
