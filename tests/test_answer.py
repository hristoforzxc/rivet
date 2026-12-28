import io
import json
from pathlib import Path
from threading import Event
from unittest import TestCase
from unittest.mock import patch

from rivet import answer, cli
from rivet.provider import Failure


def text(value, kind='output_text'):
    key = 'text' if kind == 'output_text' else 'refusal'
    return {'type': 'message', 'content': [{'type': kind, key: value}]}


def call(code):
    return {'type': 'function_call', 'call_id': 'one', 'name': 'compute',
            'arguments': json.dumps({'code': code})}


class Client:
    def __init__(self, *items):
        self.script = iter(items)
        self.calls = []

    def respond(self, body, timeout):
        self.calls.append(body)
        return {'output': [next(self.script)], 'usage': {'input_tokens': 8, 'output_tokens': 2}}


class AnswerTests(TestCase):
    def test_no_project_or_tuning(self):
        client = Client(text('A'))
        with patch('rivet.workspace.Workspace.__init__', side_effect=AssertionError):
            r = answer.answer('Pick one.\nA. Up\nB. Down\nC. Left', client=client)
        self.assertEqual((r['skill'], r['answer']), ('choose', 'A'))
        self.assertEqual(set(client.calls[0]), {'model', 'instructions', 'input'})
        self.assertEqual(r['usage']['calls'], 1)
        for skill in answer.SKILLS:
            self.assertTrue(answer._guidance(skill).startswith(answer._BASE))
        with self.assertRaises(ValueError):
            answer.answer('Read', skill='../untrusted', client=client)

    def test_reads_image_only_from_bytes(self):
        client = Client(text('Quarter 2'))
        raw = b'\x89PNG\r\n\x1a\nimage'
        result = answer.answer('Which quarter?', image=raw, client=client)
        self.assertEqual(result['skill'], 'read-chart')
        parts = client.calls[0]['input'][0]['content']
        self.assertEqual(parts[0]['text'], 'Which quarter?')
        self.assertEqual(parts[1], answer.image_part(raw))
        self.assertTrue(parts[1]['image_url'].startswith('data:image/png;base64,'))
        for bad in (b'not a chart', b'', b'file:///foo.jpg', b'\xff\xd8\xff' + bytes(answer.MAX_IMAGE)):
            with self.assertRaises(ValueError):
                answer.answer('Read', image=bad, client=client)

    def test_only_explicit_compute_can_execute(self):
        with patch.object(answer, '_compute', side_effect=AssertionError):
            for compute, limit in ((False, 2), (True, 1)):
                with self.assertRaises(Failure):
                    answer.answer('Calculate 17*3', client=Client(call('print(9)')),
                                  compute=compute, limit=limit)
        client = Client(call('print(17*3)'), text('51'))
        events = []
        result = answer.answer('Calculate 17*3', client=client, compute=True, limit=2, emit=events.append)
        self.assertEqual(result['answer'], '51')
        self.assertEqual(result['usage'], {'calls': 2, 'input_tokens': 16, 'output_tokens': 4, 'computations': 1,
                                           'local_checks': 1})
        self.assertEqual(events, [{'kind': 'local_check', 'method': 'exact arithmetic', 'has_result': True},
                                  {'kind': 'compute', 'ok': True}])
        self.assertNotIn('tools', client.calls[-1])
        self.assertIn('51', client.calls[-1]['input'][-1]['output'])
        self.assertEqual(len(client.calls[0]['input']), 1)

    def test_visible_constraints_cost_one_retry_at_most(self):
        client = Client(text('One, two.'), text('One two three.'))
        result = answer.answer('Write exactly 3 words without commas.', client=client)
        self.assertEqual(result['format_warnings'], [])
        self.assertIn('word count = 2', client.calls[-1]['input'][-1]['content'])
        self.assertIn('unexpected comma', client.calls[-1]['input'][-1]['content'])
        self.assertEqual(result['usage']['calls'], 2)
        client = Client(text('no'), text('still no'))
        result = answer.answer('Return only JSON', client=client)
        self.assertTrue(result['format_warnings'])
        self.assertEqual(len(client.calls), 2)
        result = answer.answer('Return JSON', client=Client(text('No', 'refusal')))
        self.assertEqual(result['answer'], 'No')
        self.assertEqual(result['usage']['calls'], 1)

    def test_no_late_or_cancelled_output(self):
        flag = Event()
        flag.set()
        with self.assertRaises(Failure) as c:
            answer.answer('x', client=Client(), cancel=flag)
        self.assertEqual(c.exception.kind, 'cancelled')
        with patch.object(answer, 'monotonic', side_effect=[0, 1, 6]):
            with self.assertRaises(Failure) as c:
                answer.answer('x', client=Client(text('late')), seconds=5)
        self.assertEqual(c.exception.kind, 'timeout')

    def test_cli_is_read_only_and_machine_readable(self):
        with (patch('sys.stdout', new_callable=io.StringIO) as out,
              patch.object(answer, 'Client', return_value=Client(text('14')))):
            self.assertEqual(cli.main(['--json', '--skill', 'calculate', '7 + 7']), 0)
            obj = json.loads(out.getvalue())
            self.assertEqual(obj['answer'], '14')
            self.assertFalse(obj['applied'])
            self.assertEqual(obj['changes'], [])
        for flag in ('--apply', '--ide', '--suite', '--test'):
            with patch('sys.stdout', new_callable=io.StringIO) as out:
                self.assertEqual(cli.main(['--answer', '--json', flag, 'private']), 2)
                self.assertNotIn('private', out.getvalue())
        with patch('sys.stdout', new_callable=io.StringIO) as out:
            self.assertEqual(cli.main(['--json', '--image', str(Path('private.bad')), 'why?']), 2)
            self.assertNotIn('private', out.getvalue())
