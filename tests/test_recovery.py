"""Exercise the actual request loop with an in-memory HTTP peer."""

import json
import tempfile
import threading
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

from rivet import provider
from rivet.agent import solve
from rivet.workspace import Workspace


def stream(*items):
    response = {'model': provider.MODEL, 'status': 'completed', 'output': items,
                'usage': {'input_tokens': 23, 'output_tokens': 7}}
    return ('data: ' + json.dumps({'type': 'response.completed', 'response': response}) + '\n\n').encode()


DONE = stream({'type': 'message', 'content': [{'type': 'output_text', 'text': 'Done'}]})
REQUEST = {'input': 'offline fixture'}


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        clock = self.enterContext(patch.object(provider, 'time'))
        clock.monotonic.side_effect = lambda: self.now
        clock.sleep.side_effect = self.advance
        self.enterContext(patch.object(provider, '_upstream', return_value=(
            'fixture', ('hollow.invalid', 443, '/v1/responses'))))
        self.sent = []
        self.replies = []
        self.enterContext(patch('http.client.HTTPSConnection', self.connect))
        self.enterContext(patch('http.client.HTTPConnection', self.connect))

    def advance(self, seconds):
        self.now += seconds

    def connect(self, host, port, *, timeout):
        connection = Mock(sock=None)
        connection.request.side_effect = lambda method, path, data, headers: self.sent.append((data, timeout))
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            connection.getresponse.side_effect = reply
        else:
            status, delay, data = reply
            response = Mock(status=status, length=0)
            response.getheader.return_value = delay
            response.read.return_value = data
            connection.getresponse.return_value = nullcontext(response)
        return connection

    def test_repeat_only_the_pending_turn_and_never_the_edit(self):
        args = {'edits': [{'path': 'note.txt', 'old': None, 'new': 'draft'}]}
        edit = stream({'type': 'function_call', 'name': 'edit', 'arguments': json.dumps(args), 'call_id': 'c1'})
        self.replies = [(200, None, edit), (502, '2', b''), (504, '3', b''), (200, None, DONE)]
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            work = Workspace(Path(folder))
            with patch.object(work, 'write', wraps=work.write) as write:
                result = solve(work, 'Create note.txt', limit=2, seconds=60)
                write.assert_called_once_with('note.txt', 'draft')
            self.assertEqual(work.read('note.txt'), 'draft')
            self.assertFalse((Path(folder) / 'note.txt').exists())
        self.assertEqual((result['answer'], result['calls'], result['input'], result['output']), ('Done', 2, 46, 14))
        self.assertEqual(len(self.sent), 4)
        self.assertEqual(len({data for data, _ in self.sent[1:]}), 1)
        outputs = [i for i in json.loads(self.sent[-1][0])['input'] if i.get('type') == 'function_call_output']
        self.assertEqual([i['call_id'] for i in outputs], ['c1'])
        self.assertEqual(self.now, 105)

    def test_hard_cap_and_no_extension_of_the_absolute_deadline(self):
        self.replies = [(503, '2', b''), (503, '4', b''), (502, '0', b''), (200, None, DONE)]
        with self.assertRaises(provider.Failure) as error:
            provider.Client(recover=True).respond(REQUEST, 10)
        self.assertEqual(error.exception.reason, 'http_502')
        self.assertEqual([timeout for _, timeout in self.sent], [10, 8, 4])

    def test_recovery_requires_two_gateway_errors_and_never_replays_a_stream(self):
        cases = [
            ([(401, None, b'')], 'auth'), ([(402, None, b'')], 'quota'), ([(403, None, b'')], 'auth'),
            ([(429, '0', b''), (503, '0', b'')], 'transport'),
            ([(503, '0', b''), (429, '0', b'')], 'rate'),
            ([(500, '0', b''), (503, '0', b'')], 'transport'),
            ([OSError('disconnected'), (503, '0', b'')], 'transport'),
            ([(503, '0', b''), (200, None, b'data: [DONE]\n\n')], 'protocol'),
            ([(200, None, b'data: {"type":"error","code":"insufficient_quota"}\n\n')], 'quota'),
            ([(200, None, b'data: {"type":"error","code":"server_error"}\n\n')], 'transport'),
            ([(200, None, b'data: {"type":"error","code":"rate_limit_error"}\n\n')], 'rate'),
        ]
        for replies, kind in cases:
            with self.subTest(kind=kind, count=len(replies)):
                self.sent.clear()
                self.replies = replies + [(200, None, DONE)]
                with self.assertRaises(provider.Failure) as error:
                    provider.Client(recover=True).respond(REQUEST, 10)
                self.assertEqual(error.exception.kind, kind)
                self.assertEqual(len(self.sent), len(replies))

    def test_retry_after_reaching_the_deadline_skips_recovery(self):
        self.replies = [(502, '2', b''), (504, '3', b''), (200, None, DONE)]
        with self.assertRaises(provider.Failure) as error:
            provider.Client(recover=True).respond(REQUEST, 5)
        self.assertEqual(error.exception.reason, 'http_504')
        self.assertEqual((len(self.sent), self.now), (2, 102))

    def test_cancellation_during_extra_wait_never_posts_again(self):
        cancel = threading.Event()
        self.replies = [(503, '0', b''), (503, '4', b''), (200, None, DONE)]
        with patch.object(cancel, 'wait', side_effect=[False, True]) as wait, self.assertRaises(provider.Failure) as error:
            provider.Client(cancel=cancel, recover=True).respond(REQUEST, 10)
        self.assertEqual(error.exception.kind, 'cancelled')
        self.assertEqual([c.args[0] for c in wait.call_args_list], [0, 4])
        self.assertEqual(len(self.sent), 2)

    def test_measured_exchange_default_client_and_loopback_keep_their_caps(self):
        evidence = {}
        for entry, limit in [('exchange', 2), ('default', 2), ('local', 1)]:
            with self.subTest(entry=entry):
                self.sent.clear()
                self.replies = [(503, '0', b'')] * 2 + [(200, None, DONE)]
                with self.assertRaises(provider.Failure) as error:
                    if entry == 'exchange':
                        provider.Client(recover=True).exchange(REQUEST, deadline=110, evidence=evidence)
                    elif entry == 'local':
                        provider.Client(base='http://127.0.0.1:1/v1', recover=True).respond(REQUEST, 10)
                    else:
                        provider.Client().respond(REQUEST, 10)
                self.assertEqual(error.exception.reason, 'http_503')
                self.assertEqual(len(self.sent), limit)
        self.assertEqual([a['http'] for a in evidence['attempts']], [503, 503])
        self.assertFalse(evidence['completed'])
