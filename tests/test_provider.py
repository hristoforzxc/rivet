"""Exercise the real Responses transport against a loopback-only HTTP peer."""

import http.client
import json
import threading
import time
import unittest
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlsplit

from bench.gateway import Gateway
from rivet.provider import Client, Failure, MODEL, is_ready, load_key


BASE = 'https://hollow.invalid/v1'
REQUEST = {'model': MODEL, 'input': 'private prompt', 'stream': True}


def stream(**changes):
    response = {
        'id': 'resp_1', 'model': MODEL, 'status': 'completed',
        'reasoning': {'effort': 'medium'},
        'usage': {'input_tokens': 37, 'output_tokens': 13,
                  'output_tokens_details': {'reasoning_tokens': 6}},
        'output': [{'type': 'function_call', 'arguments': 'private arguments'},
                   {'type': 'message', 'content': [{'type': 'output_text', 'text': 'результат'}]},
                   {'type': 'function_call', 'arguments': '{}'}],
    }
    response.update(changes)
    kind = 'response.' + response['status']
    return (': heartbeat\r\n\r\nevent: response.metadata\r\n'
            'data: {"type":"response.metadata"}\r\n\r\n'
            'event: response.output_text.delta\n'
            'data: {"type":"response.output_text.delta","delta":"результат"}\n\n'
            f'event: {kind}\r\ndata: {{"type": "{kind}",\r\n'
            f'data: "response": {json.dumps(response, ensure_ascii=False)}}}\r\n\r\n'
            'data: [DONE]\r\n\r\n').encode()


@contextmanager
def peer(*replies):
    """Redirect only the production TLS connection to a local HTTP fixture."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            seen.append((self.path, self.headers, body))
            reply = replies[min(len(seen), len(replies)) - 1]
            if callable(reply):
                return reply(self)
            status, data, headers = reply
            self.send_response(status)
            self.send_header('Content-Type', 'text/event-stream')
            chunked = headers.get('Transfer-Encoding') == 'chunked'
            if not chunked:
                self.send_header('Content-Length', str(len(data)))
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            if chunked:
                for start in range(0, len(data), 37):
                    chunk = data[start:start + 37]
                    self.wfile.write(f'{len(chunk):x}\r\n'.encode() + chunk + b'\r\n')
                self.wfile.write(b'0\r\n\r\n')
            else:
                self.wfile.write(data)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()

        def connect(host, port=None, *, timeout, **kwargs):
            if host != 'hollow.invalid' or port not in (443, None):
                raise AssertionError('unexpected upstream destination')
            return http.client.HTTPConnection(*server.server_address, timeout=timeout)

        try:
            with patch('http.client.HTTPSConnection', connect):
                yield seen, f'http://127.0.0.1:{server.server_port}/v1'
        finally:
            server.shutdown()
            thread.join()


def post(base, body):
    target = urlsplit(base)
    connection = http.client.HTTPConnection(target.hostname, target.port, timeout=4)
    try:
        connection.request('POST', target.path + '/responses', json.dumps(body), {
            'Content-Type': 'application/json', 'Authorization': 'Bearer synthetic-local',
        })
        with connection.getresponse() as response:
            return response.status, response.getheader('Content-Type'), response.read()
    finally:
        connection.close()


class OfflineTests(unittest.TestCase):
    def setUp(self):
        self.env = {'HOLLOW_BASE_URL': BASE}
        self.enterContext(patch('rivet.provider.os', SimpleNamespace(environ=self.env)))
        self.enterContext(patch.object(Path, 'home', side_effect=AssertionError('config disabled')))
        self.enterContext(patch('http.client.HTTPSConnection.connect', side_effect=AssertionError('offline')))


class ProviderTests(OfflineTests):
    def test_key_precedence_and_references_use_only_the_hollow_entry(self):
        home = Path('X:/fixture')
        config = home / '.config/opencode/opencode.json'
        files = {}
        env = {'HOLLOW_API_KEY': ' env-value ', 'FIXTURE': 'nested-value', 'XINGCHI_API_KEY': 'unrelated'}
        with (patch('rivet.provider.os.environ', env), patch.object(Path, 'home', return_value=home),
              patch.object(Path, 'read_text', autospec=True, side_effect=lambda path, **kw: files[path])):
            self.assertEqual(load_key(), 'env-value')
            del env['HOLLOW_API_KEY']
            files[config.parent / 'token.txt'] = 'file-value\n'
            for reference, value in [('{env:FIXTURE}', 'nested-value'),
                                     ('{file:token.txt}', 'file-value'), ('literal', 'literal')]:
                files[config] = json.dumps({'provider': {
                    'XingChi': {'settings': {'apiKey': 'unrelated'}},
                    'Hollow': {'settings': {'apiKey': reference, 'baseURL': BASE}},
                }})
                self.assertEqual(load_key(), value)
            files[config] = json.dumps({'provider': {'XingChi': {'settings': {'apiKey': 'unrelated'}}}})
            with self.assertRaises(Failure):
                load_key()
            files[config] = 'not valid json'
            with self.assertRaises(Failure) as error:
                load_key()
            self.assertEqual(error.exception.kind, 'config')

    def test_config_endpoint_preserves_summary_and_omits_effort(self):
        self.env.clear()
        settings = {'baseURL': 'https://hollow.invalid/api/v1/', 'apiKey': 'synthetic'}
        config = json.dumps({'provider': {'hollow': {'options': settings}}})
        with (patch.object(Path, 'home', return_value=Path('X:/fixture')),
              patch.object(Path, 'read_text', return_value=config), peer((200, stream(), {})) as (seen, _)):
            evidence = {}
            body = {'input': 'fixture', 'reasoning': {'effort': 'max', 'summary': 'auto'}}
            Client().exchange(body, deadline=time.monotonic() + 3, evidence=evidence)
        self.assertEqual(len(seen), 1)
        path, _, sent = seen[0]
        self.assertEqual(path, '/api/v1/responses')
        self.assertEqual(sent['model'], 'gpt-6.2-sol')
        self.assertEqual(sent['reasoning'], {'summary': 'auto'})
        self.assertEqual([evidence[k] for k in ('requested_effort', 'sent_effort', 'effort')], ['max', None, 'medium'])
        self.assertNotIn('synthetic', str(evidence) + str(sent))

    def test_upstream_rejects_invalid_https_overrides(self):
        for base in ('http://hollow.invalid/v1', 'https://user@hollow.invalid/v1',
                     'https://hollow.invalid/v1?query', 'https://hollow.invalid/v1#test',
                     'https://hollow.invalid/../v1', 'https://hollow.invalid\\other/v1',
                     'https://hollow.invalid/v1\n/header', 'https://'):
            self.env['HOLLOW_BASE_URL'] = base
            with self.subTest(base=base), self.assertRaises(Failure) as error:
                Client(key='synthetic')
            self.assertEqual(error.exception.kind, 'config')

    def test_base_override_alone_cannot_redirect_the_configured_key(self):
        self.env['HOLLOW_BASE_URL'] = 'https://different.invalid/v1'
        profile = {'baseURL': BASE, 'apiKey': '{file:fixture.txt}'}
        config = json.dumps({'providers': {'hollow': {'settings': profile}}})
        with (patch.object(Path, 'home', return_value=Path('X:/fixture')),
              patch.object(Path, 'read_text', return_value=config) as read):
            for use in (load_key, Client):
                with self.assertRaises(Failure) as error:
                    use()
                self.assertEqual(error.exception.reason, 'invalid_base')
            self.assertEqual(read.call_count, 2)  # each read only the synthetic provider profile

    def test_explicit_key_uses_hollow_without_opening_unrelated_config(self):
        self.env.clear()
        self.env.update(HOLLOW_API_KEY='synthetic', XINGCHI_BASE_URL='https://old.invalid/v1')
        self.assertTrue(is_ready())
        for client in (Client(), Client(key='other-fixture')):
            self.assertEqual((client._host, client._https_port, client._path),
                             ('hollowapi.cv', 443, '/v1/responses'))
        self.env['HOLLOW_BASE_URL'] = 'http://unsafe.invalid'
        self.assertFalse(is_ready())

    def test_fixed_benchmark_cannot_route_to_a_custom_endpoint(self):
        self.env['HOLLOW_API_KEY'] = 'fixture'
        self.assertEqual(load_key(), 'fixture')
        with self.assertRaises(Failure) as error:
            load_key(require_default_endpoint=True)
        self.assertEqual(error.exception.reason, 'non_default_endpoint')
        self.env['HOLLOW_BASE_URL'] = 'https://hollowapi.cv:443/v1/'
        self.assertEqual(load_key(require_default_endpoint=True), 'fixture')
        self.env.clear()
        config = {'provider': {'Hollow': {'options': {'apiKey': 'fixture', 'baseURL': BASE}}}}
        with (patch.object(Path, 'home', return_value=Path('X:/fixture')),
              patch.object(Path, 'read_text', return_value=json.dumps(config)),
              self.assertRaises(Failure) as error):
            load_key(require_default_endpoint=True)
        self.assertEqual(error.exception.reason, 'non_default_endpoint')

    def test_ready_checks_profile_and_rejects_missing_or_malformed_config_offline(self):
        self.env.clear()
        with (patch.object(Path, 'home', return_value=Path('X:/fixture')),
              patch.object(Path, 'read_text') as read):
            for content in ('{}', '[]', '{', '{"provider":{"hollow":{"settings":{"apiKey":"bad key"}}}}'):
                read.return_value = content
                self.assertFalse(is_ready())
            read.return_value = json.dumps({'providers': {'Hollow': {'options': {'apiKey': 'synthetic'}}}})
            self.assertTrue(is_ready())
            self.assertEqual(Client()._host, 'hollowapi.cv')
            read.side_effect = FileNotFoundError
            self.assertFalse(is_ready())

    def test_serialized_requests_never_set_effort_for_any_alias(self):
        with peer((200, stream(), {})) as (seen, _):
            for alias in ('reasoning_effort', 'reasoningEffort', 'reasoning.effort', 'effort'):
                event = {}
                body = {alias: 'medium', 'input': 'fixture'}
                Client(key='synthetic').exchange(body, deadline=time.monotonic() + 3, evidence=event)
                self.assertEqual((event['requested_effort'], event['sent_effort']), ('medium', None))
                self.assertEqual(body[alias], 'medium')
                sent = seen[-1][2]
                self.assertNotIn(alias, sent)
                self.assertNotIn('reasoning', sent)
                self.assertEqual(sent['model'], 'gpt-6.2-sol')

    def test_local_client_does_not_load_or_forward_a_credential(self):
        body = dict(REQUEST, reasoning={'effort': 'high', 'summary': 'auto'}, store=True)
        with peer((200, stream(), {})) as (seen, base), patch('rivet.provider._upstream', side_effect=AssertionError):
            result = Client(base=base).respond(body, 2)
            Client(key='not-for-loopback', base=base).respond(body, 2)
        self.assertEqual(result['output'][1]['content'][0]['text'], 'результат')
        self.assertEqual(body['reasoning']['effort'], 'high')
        for path, headers, sent in seen:
            self.assertEqual(path, '/v1/responses')
            self.assertIsNone(headers.get('Authorization'))
            self.assertNotIn('not-for-loopback', str(headers))
            self.assertEqual(sent['reasoning'], {'summary': 'auto'})
            self.assertEqual(sent['model'], MODEL)
            self.assertIs(sent['store'], False)
            self.assertIs(sent['stream'], True)

    def test_rejects_unsupported_destinations_and_models_before_dispatch(self):
        for url in ('http://localhost:123/v1', 'http://127.0.0.1:123@elsewhere/v1',
                    'https://example.org/v1', 'http://127.0.0.1:123/v1?x'):
            with self.subTest(url=url), self.assertRaises(Failure) as error:
                Client(key='fixture', base=url)
            self.assertEqual(error.exception.kind, 'config')
        with peer((200, stream(), {})) as (seen, base):
            for model in ('other', 'gpt-6.3-astra'):
                with self.assertRaises(Failure):
                    Client(base=base).respond(dict(REQUEST, model=model), 2)
            with self.assertRaises(Failure) as error:
                Client(base=base).respond(REQUEST, 0)
            self.assertEqual(error.exception.kind, 'timeout')
            self.assertEqual(seen, [])

    def test_pre_cancelled_call_never_dispatches(self):
        cancel = threading.Event()
        with peer((200, stream(), {})) as (seen, base):
            client = Client(base=base, cancel=cancel)
            cancel.set()
            with self.assertRaises(Failure) as error:
                client.respond(REQUEST, 5)
            self.assertEqual((error.exception.kind, error.exception.reason), ('cancelled', 'cancelled'))
            self.assertEqual(seen, [])
            cancel.clear()
            self.assertEqual(client.respond(REQUEST, 2)['model'], MODEL)

    def test_cancel_during_connect_prevents_late_dispatch(self):
        cancel = threading.Event()
        resume = threading.Event()
        closed = threading.Event()

        class SlowConnection(http.client.HTTPConnection):
            def connect(self):
                super().connect()
                cancel.set()
                resume.wait(3)

            def close(self):
                super().close()
                closed.set()

        with (peer((200, stream(), {})) as (seen, base),
              patch('http.client.HTTPConnection', SlowConnection)):
            start = time.monotonic()
            try:
                with self.assertRaises(Failure) as error:
                    Client(base=base, cancel=cancel).respond(REQUEST, 10)
                self.assertEqual((error.exception.kind, error.exception.reason), ('cancelled', 'cancelled'))
                self.assertLess(time.monotonic() - start, 1.5)
            finally:
                cancel.clear()
                resume.set()
            self.assertTrue(closed.wait(1))
            self.assertEqual(seen, [])

    def test_cancel_interrupts_stalled_loopback_stream_and_closes_socket(self):
        cancel = threading.Event()
        disconnected = threading.Event()

        def stall(handler):
            handler.send_response(200)
            handler.send_header('Content-Length', '1024')
            handler.end_headers()
            handler.wfile.write(b': heartbeat\n\n')
            cancel.set()
            handler.connection.settimeout(3)
            try:
                if not handler.connection.recv(1):
                    disconnected.set()
            except ConnectionError:
                disconnected.set()
            except TimeoutError:
                pass

        with peer(stall) as (seen, base):
            start = time.monotonic()
            with self.assertRaises(Failure) as error:
                Client(base=base, cancel=cancel).respond(REQUEST, 10)
            self.assertEqual((error.exception.kind, error.exception.reason), ('cancelled', 'cancelled'))
            self.assertLess(time.monotonic() - start, 1.5)
            self.assertTrue(disconnected.wait(1))
            self.assertEqual(len(seen), 1)

    def test_cancel_interrupts_retry_delay_without_reissuing(self):
        cancel = threading.Event()
        evidence = {}
        with peer((503, b'', {'Retry-After': '4'}), (200, stream(), {})) as (seen, _):
            client = Client(key='fixture', cancel=cancel)
            timer = threading.Timer(0.2, cancel.set)
            timer.start()
            try:
                with self.assertRaises(Failure) as error:
                    client.exchange(REQUEST, deadline=time.monotonic() + 10, evidence=evidence)
            finally:
                timer.cancel()
                timer.join()
            self.assertEqual((error.exception.kind, error.exception.reason), ('cancelled', 'cancelled'))
            self.assertEqual([attempt['http'] for attempt in evidence['attempts']], [503])
            self.assertLess(evidence['elapsed'], 1.5)
            self.assertEqual(len(seen), 1)

    def test_incomplete_response_mismatches_take_precedence_over_budget(self):
        for changes, reason in [({'model': 'other'}, 'response_model'),
                                ({'reasoning': {'effort': []}}, 'response_effort')]:
            data = stream(status='incomplete', incomplete_details={'reason': 'max_output_tokens'}, **changes)
            with self.subTest(reason=reason), peer((200, data, {})) as (_, base):
                with self.assertRaises(Failure) as error:
                    Client(base=base).respond(dict(REQUEST, max_output_tokens=13), 2)
                self.assertEqual((error.exception.kind, error.exception.reason), ('protocol', reason))

    def test_optional_effort_is_observed_without_enforcing_a_value(self):
        for meta, expected in [(None, None), ({}, None), ({'effort': None}, None),
                               ({'effort': 'high'}, 'high'), ({'effort': 'low'}, 'low'),
                               ({'effort': 'private-value'}, 'other')]:
            with self.subTest(meta=meta), peer((200, stream(reasoning=meta), {})) as (seen, base):
                event = {}
                Client(base=base).exchange(REQUEST, deadline=time.monotonic() + 2, evidence=event)
                self.assertIsNone(event['requested_effort'])
                self.assertIsNone(event['sent_effort'])
                self.assertEqual(event['effort'], expected)
                self.assertNotIn('reasoning', seen[0][2])
                self.assertNotIn('private-value', str(event))

    def test_rejects_invalid_or_incomplete_streams_and_sanitizes_errors(self):
        cases = [
            (stream(model='wrong'), 'protocol', 'response_model', True),
            (stream(reasoning='private'), 'protocol', 'response_effort', True),
            (stream(reasoning={'effort': ['private']}), 'protocol', 'response_effort', True),
            (stream(reasoning={'effort': 2, 'extra': 'private'}), 'protocol', 'response_effort', True),
            (stream(usage={'extra': 'private'}), 'protocol', 'invalid_usage', True),
            (stream(error={'message': 'private'}), 'protocol', 'response_failed', False),
            (stream(status='failed'), 'protocol', 'response_failed', False),
            (stream(status='failed', error={'code': 'gateway_concurrency_limit', 'message': 'private'}),
             'rate', 'gateway_concurrency_limit', False),
            (stream(status='failed', error={'code': 'gateway_queue_full'}), 'rate', 'gateway_queue_full', False),
            (stream(status='cancelled'), 'cancelled', 'response_cancelled', False),
            (b'data: [DONE]\n\n', 'protocol', 'missing_completion', False),
            (b'data: not json\n\n', 'protocol', 'invalid_event', False),
            (stream(status='incomplete', incomplete_details={'reason': 'max_output_tokens'}),
             'budget', 'max_output_tokens', False),
            (b'data: {"type":"error","code":"invalid_api_key","message":"private"}\n\n',
             'auth', 'authentication', False),
            (b'data: {"type":"error","code":"insufficient_quota"}\n\n', 'quota', 'insufficient_quota', False),
        ]
        for data, kind, reason, completed in cases:
            with self.subTest(reason=reason), peer((200, data, {})) as (_, base):
                evidence = {}
                with self.assertRaises(Failure) as error:
                    Client(base=base).exchange(REQUEST, deadline=time.monotonic() + 2, evidence=evidence)
                self.assertEqual((error.exception.kind, error.exception.reason), (kind, reason))
                self.assertNotIn('private', str(error.exception))
                self.assertNotIn('private', json.dumps(evidence))
                self.assertIs(evidence.get('completed'), completed)


class GatewayTests(OfflineTests):
    def test_retry_queue_refusal_with_identical_input_and_a_single_call_budget(self):
        refusal = b'data: {"type":"response.failed","response":{"error":{"code":"gateway_queue_full"}}}\n\n'
        with (peer((200, refusal, {}), (200, stream(), {})) as (seen, _),
              patch('rivet.provider.time.sleep') as delay, Gateway('fixture', 1, 30, 256) as gateway):
            self.assertEqual(post(gateway.base, REQUEST)[0], 200)
            report = gateway.report()
        delay.assert_called_once_with(3.0)
        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[0][2], seen[1][2])
        self.assertEqual((report['calls'], report['input'], report['output']), (1, 37, 13))
        attempts = report['events'][0]['attempts']
        self.assertEqual(len(attempts), 2)
        self.assertTrue(attempts[0]['queue_refusal'])
        self.assertIsNone(report['failure'])

    def test_queue_retry_requires_empty_output_and_remaining_budget(self):
        code = 'gateway_concurrency_limit'
        refusal = b'data: {"type":"error","code":"gateway_concurrency_limit"}\n\n'
        partial = b'data: {"type":"response.output_text.delta","delta":"x"}\n\n'
        cases = [(refusal, 3), (partial + refusal, 45), (refusal + partial, 45),
                 (stream(status='failed', error={'code': code}), 45),
                 (refusal.replace(b'"code"', b'"usage":{"input_tokens":4},"code"'), 45)]
        for data, budget in cases:
            with self.subTest(budget=budget), peer((200, data, {})) as (seen, _):
                with self.assertRaises(Failure) as error:
                    Client(key='fixture').exchange(REQUEST, deadline=time.monotonic() + budget, evidence={})
                self.assertEqual(error.exception.reason, code)
                self.assertEqual(len(seen), 1)

    def test_at_most_one_queue_retry(self):
        refusal = b'data: {"type":"error","code":"gateway_concurrency_limit"}\n\n'
        with peer((200, refusal, {})) as (seen, _), patch('rivet.provider.time.sleep'):
            with self.assertRaises(Failure):
                Client(key='fixture', recover=True).respond(REQUEST, 60)
            self.assertEqual(len(seen), 2)

    def test_early_connect_timeout_and_payment_required_are_upstream_failures(self):
        with patch('http.client.HTTPSConnection.connect', side_effect=TimeoutError('connect')):
            with Gateway('fixture', 2, 5, 100) as gateway:
                self.assertGreaterEqual(post(gateway.base, REQUEST)[0], 400)
                self.assertEqual(gateway.report()['reason'], 'upstream_timeout')
        with peer((402, b'', {})) as (seen, _), Gateway('fixture', 2, 5, 100) as gateway:
            self.assertGreaterEqual(post(gateway.base, REQUEST)[0], 400)
            self.assertEqual(gateway.report()['failure'], 'quota')
            self.assertEqual(len(seen), 1)

    def test_gateway_and_direct_requests_cannot_diverge_above_rivet_cap(self):
        with self.assertRaises(Failure):
            Gateway('fixture', 1, 1, 16384)
        with peer((200, stream(), {})) as (seen, base):
            with self.assertRaises(Failure):
                Client(base=base).respond(dict(REQUEST, max_output_tokens=8193), 2)
            self.assertFalse(seen)

    def test_native_replay_normalization_and_redacted_per_call_evidence(self):
        raw = stream()
        body = dict(REQUEST, reasoning={'effort': 'xhigh', 'summary': 'auto'},
                    reasoning_effort='low', store=True, max_output_tokens=999)
        reply = (200, raw, {'Transfer-Encoding': 'chunked'})
        with peer(reply) as (seen, _), Gateway('upstream-fixture', 2, 5, 256) as gateway:
            status, mime, data = post(gateway.base, body)
            self.assertEqual(status, 200)
            self.assertIn('text/event-stream', mime)
            self.assertEqual(data, raw)
            response = Client(base=gateway.base).respond(REQUEST, 2)
            self.assertEqual(response['model'], MODEL)
            report = gateway.report()
        self.assertEqual(len(seen), 2)
        for path, headers, sent in seen:
            self.assertEqual(path, '/v1/responses')
            self.assertEqual(headers['Authorization'], 'Bearer upstream-fixture')
            self.assertNotIn('synthetic-local', str(headers))
            self.assertIs(sent['store'], False)
            self.assertIs(sent['stream'], True)
            self.assertEqual(sent['max_output_tokens'], 256)
            self.assertNotIn('effort', sent.get('reasoning', {}))
            self.assertEqual(sent['model'], 'gpt-6.2-sol')
            self.assertNotIn('reasoning_effort', sent)
        self.assertIsNone(report['failure'])
        self.assertEqual((report['calls'], report['input'], report['output']), (2, 74, 26))
        first, second = report['events']
        self.assertEqual(first['requested_effort'], 'xhigh')
        self.assertIsNone(second['requested_effort'])
        for event in report['events']:
            self.assertIs(event.get('completed'), True)
            self.assertEqual((event['model'], event['effort'], event['sent_effort']), (MODEL, 'medium', None))
            self.assertEqual(event['tool_calls'], 2)
            self.assertEqual(event['usage']['output_tokens_details']['reasoning_tokens'], 6)
            self.assertGreaterEqual(event['elapsed'], 0)
        for text in ('private', 'upstream-fixture', 'synthetic-local', 'результат'):
            self.assertNotIn(text, json.dumps(report, ensure_ascii=False))

    def test_budget_rejection_is_terminal_and_nonstream_returns_json(self):
        with peer((200, stream(), {})) as (seen, _), Gateway('fixture', 1, 5, 100) as gateway:
            status, mime, data = post(gateway.base, dict(REQUEST, stream=False))
            self.assertEqual(status, 200)
            self.assertIn('application/json', mime)
            self.assertEqual(json.loads(data)['id'], 'resp_1')
            for _ in range(2):
                with self.assertRaises(Failure) as error:
                    Client(base=gateway.base).respond(REQUEST, 2)
                self.assertEqual(error.exception.kind, 'budget')
            self.assertEqual(gateway.report()['failure'], 'budget')
            self.assertEqual(gateway.report()['calls'], 1)
            self.assertEqual(len(seen), 1)

    def test_wrong_model_stops_the_slot_before_any_upstream_request(self):
        with peer((200, stream(), {})) as (seen, _), Gateway('fixture', 3, 5, 100) as gateway:
            self.assertGreaterEqual(post(gateway.base, dict(REQUEST, model='other'))[0], 400)
            self.assertGreaterEqual(post(gateway.base, REQUEST)[0], 400)
            self.assertEqual(seen, [])
            self.assertEqual(gateway.report()['failure'], 'protocol')

    def test_slot_deadline_prevents_upstream_dispatch(self):
        with peer((200, stream(), {})) as (seen, _), Gateway('fixture', 1, 0, 100) as gateway:
            self.assertGreaterEqual(post(gateway.base, REQUEST)[0], 400)
            self.assertEqual(gateway.report()['failure'], 'timeout')
            self.assertEqual(seen, [])

    def test_incomplete_generation_keeps_billable_usage_but_is_not_replayed(self):
        raw = stream(status='incomplete', incomplete_details={'reason': 'max_output_tokens'})
        with peer((200, raw, {})) as (seen, _), Gateway('fixture', 3, 5, 13) as gateway:
            status, _, data = post(gateway.base, REQUEST)
            self.assertGreaterEqual(status, 400)
            self.assertNotIn(b'private', data)
            report = gateway.report()
            self.assertEqual((report['failure'], report['reason']), ('budget', 'max_output_tokens'))
            self.assertEqual((report['input'], report['output']), (37, 13))
            self.assertEqual(len(seen), 1)

    def test_report_is_strict_json_even_for_malformed_retry_after(self):
        with peer((429, b'', {'Retry-After': 'Infinity'})) as (_, _base), Gateway('fixture', 1, 0.5, 100) as gateway:
            self.assertGreaterEqual(post(gateway.base, REQUEST)[0], 400)
            json.dumps(gateway.report(), allow_nan=False)

    def test_retry_is_measured_once_per_logical_call(self):
        replies = [(503, b'private', {'Retry-After': '0'}), (200, stream(), {})]
        with peer(*replies) as (seen, _), Gateway('fixture', 1, 5, 100) as gateway:
            self.assertEqual(post(gateway.base, REQUEST)[0], 200)
            report = gateway.report()
            self.assertEqual(len(seen), 2)
            self.assertEqual(report['calls'], 1)
            self.assertEqual(report['output'], 13)
            self.assertIsNone(report['failure'])
            attempts = report['events'][0]['attempts']
            self.assertEqual([item['http'] for item in attempts], [503, 200])
            self.assertNotIn('private', json.dumps(report))

    def test_terminal_failures_and_retry_after_beyond_deadline_never_reissue(self):
        for reply, kind in [((401, b'private', {}), 'auth'),
                            ((429, b'private', {'Retry-After': '60'}), 'rate'),
                            ((200, stream(model='wrong'), {}), 'protocol')]:
            with self.subTest(kind=kind), peer(reply) as (seen, _), Gateway('fixture', 3, 5, 100) as gateway:
                for _ in range(2):
                    status, _, data = post(gateway.base, REQUEST)
                    self.assertGreaterEqual(status, 400)
                    self.assertNotIn(b'private', data)
                self.assertEqual(gateway.report()['failure'], kind)
                self.assertEqual(len(seen), 1)


if __name__ == '__main__':
    unittest.main()
