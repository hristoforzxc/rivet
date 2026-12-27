"""One loopback Responses endpoint and one shared budget per trial."""

import copy
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from rivet.provider import OUTPUT_TOKENS, Client, Failure


_MAX_REQUEST = 32 * 1024 * 1024
_STATUS = {'protocol': 400, 'auth': 401, 'budget': 402, 'timeout': 408, 'quota': 403,
           'cancelled': 409, 'config': 422, 'rate': 429, 'transport': 502}


class _Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *args):
        pass

    def _send(self, status, payload, mime='application/json'):
        self.close_connection = True
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(payload)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Connection', 'close')
        if status >= 400:
            self.send_header('x-should-retry', 'false')
        self.end_headers()
        self.wfile.write(payload)

    def _body(self):
        if self.headers.get('Transfer-Encoding') or len(self.headers.get_all('Content-Length', [])) != 1:
            raise Failure('protocol', 'invalid_length')
        try:
            length = int(self.headers['Content-Length'])
            if not 0 < length <= _MAX_REQUEST:
                raise Failure('protocol', 'invalid_length')
            raw = self.rfile.read(length)
            body = json.loads(raw.decode('utf-8'))
        except (ValueError, RecursionError):
            raise Failure('protocol', 'invalid_request') from None
        if len(raw) != length or not isinstance(body, dict) or not isinstance(body.get('stream', True), bool):
            raise Failure('protocol', 'invalid_request')
        return body

    def do_POST(self):
        expected_host = f'127.0.0.1:{self.server.server_port}'
        if self.headers.get('Host') != expected_host or self.headers.get('Origin'):
            self._send(403, b'{}')
            return
        if self.path.partition('?')[0] != '/v1/responses':
            self._send(404, b'{}')
            return
        gateway = self.server.gateway
        try:
            body = self._body()
            response, raw = gateway._dispatch(body)
        except Failure as exc:
            kind, reason = gateway._stop(exc)
            error = {'error': {'type': kind, 'code': reason, 'message': reason}}
            self._send(_STATUS[kind], json.dumps(error).encode())
            return
        if body.get('stream', 'text/event-stream' in self.headers.get('Accept', '')):
            self._send(200, raw, 'text/event-stream; charset=utf-8')
        else:
            self._send(200, json.dumps(response).encode())


class _Server(ThreadingHTTPServer):
    def get_request(self):
        request, address = super().get_request()
        request.settimeout(10)
        return request, address

    def handle_error(self, request, client_address):
        # The default traceback can contain request data. Record a code only.
        self.gateway._stop(Failure('transport', 'gateway_connection'))


class Gateway:
    def __init__(self, key: str, calls: int, seconds: float, max_output: int):
        if (type(calls) is not int or calls < 0 or not math.isfinite(seconds) or seconds < 0
                or type(max_output) is not int or not 0 < max_output <= OUTPUT_TOKENS):
            raise Failure('config', 'invalid_budget')
        if not key:
            raise Failure('config', 'missing_key')
        self._client = Client(key=key)
        self._calls = calls
        self._seconds = seconds
        self._max_output = max_output
        self._lock = threading.RLock()
        self._events = []
        self._failure = None
        self._reason = ''

    def __enter__(self):
        self._server = _Server(('127.0.0.1', 0), _Handler)
        self._server.gateway = self
        self.base = f'http://127.0.0.1:{self._server.server_port}/v1'
        self._deadline = time.monotonic() + self._seconds
        self._thread = threading.Thread(target=self._server.serve_forever, args=(0.02,), daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args):
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()
        with self._lock:
            self._deadline = 0

    def _stop(self, exc):
        with self._lock:
            if self._failure is None:
                self._failure, self._reason = exc.kind, exc.reason
            return self._failure, self._reason

    def _dispatch(self, body):
        # Serialize upstream calls, including retries, so a second connection
        # cannot spend past a cap or race a terminal response from the first.
        with self._lock:
            if self._failure:
                raise Failure(self._failure, self._reason)
            event = {}
            try:
                if time.monotonic() >= self._deadline:
                    raise Failure('timeout', 'deadline')
                if len(self._events) >= self._calls:
                    raise Failure('budget', 'call_limit')
                body.pop('max_tokens', None)
                body.pop('max_completion_tokens', None)
                body['max_output_tokens'] = self._max_output
                return self._client.exchange(body, deadline=self._deadline, evidence=event)
            except Failure as exc:
                self._stop(exc)
                raise
            finally:
                if event.get('attempts'):
                    self._events.append(event)

    def report(self) -> dict:
        with self._lock:
            return {
                'failure': self._failure, 'reason': self._reason, 'calls': len(self._events),
                'input': sum(e['usage'].get('input_tokens', 0) for e in self._events),
                'output': sum(e['usage'].get('output_tokens', 0) for e in self._events),
                'events': copy.deepcopy(self._events),
            }
