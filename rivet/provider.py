"""Buffered Responses transport for both Rivet and the comparison gateway."""

import http.client
import json
import math
import os
import re
import socket
import ssl
import threading
import time
from concurrent.futures import Future
from contextlib import closing
from email.utils import parsedate_to_datetime
from pathlib import Path


MODEL = 'gpt-6.2-sol'
DEFAULT_BASE_URL = 'https://hollowapi.cv/v1'
# Hollow selects its default reasoning effort when the field is omitted.
# Keep the observed value in telemetry, but never transmit a requested effort.
EFFORT = None
OUTPUT_TOKENS = 8192
_HTTPS = re.compile(r'https://([A-Za-z0-9][A-Za-z0-9.-]*)(?::([0-9]{1,5}))?((?:/[A-Za-z0-9_-][A-Za-z0-9._-]*)*)/?')
_LOCAL = re.compile(r'http://127\.0\.0\.1:([0-9]{1,5})/v1/?')
_MAX_STREAM = 64 * 1024 * 1024
_CANCEL_POLL = 0.05
_TRANSIENT = {408: 'timeout', 429: 'rate', 500: 'transport', 502: 'transport', 503: 'transport', 504: 'timeout'}
_QUEUE = ('gateway_concurrency_limit', 'gateway_queue_full')
_EFFORTS = ('none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max', 'auto')


class Failure(Exception):
    """Only stable local codes, never server messages, prompts or headers."""

    def __init__(self, kind: str, reason: str):
        self.kind = kind
        self.reason = reason
        super().__init__(f'{kind}: {reason}')


def _key(value: str) -> str:
    value = value.strip() if isinstance(value, str) else ''
    if not value:
        raise Failure('config', 'missing_key')
    if not re.fullmatch(r'[!-~]+', value) or value.startswith('{'):
        raise Failure('config', 'invalid_key')
    return value


def _endpoint(value):
    """Only trusted Hollow settings select the HTTPS origin. Callers get loopback only."""
    if not value:
        raise Failure('config', 'missing_base')
    match = _HTTPS.fullmatch(value) if isinstance(value, str) else None
    if not match or not 1 <= int(match[2] or '443') <= 65535:
        raise Failure('config', 'invalid_base')
    host, port, path = match.groups()
    if any(not label or label.startswith('-') or label.endswith('-') for label in host.split('.')):
        raise Failure('config', 'invalid_base')
    return host.lower(), int(port or '443'), (path or '/v1') + '/responses'


def _settings():
    try:
        config = Path.home() / '.config' / 'opencode' / 'opencode.json'
        data = json.loads(config.read_text(encoding='utf-8-sig'))
        providers = data.get('provider', data.get('providers', {}))
        for name, entry in providers.items():
            if name.casefold() != 'hollow' or not isinstance(entry, dict):
                continue
            settings = entry.get('settings') or entry.get('options') or {}
            if not isinstance(settings, dict):
                raise Failure('config', 'invalid_config')
            return config.parent, settings
    except FileNotFoundError:
        pass
    except (OSError, RuntimeError, ValueError, AttributeError):
        raise Failure('config', 'invalid_config') from None
    return None, {}


def _configured_key(folder, value):
    ref = re.fullmatch(r'\{(env|file):([^{}]+)\}', value.strip()) if isinstance(value, str) else None
    if not ref:
        return _key(value)
    source, location = ref.groups()
    if source == 'env':
        return _key(os.environ.get(location.strip(), ''))
    try:
        path = folder / Path(location.strip()).expanduser()
        return _key(path.read_text(encoding='utf-8-sig'))
    except FileNotFoundError:
        raise Failure('config', 'missing_key') from None
    except (OSError, RuntimeError, ValueError):
        raise Failure('config', 'invalid_config') from None


def _upstream(key=None, *, need_endpoint=True):
    """Resolve both values from the same profile, without any legacy provider fallback."""
    base = os.environ.get('HOLLOW_BASE_URL', '').strip()
    value = _key(key) if key is not None else os.environ.get('HOLLOW_API_KEY', '').strip()
    if not value:
        folder, settings = _settings()
        configured = settings.get('baseURL') or DEFAULT_BASE_URL
        # An environment override alone cannot redirect credentials from disk.
        if base and _endpoint(base) != _endpoint(configured):
            raise Failure('config', 'invalid_base')
        value = _configured_key(folder, settings.get('apiKey'))
        base = configured
    return _key(value), _endpoint(base or DEFAULT_BASE_URL) if need_endpoint else None


def is_ready() -> bool:
    """Check local configuration only. Authentication happens on the first call."""
    try:
        _upstream()
    except Failure:
        return False
    return True


def load_key(*, require_default_endpoint=False) -> str:
    value, endpoint = _upstream(need_endpoint=require_default_endpoint)
    if require_default_endpoint and endpoint != _endpoint(DEFAULT_BASE_URL):
        raise Failure('config', 'non_default_endpoint')
    return value


def valid_observed_effort(value) -> bool:
    """Validate an already sanitized value from a saved event."""
    return value is None or (isinstance(value, str) and value in (*_EFFORTS, 'other'))


def _effort(value):
    # This is the only caller-controlled string recorded in the request metrics.
    return value if value is None or value in _EFFORTS else 'other'


def observed_effort(response) -> str | None:
    """Record optional Hollow telemetry without reflecting arbitrary response text."""
    reasoning = response.get('reasoning')
    if reasoning is None:
        return None
    if not isinstance(reasoning, dict):
        raise Failure('protocol', 'response_effort')
    value = reasoning.get('effort')
    if value is not None and not isinstance(value, str):
        raise Failure('protocol', 'response_effort')
    return _effort(value)


def _prepare(body, event):
    if not isinstance(body, dict) or body.get('model', MODEL) != MODEL:
        raise Failure('protocol', 'request_model')
    request = dict(body, model=MODEL, store=False, stream=True)
    reasoning = request.pop('reasoning', None)
    if reasoning is not None and not isinstance(reasoning, dict):
        raise Failure('protocol', 'invalid_reasoning')
    reasoning = dict(reasoning or {})
    requested = reasoning.pop('effort', None)
    for name in ('reasoning_effort', 'reasoningEffort', 'reasoning.effort', 'effort'):
        alias = request.pop(name, None)
        if requested is None:
            requested = alias
    # The benchmark's contract is provider-selected default effort.  Do not
    # send an effort field (including aliases) to Hollow.
    if reasoning:
        request['reasoning'] = reasoning
    else:
        request.pop('reasoning', None)
    limit = request.setdefault('max_output_tokens', OUTPUT_TOKENS)
    if type(limit) is not int or not 0 < limit <= OUTPUT_TOKENS:
        raise Failure('protocol', 'invalid_output_limit')
    event.update(requested_effort=_effort(requested), sent_effort=reasoning.get('effort'),
                 max_output_tokens=limit, model=None, effort=None, usage={}, tool_calls=0)
    try:
        return json.dumps(request, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()
    except (ValueError, TypeError, RecursionError):
        raise Failure('protocol', 'invalid_request') from None


def _events(raw):
    # SSE joins multiple data fields in an event with a newline. Preserve the
    # original bytes separately, including comments, metadata and delta events.
    name = b''
    lines = []
    for line in (raw.removeprefix(b'\xef\xbb\xbf') + b'\n\n').splitlines():
        if line:
            field, _, value = line.partition(b':')
            if field == b'event':
                name = value.lstrip(b' ')
            elif field == b'data':
                lines.append(value.removeprefix(b' '))
            continue
        data = b'\n'.join(lines).strip()
        if data == b'[DONE]':
            return
        if data:
            try:
                packet = json.loads(data.decode('utf-8'))
                kind = packet.get('type', name.decode('utf-8'))
            except (ValueError, AttributeError, RecursionError):
                raise Failure('protocol', 'invalid_event') from None
            yield kind, packet
        name = b''
        lines.clear()


def _measure(response, event):
    model = response.get('model')
    event['model'] = model if model in (MODEL, None) else 'other'
    output = response.get('output')
    if isinstance(output, list):
        event['tool_calls'] = sum(
            isinstance(item, dict) and isinstance(item.get('type'), str) and item['type'].endswith('_call')
            for item in output
        )
    # Never copy arbitrary metadata from a provider response into a report.
    usage = response.get('usage')
    if isinstance(usage, dict):
        for name in ('input_tokens', 'output_tokens', 'total_tokens'):
            count = usage.get(name)
            if type(count) is int and count >= 0:
                event['usage'][name] = count
        for name, field in (('input_tokens_details', 'cached_tokens'),
                            ('output_tokens_details', 'reasoning_tokens')):
            details = usage.get(name)
            count = details.get(field) if isinstance(details, dict) else None
            if type(count) is int and count >= 0:
                event['usage'][name] = {field: count}


def _stream_failure(error):
    code = error.get('code') or error.get('type') if isinstance(error, dict) else None
    if code == 'insufficient_quota':
        return Failure('quota', 'insufficient_quota')
    if code in _QUEUE:
        return Failure('rate', code)
    if code in ('rate_limit_exceeded', 'rate_limit_error'):
        return Failure('rate', 'rate_limit')
    if code in ('invalid_api_key', 'authentication_error', 'permission_denied'):
        return Failure('auth', 'authentication')
    if code in ('timeout', 'request_timeout'):
        return Failure('timeout', 'upstream_timeout')
    if code in ('server_error', 'overloaded_error'):
        return Failure('transport', 'upstream_error')
    return Failure('protocol', 'response_failed')


def _completed(raw, event):
    result = None
    for kind, packet in _events(raw):
        if kind == 'error' or packet.get('error'):
            raise _stream_failure(packet.get('error') or packet)
        if kind not in ('response.completed', 'response.failed', 'response.incomplete',
                        'response.cancelled', 'response.canceled'):
            continue
        response = packet.get('response')
        if not isinstance(response, dict) or result is not None:
            raise Failure('protocol', 'invalid_completion')
        _measure(response, event)
        status = response.get('status', 'completed')
        if kind == 'response.incomplete' or status == 'incomplete':
            if event['model'] != MODEL:
                raise Failure('protocol', 'response_model')
            event['effort'] = observed_effort(response)
            details = response.get('incomplete_details')
            if isinstance(details, dict) and details.get('reason') == 'max_output_tokens':
                raise Failure('budget', 'max_output_tokens')
            raise Failure('protocol', 'incomplete')
        if kind in ('response.cancelled', 'response.canceled') or status in ('cancelled', 'canceled'):
            raise Failure('cancelled', 'response_cancelled')
        if kind != 'response.completed' or status != 'completed' or response.get('error'):
            raise _stream_failure(response.get('error'))
        # Upstream completion and local acceptance are separate facts.
        event['completed'] = True
        if event['model'] != MODEL:
            raise Failure('protocol', 'response_model')
        event['effort'] = observed_effort(response)
        if not {'input_tokens', 'output_tokens'} <= event['usage'].keys():
            raise Failure('protocol', 'invalid_usage')
        if event['max_output_tokens'] and event['usage']['output_tokens'] > event['max_output_tokens']:
            raise Failure('protocol', 'output_limit_exceeded')
        if not isinstance(response.get('output'), list):
            raise Failure('protocol', 'invalid_output')
        result = response
    if result is None:
        raise Failure('protocol', 'missing_completion')
    return result


def _remaining(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0 or not math.isfinite(remaining):
        raise Failure('timeout', 'deadline')
    return remaining


def _queue_refusal(raw, reason):
    """Require one explicit admission refusal with no generated content or usage."""
    if reason not in _QUEUE:
        return False
    refused = False
    try:
        for kind, packet in _events(raw):
            if refused or kind not in ('response.metadata', 'response.created', 'response.queued',
                                       'response.in_progress', 'response.failed', 'error'):
                return False
            data = packet.get('response', packet)
            if not isinstance(data, dict) or data.get('model') not in (MODEL, None):
                return False
            if any(obj.get(k) for obj in (packet, data) for k in ('usage', 'output', 'delta', 'text')):
                return False
            if kind in ('error', 'response.failed'):
                refused = _stream_failure(data.get('error') or data).reason == reason
                if not refused:
                    return False
    except Failure:
        return False
    return refused


def retryable(attempt):
    """Allow a retry only before the gateway has accepted work."""
    status = attempt['http']
    if status == 200:
        return (type(status) is int and attempt.get('queue_refusal') is True
                and attempt.get('failure') == 'rate' and attempt.get('reason') in _QUEUE)
    if status is None:
        return attempt.get('failure') == 'transport' and attempt.get('reason') == 'connection'
    return (type(status) is int and status in _TRANSIENT and attempt.get('failure') == _TRANSIENT[status]
            and attempt.get('reason') == f'http_{status}')


def _retry_delay(header):
    if header:
        try:
            delay = float(header)
            if math.isfinite(delay) and delay >= 0:
                return delay
        except ValueError:
            try:
                return max(0.0, parsedate_to_datetime(header).timestamp() - time.time())
            except (ValueError, TypeError, OverflowError, OSError):
                pass
    return 1.0


def _interrupt(sock):
    # Socket timeouts alone reset with each read, including SSE keepalives.
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


class Client:
    def __init__(self, key=None, base=None, *, cancel=None, recover=False):
        self._cancel = cancel
        self._recover = recover
        self._port = None
        self._headers = {'Content-Type': 'application/json', 'Accept': 'text/event-stream'}
        if base is None:
            value, (self._host, self._https_port, self._path) = _upstream(key)
            self._headers['Authorization'] = 'Bearer ' + value
        else:
            match = _LOCAL.fullmatch(base) if isinstance(base, str) else None
            if not match or not 1 <= int(match[1]) <= 65535:
                raise Failure('config', 'invalid_base')
            self._port = int(match[1])
            self._path = '/v1/responses'

    def _check_cancelled(self):
        if self._cancel is not None and self._cancel.is_set():
            raise Failure('cancelled', 'cancelled')

    def _post(self, payload, deadline, attempt):
        timeout = _remaining(deadline)
        if self._port is None:
            connection = http.client.HTTPSConnection(self._host, self._https_port, timeout=timeout)
        else:
            connection = http.client.HTTPConnection('127.0.0.1', self._port, timeout=timeout)
        result = Future()
        stopped = threading.Event()
        sock = None

        def send():
            nonlocal sock
            connection.connect()
            # HTTPConnection may detach its socket when reading a closing response.
            sock = connection.sock
            if stopped.is_set():
                return
            self._check_cancelled()
            _remaining(deadline)
            connection.request('POST', self._path, payload, self._headers)
            with connection.getresponse() as response:
                status = attempt['http'] = response.status
                if status != 200:
                    kind = {401: 'auth', 402: 'quota', 403: 'auth', **_TRANSIENT}.get(
                        status, 'transport' if status >= 500 else 'protocol')
                    if self._port is not None:
                        kind = {402: 'budget', 409: 'cancelled', 422: 'config'}.get(status, kind)
                    if status in _TRANSIENT:
                        attempt['retry_after'] = _retry_delay(response.getheader('Retry-After'))
                    raise Failure(kind, f'http_{status}')
                raw = response.read(_MAX_STREAM + 1)
                _remaining(deadline)
                if len(raw) > _MAX_STREAM:
                    raise Failure('protocol', 'stream_too_large')
                if response.length:
                    raise Failure('transport', 'truncated_stream')
                return raw

        def run():
            try:
                with closing(connection):
                    raw = send()
            except BaseException as exc:
                result.set_exception(exc)
            else:
                result.set_result(raw)

        # Wait here rather than inside connect: DNS and TLS setup may block
        # before a socket is available to shut down.
        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        try:
            while True:
                self._check_cancelled()
                remaining = _remaining(deadline)
                if not worker.is_alive():
                    return result.result()
                worker.join(remaining if self._cancel is None else min(remaining, _CANCEL_POLL))
        except TimeoutError:
            _remaining(deadline)
            raise Failure('timeout', 'upstream_timeout') from None
        except ssl.SSLCertVerificationError:
            raise Failure('transport', 'certificate') from None
        except (OSError, http.client.HTTPException):
            _remaining(deadline)
            raise Failure('transport', 'connection') from None
        finally:
            if worker.is_alive():
                stopped.set()
                if sock is not None:
                    _interrupt(sock)
                worker.join(0.1)

    def exchange(self, body: dict, *, deadline: float, evidence: dict) -> tuple[dict, bytes]:
        """Validate once before handing the original stream to a native client."""
        return self._exchange(body, deadline=deadline, evidence=evidence, recover=False)

    def _exchange(self, body, *, deadline, evidence, recover):
        started = time.monotonic()
        evidence.update(attempts=[], failure=None, reason='', completed=False)
        try:
            payload = _prepare(body, evidence)
            while True:
                self._check_cancelled()
                _remaining(deadline)
                attempt = {'http': None}
                evidence['attempts'].append(attempt)
                before = time.monotonic()
                raw = b''
                try:
                    raw = self._post(payload, deadline, attempt)
                    response = _completed(raw, evidence)
                    self._check_cancelled()
                    _remaining(deadline)
                    return response, raw
                except Failure as exc:
                    attempt.update(failure=exc.kind, reason=exc.reason)
                    if exc.kind == 'rate' and _queue_refusal(raw, exc.reason):
                        attempt.update(queue_refusal=True, retry_after=3.0)
                    # Interactive calls get one extra attempt only after two explicit
                    # gateway errors. Reuse the original bytes and absolute deadline.
                    attempts = evidence['attempts']
                    extra = (recover and len(attempts) == 2
                             and all(a['http'] in (502, 503, 504) for a in attempts))
                    delay = attempt.get('retry_after', 1.0)
                    reserve = max(12., time.monotonic() - before) if attempt.get('queue_refusal') else 0.
                    if (self._port is not None or not retryable(attempt) or (len(attempts) > 1 and not extra)
                            or time.monotonic() + delay + reserve >= deadline):
                        raise
                finally:
                    attempt['elapsed'] = time.monotonic() - before
                if self._cancel is None:
                    time.sleep(delay)
                elif self._cancel.wait(delay):
                    raise Failure('cancelled', 'cancelled')
        except Failure as exc:
            evidence.update(failure=exc.kind, reason=exc.reason)
            raise
        finally:
            evidence['elapsed'] = time.monotonic() - started

    def respond(self, body: dict, timeout: float) -> dict:
        deadline = time.monotonic() + timeout
        if self._recover:
            response, _ = self._exchange(body, deadline=deadline, evidence={}, recover=True)
        else:
            response, _ = self.exchange(body, deadline=deadline, evidence={})
        return response
