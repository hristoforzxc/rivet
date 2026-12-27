"""Offline end-to-end checks against the pinned Windows clients."""

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from bench import native
from bench.gateway import Gateway
from rivet.provider import Client


MODEL = "gpt-6.2-sol"
TASK = "Run the local probe.\nCheck UTF-8: орбита."


def _final_command():
    event = {"type": "result", "status": "done", "model": MODEL, "summary": "done"}
    return [sys.executable, "-I", "-S", "-B", "-X", "utf8", "-c", f"print({json.dumps(event)!r})"]


def _events(turn, command):
    """A Responses stream: a real shell call on turn 1, then a final reply."""
    if turn == 1:
        name, args = command
        item = {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": name,
                "arguments": json.dumps(args), "status": "completed"}
        start = dict(item, arguments="", status="in_progress")
    else:
        part = {"type": "output_text", "text": "probe finished", "annotations": [], "logprobs": []}
        item = {"type": "message", "id": "msg_2", "role": "assistant", "status": "completed",
                "content": [part]}
        start = dict(item, status="in_progress", content=[])
    response = {"id": f"resp_{turn}", "object": "response", "created_at": 1700000000,
                "model": MODEL, "status": "in_progress", "output": [], "error": None,
                "incomplete_details": None, "reasoning": {"effort": "medium"}}
    yield "response.created", {"response": response}
    yield "response.output_item.added", {"item": start, "output_index": 0}
    at = {"output_index": 0, "item_id": item["id"]}
    if turn == 1:
        yield "response.function_call_arguments.delta", dict(at, delta=item["arguments"])
        yield "response.function_call_arguments.done", dict(at, arguments=item["arguments"])
    else:
        at["content_index"] = 0
        yield "response.content_part.added", dict(at, part=dict(part, text=""))
        yield "response.output_text.delta", dict(at, delta=part["text"], logprobs=[])
        yield "response.output_text.done", dict(at, text=part["text"], logprobs=[])
        yield "response.content_part.done", dict(at, part=part)
    yield "response.output_item.done", {"item": item, "output_index": 0}
    usage = {"input_tokens": 20, "output_tokens": 8, "total_tokens": 28,
             "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}}
    yield "response.completed", {"response": dict(response, status="completed", output=[item], usage=usage)}


class _Provider(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, bool(self.headers.get("Authorization")), body))
        turn = len(self.server.requests)
        if self.server.reject or turn > 2:
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error":{"message":"fixture-private-diagnostic"}}')
            return
        frames = []
        for index, (event, fields) in enumerate(_events(turn, self.server.command)):
            payload = json.dumps(dict(fields, type=event, sequence_number=index))
            frames.append(f"event: {event}\ndata: {payload}\n\n")
        data = "".join(frames).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class OutcomeTests(unittest.TestCase):
    def test_usage_preserves_final_but_errors_and_new_steps_invalidate_it(self):
        finals = {
            "opencode": [{"type": "text", "part": {"messageID": "m1", "text": "done"}},
                         {"type": "step_finish", "part": {"messageID": "m1", "reason": "stop"}}],
            "freehand": [{"type": "result", "status": "done", "model": MODEL, "summary": "done"}],
        }
        for product, final in finals.items():
            for tail, expected in [(("usage",), True), (("error",), False), (("step_start",), False),
                                   (("usage", "error"), False), (("usage", "step_start"), False)]:
                with self.subTest(product=product, tail=tail):
                    events = final + [{"type": kind} for kind in tail]
                    lines = b"\n".join(json.dumps(event).encode() for event in events)
                    result = native._outcome(product, 0, False, lines)
                    self.assertIs(result["final"], expected, result)

    def test_driver_requires_one_complete_record_and_a_clean_exit(self):
        record = {"code": 0, "timeout": False, "final": True, "detail": "", "verified": True,
                  "verification": "check", "events": {"check": 1}}
        output = json.dumps(record).encode()
        self.assertEqual(native._outcome("rivet", 0, False, output), record)
        for code, timeout, data in [(0, False, output + b"\n" + output),
                                    (0, False, b"fixture-private-diagnostic"),
                                    (0, False, json.dumps(dict(record, final="yes")).encode()),
                                    (1, False, output), (124, True, output)]:
            with self.subTest(code=code, timeout=timeout, data=data):
                result = native._outcome("rivet", code, timeout, data)
                self.assertFalse(result["final"])
                self.assertTrue(result["detail"])
                self.assertNotIn("fixture-private-diagnostic", str(result))

    def test_typed_driver_error_redacts_private_diagnostics(self):
        private = "fixture-private-diagnostic"
        record = {"code": 1, "timeout": False, "final": False, "detail": private,
                  "verified": False, "verification": private, "events": {private: 1}}
        result = native._outcome("rivet", 0, False, json.dumps(record).encode())
        self.assertNotIn(private, json.dumps(result))
        self.assertEqual(result["code"], 1)
        self.assertFalse(result["final"])
        self.assertTrue(result["detail"])


@unittest.skipUnless(os.name == "nt", "the reference installations are Windows executables")
@unittest.skipUnless(os.environ.get('RIVET_NATIVE_TESTS') == '1', 'enable the external CLI suite with RIVET_NATIVE_TESTS=1')
class NativeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=Path.cwd())))
        self.work = self.root / "work space"
        self.work.mkdir()
        self.home = self.root / "home"

    @contextmanager
    def fixture(self, product, *, reject=False):
        with ThreadingHTTPServer(("127.0.0.1", 0), _Provider) as server:
            server.requests = []
            server.reject = reject
            args = {"command": "python3 probe.py"}
            if product == "freehand":
                args["description"] = "Run the environment probe"
            server.command = ("bash" if product == "freehand" else "shell", args)
            thread = threading.Thread(target=server.serve_forever, args=(0.05,))
            thread.start()
            try:
                yield f"http://127.0.0.1:{server.server_port}/v1", server.requests
            finally:
                server.shutdown()
                thread.join()

    def test_stable_installation_identity(self):
        identity = native.identity()
        self.assertEqual(identity["opencode"]["version"], "2.4.5")
        self.assertEqual(identity["freehand"]["version"], "0.1.5")
        for name in ("opencode", "freehand"):
            self.assertRegex(identity[name]["sha256"], r"^[a-f0-9]{64}$")
        self.assertRegex(identity["freehand"]["source_sha256"], r"^[a-f0-9]{64}$")
        command = "import json; from bench.native import identity; print(json.dumps(identity()))"
        again = subprocess.check_output([sys.executable, "-B", "-X", "utf8", "-c", command],
                                        cwd=Path(__file__).resolve().parents[1])
        self.assertEqual(identity, json.loads(again))

    def test_native_tools_and_final_events(self):
        (self.work / "probe.py").write_text(
            "import json, os, pathlib, shutil, sys\n"
            "probe = [sys.version.split()[0], str(pathlib.Path.home()), "
            "all(shutil.which(k) for k in ('git', 'rg', 'python3')), "
            "'RIVET_PARENT_MARKER' in os.environ]\n"
            "pathlib.Path('probe.json').write_text(json.dumps(probe))\n"
            "print('tool-output-841')\n", encoding="utf-8")
        if "RIVET_PARENT_MARKER" not in os.environ:
            os.environ["RIVET_PARENT_MARKER"] = "exclude"
            self.addCleanup(os.environ.pop, "RIVET_PARENT_MARKER")
        for product in ("opencode", "freehand"):
            with (self.subTest(product=product), self.fixture(product) as (base, calls),
                  patch("bench.gateway.Client", return_value=Client(base=base)),
                  Gateway("fixture", 2, 30, 1024) as gateway):
                marker = self.work / "probe.json"
                marker.unlink(missing_ok=True)
                result = native.run(product, self.work, self.home, gateway.base, TASK, 30)
                self.assertEqual(result["code"], 0, result)
                self.assertTrue(result["final"], result)
                self.assertFalse(result["timeout"])
                self.assertNotIn("probe finished", result["detail"])
                self.assertEqual(len(calls), 2)
                if product == "freehand":
                    self.assertTrue(any(e["requested_effort"] for e in gateway.report()["events"]))
                for path, auth, body in calls:
                    self.assertEqual(path, "/v1/responses")
                    self.assertFalse(auth)
                    self.assertEqual(body["model"], MODEL)
                    self.assertTrue(body["stream"])
                    tools = {t["name"] for t in body["tools"]}
                    self.assertFalse(tools & {"task", "execute", "webfetch", "websearch"}, tools)
                    self.assertFalse(any(t.startswith(("subagent", "automation_", "generate_"))
                                         for t in tools), tools)
                    self.assertNotIn("effort", body.get("reasoning", {}))
                    for alias in ("reasoning_effort", "reasoningEffort", "reasoning.effort", "effort"):
                        self.assertNotIn(alias, body)
                self.assertIn("орбита", json.dumps(calls[0][2]["input"], ensure_ascii=False))
                results = [i for i in calls[1][2]["input"] if i.get("type") == "function_call_output"]
                self.assertEqual([i["call_id"] for i in results], ["call_1"])
                self.assertIn("tool-output-841", str(results[0]["output"]))
                version, home, has_tools, leaked = json.loads(marker.read_text())
                self.assertEqual(version, '.'.join(map(str, sys.version_info[:3])))
                self.assertTrue(Path(home).is_relative_to(self.home))
                self.assertTrue(has_tools)
                self.assertFalse(leaked)
                self.assertFalse(any(self.home.iterdir()))

    def test_zero_timeout_does_not_launch_or_create_a_profile(self):
        with patch("_winapi.CreateProcess", side_effect=AssertionError("unexpected launch")):
            result = native.run("opencode", self.work, self.home, "http://127.0.0.1:1/v1", TASK, 0)
        self.assertEqual(result, {"code": 124, "timeout": True, "final": False, "detail": "deadline"})
        self.assertFalse(self.home.exists())

    def test_probe_budget_starts_after_setup_and_survives_cleanup_failure(self):
        prepare = native._environment
        cleanup = tempfile.TemporaryDirectory.cleanup

        def slow_setup(home):
            env = prepare(home)
            clock.perf_counter.return_value += 60
            return env

        def locked_profile(directory):
            cleanup(directory)
            raise PermissionError("fixture-private-diagnostic")

        with (patch.object(native, "time") as clock, patch.object(native, "_environment", slow_setup),
              patch.object(tempfile.TemporaryDirectory, "cleanup", locked_profile),
              patch.object(native, "_configure", return_value=_final_command())):
            clock.perf_counter.return_value = 10
            result = native.run("freehand", self.work, self.home, "http://127.0.0.1:1/v1", TASK, 15)
        self.assertTrue(result["final"], result)

    def test_measured_counts_configuration_and_stops_before_job_cleanup(self):
        import _winapi

        wait = _winapi.WaitForSingleObject

        def configure(*args):
            clock.perf_counter.return_value = 12
            return _final_command()

        def delayed_wait(*args):
            status = wait(*args)
            # The first wait observes the CLI exit. Reaping the job takes the
            # clock past the deadline, without changing the observed outcome.
            clock.perf_counter.return_value = 15 if clock.perf_counter.return_value == 12 else 40
            return status

        with (native.profile(self.work, self.home) as env, patch.object(native, "time") as clock,
              patch.object(native, "_configure", configure), patch.object(_winapi, "WaitForSingleObject", delayed_wait)):
            clock.perf_counter.return_value = 10
            result, elapsed = native.measured("freehand", self.work, env, "http://127.0.0.1:1/v1", TASK, 10, 30, 2)
            self.assertEqual(clock.perf_counter(), 40)
        self.assertTrue(result["final"], result)
        self.assertEqual(elapsed, 5)
        self.assertFalse(any(self.home.iterdir()))

    def test_measured_submillisecond_budget_checks_the_exit_time(self):
        import _winapi

        wait = _winapi.WaitForSingleObject
        started, deadline = 10.0, 10.0004

        def observe_exit(handle, milliseconds):
            if clock.perf_counter.return_value == started:
                # Deliver a real, successful exit on either side of the same
                # fractional deadline, independent of Windows scheduler jitter.
                status = wait(handle, 5000)
                self.assertNotEqual(status, _winapi.WAIT_TIMEOUT)
                clock.perf_counter.return_value = exited
                return status
            return wait(handle, milliseconds)

        for exited, expired in ((10.0002, False), (10.0008, True)):
            with (self.subTest(exited=exited), native.profile(self.work, self.home) as env,
                  patch.object(native, "time") as clock, patch.object(native, "_configure", return_value=_final_command()),
                  patch.object(_winapi, "WaitForSingleObject", observe_exit)):
                clock.perf_counter.return_value = started
                result, elapsed = native.measured("freehand", self.work, env, "http://127.0.0.1:1/v1", TASK,
                                                  started, deadline, 2)
                self.assertEqual(result["timeout"], expired, result)
                self.assertEqual(result["final"], not expired, result)
                self.assertEqual(elapsed, (deadline if expired else exited) - started)

    def test_job_wait_failure_preserves_exit_and_closes_job(self):
        import _winapi

        wait, close = _winapi.WaitForSingleObject, _winapi.CloseHandle
        process = job = None
        closed = []

        def fail_job_wait(handle, milliseconds):
            nonlocal process, job
            if process is None:
                process = handle
            if handle != process:
                job = handle
                raise OSError(5, "fixture-private-diagnostic")
            return wait(handle, milliseconds)

        def track_close(handle):
            close(handle)
            closed.append(handle)

        try:
            with (patch.object(native, "_configure", return_value=_final_command()),
                  patch.object(_winapi, "WaitForSingleObject", fail_job_wait),
                  patch.object(_winapi, "CloseHandle", track_close)):
                result = native.run("freehand", self.work, self.home, "http://127.0.0.1:1/v1", TASK, 15)
            self.assertIsNotNone(job)
            self.assertTrue(result["final"], result)
            self.assertIn(job, closed)
        finally:
            if job is not None and job not in closed:
                close(job)

    def test_measured_expired_budget_never_launches(self):
        with (native.profile(self.work, self.home) as env, patch.object(native, "time") as clock,
              patch("_winapi.CreateProcess", side_effect=AssertionError("unexpected launch"))):
            clock.perf_counter.return_value = 30
            for product in ("freehand", "opencode", "rivet"):
                result, elapsed = native.measured(product, self.work, env, "http://127.0.0.1:1/v1", TASK, 10, 15, 2)
                self.assertTrue(result["timeout"], result)
                self.assertEqual(elapsed, 5)

    def test_measured_running_timeout_stops_at_the_deadline(self):
        command = [sys.executable, "-I", "-S", "-B", "-X", "utf8", "-c", "import time; time.sleep(5)"]
        with native.profile(self.work, self.home) as env, patch.object(native, "_configure", return_value=command):
            started = time.perf_counter()
            deadline = started + 0.25
            result, elapsed = native.measured("opencode", self.work, env, "http://127.0.0.1:1/v1", TASK,
                                              started, deadline, 2)
        self.assertTrue(result["timeout"], result)
        self.assertFalse(result["final"])
        self.assertEqual(elapsed, deadline - started)

    def test_measured_rivet_bootstrap_and_profile(self):
        # Stand in for the study driver; this process only reports its inputs.
        package = self.root / "fixture client" / "bench"
        package.mkdir(parents=True)
        expected = {"code": 0, "timeout": False, "final": True, "detail": "", "verified": True,
                    "verification": "check", "events": {"check": 2}}
        (package / "driver.py").write_text(
            "import json, os, sys\n"
            "def main(base, deadline, calls):\n"
            "    assert sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode and sys.flags.utf8_mode\n"
            "    assert 'RIVET_PARENT_MARKER' not in os.environ\n"
            "    with open('probe.json', 'w') as f:\n"
            "        json.dump([base, deadline, calls, os.environ['HOME'], sys.stdin.read()], f)\n"
            f"    print({json.dumps(expected)!r})\n", encoding="utf-8")
        base = "http://127.0.0.1:1/v1"
        with (patch.object(native, "__file__", str(package / "native.py")),
              patch.dict(os.environ, RIVET_PARENT_MARKER="exclude"), native.profile(self.work, self.home) as env):
            started = time.perf_counter()
            deadline = started + 15
            result, elapsed = native.measured("rivet", self.work, env, base, TASK, started, deadline, 7)
            self.assertEqual(result, expected)
            self.assertLess(elapsed, 15)
            self.assertEqual(json.loads((self.work / "probe.json").read_text()), [base, deadline, 7, env["HOME"], TASK])
        self.assertFalse(any(self.home.iterdir()))

    def test_expired_deadline_after_setup_skips_process_creation(self):
        missing = str(self.work / "not-installed.exe")
        result = native._invoke([missing], self.work, {"TEMP": str(self.root)}, TASK, 0)
        self.assertEqual(result, (124, True, b""))

    def test_deadline_expiring_during_launch_never_resumes_process(self):
        import ctypes
        import _winapi

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        create = _winapi.CreateProcess

        def launch(*args):
            process = create(*args)
            clock.perf_counter.return_value = 11
            return process

        with (patch.object(native, "time") as clock,
              patch.object(_winapi, "CreateProcess", launch),
              patch.object(ctypes, "WinDLL", return_value=kernel),
              patch.object(kernel, "ResumeThread", side_effect=AssertionError("resumed too late"))):
            clock.perf_counter.return_value = 10
            result = native.run("freehand", self.work, self.home, "http://127.0.0.1:1/v1", TASK, 1)
        self.assertEqual(result, {"code": 124, "timeout": True, "final": False, "detail": "deadline"})
        self.assertFalse(any(self.home.iterdir()))

    def test_timeout_closes_the_running_tool_and_removes_profile(self):
        import _winapi

        # Exercise real termination only once the tool holds a file open. CLI startup
        # can exceed five seconds on a busy machine. The real clock is tested separately.
        wait = _winapi.WaitForSingleObject
        for product in ("opencode", "freehand"):
            with self.subTest(product=product), self.fixture(product) as (base, calls), socket.socket() as ready:
                ready.bind(('127.0.0.1', 0))
                ready.listen(1)
                ready.settimeout(20)
                (self.work / 'probe.py').write_text(
                    "import socket\n"
                    "with open('running', 'wb') as marker:\n"
                    "    marker.write(b'ready')\n"
                    "    marker.flush()\n"
                    f"    with socket.create_connection({ready.getsockname()!r}, timeout=30) as signal:\n"
                    "        signal.recv(1)\n", encoding='utf-8')
                started = False

                def expire_after_start(handle, milliseconds):
                    nonlocal started
                    if started:
                        return wait(handle, milliseconds)  # Real cleanup waits for process and job.
                    started = True
                    child, _ = ready.accept()
                    self.addCleanup(child.close)
                    return wait(handle, 0)

                with patch.object(_winapi, 'WaitForSingleObject', expire_after_start):
                    result = native.run(product, self.work, self.home, base, TASK, 30)
                self.assertTrue(result["timeout"], result)
                self.assertFalse(result["final"])
                self.assertEqual(len(calls), 1)
                marker = self.work / "running"
                self.assertEqual(marker.read_bytes(), b"ready")
                marker.unlink()
                self.assertFalse(any(self.home.iterdir()))

    def test_intermediate_output_and_incomplete_steps_are_not_final(self):
        cases = [
            ("opencode", [{"type": "text", "part": {"messageID": "m1", "text": "working"}},
                          {"type": "step_finish", "part": {"messageID": "m1", "reason": "tool-calls"}},
                          {"type": "step_start"},
                          {"type": "step_finish", "part": {"messageID": "m2", "reason": "stop"}}]),
            ("opencode", [{"type": "step_finish", "part": None}]),
            ("freehand", [{"type": "text", "text": "working"}]),
            ("freehand", [{"type": "result", "status": "stopped_max_turns", "model": MODEL,
                          "summary": "limit reached"}]),
        ]
        for product, events in cases:
            with self.subTest(product=product, events=events):
                lines = b"\n".join(json.dumps(event).encode() for event in events)
                result = native._outcome(product, 0, False, lines)
                self.assertFalse(result["final"], result)
                self.assertTrue(result["detail"])

    def test_provider_error_is_not_a_final_or_a_diagnostic_leak(self):
        for product in ("opencode", "freehand"):
            with self.subTest(product=product), self.fixture(product, reject=True) as (base, calls):
                result = native.run(product, self.work, self.home, base, TASK, 30)
                self.assertEqual(len(calls), 1)
                self.assertFalse(calls[0][1])
                self.assertFalse(result["final"], result)
                self.assertFalse(result["timeout"])
                self.assertTrue(result["detail"])
                self.assertNotIn("fixture-private-diagnostic", result["detail"])

    def test_invalid_endpoint_and_overlapping_state_are_rejected(self):
        for base in ("https://example.invalid/v1", "http://127.0.0.1:1@elsewhere/v1",
                     "http://127.0.0.1:0/v1", "http://127.0.0.1:65536/v1"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                native.run("opencode", self.work, self.home, base, TASK, 1)
        with self.assertRaises(ValueError):
            native.run("freehand", self.work, self.work / "state", "http://127.0.0.1:1/v1", TASK, 1)
