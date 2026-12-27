"""Exercise Rivet's loopback API with a real workspace and an offline solver."""

import io
import json
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch

from rivet import ide
from rivet.preview import run_python
from rivet.workspace import Workspace


RESULT = {"answer": "Готово", "calls": 2, "input": 17, "output": 5, "verified": True}


class IdeTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory(dir=Path.cwd(), prefix=".rivet-ide-tests-"))
        self.enterContext(patch.object(tempfile, "tempdir", tmp))
        self.root = Path(tmp).resolve() / "проект"
        self.root.mkdir()
        self.source = self.root / "main.py"
        self.source.write_bytes(b"x = 1\n")
        self.ready = self.enterContext(patch.object(ide, "is_ready", return_value=True))
        self.solve = self.enterContext(patch.object(ide, "solve", side_effect=AssertionError))
        self.server = ide.make_server(self.root)
        self.addCleanup(self.server.server_close)
        self.host = f"127.0.0.1:{self.server.server_port}"
        self.thread = threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True)
        self.thread.start()
        self.addCleanup(self.thread.join, 2)
        self.addCleanup(self.server.shutdown)

    def request(self, method, path, body=None, headers=None):
        conn = HTTPConnection("127.0.0.1", self.server.server_port, timeout=15)
        try:
            conn.request(method, path, body, headers or {})
            response = conn.getresponse()
            return response.status, response.headers, response.read()
        finally:
            conn.close()

    def api(self, route, data=None, status=200, **overrides):
        headers = {"Content-Type": "application/json; charset=utf-8",
                   "Origin": f"http://{self.host}", "X-Rivet": self.server.token}
        headers.update(overrides)
        headers = {k: v for k, v in headers.items() if v is not None}
        body = data if isinstance(data, bytes) else json.dumps({} if data is None else data).encode()
        code, meta, raw = self.request("POST", "/api/" + route, body, headers)
        self.assertEqual(meta.get_content_type(), "application/json")
        payload = json.loads(raw)
        self.assertEqual(code, status, (route, payload))
        if code != 200:
            self.assertEqual(set(payload), {"error"})
            self.assertTrue(payload["error"])
        return payload

    def finish(self, job_id):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            job = self.api("job", {"id": job_id})
            if job["done"]:
                return job
        self.fail("Job did not finish")

    def stage(self):
        def edit(workspace, task, **kwargs):
            workspace.write("main.py", "x = 2\n")
            return RESULT

        self.solve.side_effect = edit
        job_id = self.api("ask", {"task": "Измени число"})["id"]
        self.assertEqual(self.finish(job_id)["result"], RESULT)
        return job_id

    def test_api_requires_own_host_origin_token_and_json(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")
        for bad in ({"Host": "elsewhere.invalid"}, {"Origin": "null"}, {"Origin": None},
                    {"Origin": "http://127.0.0.1:1"}, {"X-Rivet": None}, {"X-Rivet": "wrong"}):
            self.api("state", status=403, **bad)
        self.api("state", status=415, **{"Content-Type": "text/plain"})
        self.api("state", b"{", status=400)
        self.api("state", [], status=400)
        self.api("missing", status=404)
        self.api("ask", {"task": "test", "check": "false"}, status=400)
        code, _, raw = self.request("GET", "/api/state")
        self.assertEqual(code, 405)
        self.assertIn("error", json.loads(raw))
        state = self.api("state")
        self.assertEqual(state, {"project": "проект", "root": str(self.root), "files": ["main.py"],
                                 "model": "gpt-6.2-sol", "requestedEffort": None, "ready": True, "changes": [],
                                 "canUndo": False, "history": [], "runs": []})
        self.ready.return_value = False
        self.assertIs(self.api("state")["ready"], False)
        self.ready.side_effect = OSError("private detail")
        self.assertFalse(self.api("state")["ready"])

    def test_static_assets_are_local_and_do_not_embed_auth(self):
        static = self.root / "assets"
        (static / "fonts").mkdir(parents=True)
        (static / "index.html").write_bytes(b"<html></html>")
        assets = {"fonts/demo.woff2": ("font/woff2", b"wOF2"),
                  "app.js": ("text/javascript", b"'use strict'"),
                  "app.css": ("text/css", b"body{}"),
                  "LICENSES.txt": ("text/plain", b"Notices")}
        for name, (_, content) in assets.items():
            (static / name).write_bytes(content)
        (self.root / "outside.html").write_bytes(b"outside")
        with patch.object(ide, "STATIC", static):
            code, headers, raw = self.request("GET", "/")
            self.assertEqual((code, raw), (200, b"<html></html>"))
            policy = headers["Content-Security-Policy"]
            self.assertIn("script-src 'self'", policy)
            self.assertIn("style-src 'self' 'unsafe-inline'", policy)
            self.assertIn("font-src 'self'", policy)
            for name, (mime, content) in assets.items():
                with self.subTest(asset=name):
                    code, headers, raw = self.request("GET", f"/{name}?v=2")
                    self.assertEqual((code, headers.get_content_type(), raw), (200, mime, content))
            self.assertEqual(self.request("GET", "/%2e%2e/outside.html")[0], 404)
            self.assertEqual(self.request("GET", "/", headers={"Host": "other.invalid"})[0], 403)

    def test_save_needs_exact_disk_revision_and_null_only_creates(self):
        file = {"path": "main.py"}
        first = self.api("read", file)
        self.assertEqual(first["text"], "x = 1\n")
        self.assertEqual(self.api("save", {**file, **first}), {"version": first["version"]})
        self.api("save", dict(file, text="oops"), status=400)
        self.api("save", dict(file, text="oops", version=None), status=409)
        self.source.write_bytes(b"x = 9\n")
        self.api("save", dict(file, text="oops", version=first["version"]), status=409)
        self.api("save", dict(file, text="x = 9\n", version=first["version"]), status=409)
        self.assertEqual(self.source.read_bytes(), b"x = 9\n")
        current = self.api("read", file)
        saved = self.api("save", dict(file, text="x = 8\n", version=current["version"]))
        self.assertEqual(self.api("read", file), dict(saved, text="x = 8\n"))
        new = {"path": "new.py", "text": "", "version": None}
        self.api("save", dict(new, version=saved["version"]), status=409)
        self.api("save", new)
        self.api("save", new, status=409)
        self.assertEqual((self.root / "new.py").read_bytes(), b"")

    def test_pending_preview_is_locked_and_never_overwrites_external_edit(self):
        draft = {'id': self.stage()}
        state = self.api("state")
        self.assertEqual(state["changes"][0]["after"], "x = 2\n")
        disk = self.api("read", {"path": "main.py"})
        self.assertEqual(disk["text"], "x = 1\n")
        with patch.object(ide, "_choose_folder", return_value=None):
            for route, params in (("ask", {"task": "next"}), ("save", dict(disk, path="main.py")),
                                  ("undo", {}), ("folder", {})):
                self.api(route, params, status=409)
        self.source.write_bytes(b"x = 7\n")
        self.api("apply", draft, status=409)
        self.assertTrue(self.api("state")["changes"])
        self.api("discard", draft)
        self.assertEqual(self.source.read_bytes(), b"x = 7\n")
        self.assertEqual(self.api("state")["changes"], [])

    def test_pending_verification_survives_reload_only_for_its_own_draft(self):
        def edit(workspace, task, **kwargs):
            workspace.write('main.py', 'x = 2\n')
            return dict(RESULT, verified=False, verification='failed')

        self.solve.side_effect = edit
        draft = self.api('ask', {'task': 'Fix', 'check': True})
        self.finish(draft['id'])
        for _ in range(2):
            self.assertEqual(self.api('state')['verification'], 'failed')
        self.api('discard', draft)
        self.assertNotIn('verification', self.api('state'))
        draft = {'id': self.stage()}
        self.assertEqual(self.api('state')['verification'], 'passed')
        self.api('apply', draft)
        self.assertNotIn('verification', self.api('state'))

    def test_stale_tab_cannot_run_apply_or_discard_replacement_at_same_path(self):
        old = self.stage()
        self.api('discard', {'id': old})
        current = self.stage()
        for stale in ({'id': old}, {}):
            for route in ('preview', 'apply', 'discard'):
                with self.subTest(route=route, stale=stale):
                    self.api(route, {**stale, 'path': 'main.py'}, status=409)
        self.assertEqual(self.source.read_bytes(), b'x = 1\n')
        self.assertEqual(self.api('state')['draftId'], current)
        self.api('apply', {'id': current})
        self.assertEqual(self.api('state')['undoId'], current)
        self.api('undo', {'id': old}, status=409)
        self.assertEqual(self.source.read_bytes(), b'x = 2\n')
        self.api('undo', {'id': current})
        self.assertNotIn('undoId', self.api('state'))

    def test_check_details_follow_only_the_matching_pending_draft(self):
        checks = dict(passed=1, failed=1, stale=0, regressions=1, items=[
            dict(status='failed', regression=True, code='assert result == 2', output='AssertionError')])

        def edit(workspace, task, **kwargs):
            workspace.write('main.py', 'x = 3\n')
            return dict(RESULT, verified=False, verification='failed', checks=checks)

        self.solve.side_effect = edit
        ref = self.api('ask', {'task': 'Fix it', 'check': True})
        self.assertEqual(self.finish(ref['id'])['result']['checks'], checks)
        state = self.api('state')
        self.assertEqual(state.get('checks'), checks)
        self.assertNotIn('AssertionError', str(state['history']))
        self.api('preview', {**ref, 'path': 'main.py'})
        self.assertEqual(self.api('state')['checks'], checks)
        self.api('discard', ref)
        self.assertNotIn('checks', self.api('state'))
        self.stage()
        self.assertNotIn('checks', self.api('state'))
        self.assertEqual(self.source.read_bytes(), b'x = 1\n')

    def test_apply_undo_survives_discard_save_and_chat_clear(self):
        draft = {'id': self.stage()}
        self.api("apply", draft)
        self.assertEqual(self.source.read_bytes(), b"x = 2\n")
        self.api("save", {"path": "notes.txt", "version": None, "text": "keep me"})

        def other(workspace, task, **kwargs):
            workspace.write("later.py", "pass\n")
            return RESULT

        self.solve.side_effect = other
        other_draft = self.api("ask", {"task": "Ещё"})
        self.finish(other_draft['id'])
        self.api("discard", other_draft)
        self.api("clear", {'id': self.api('state')['chatId']})
        self.assertTrue(self.api("state")["canUndo"])
        self.assertEqual(self.api("state")["history"], [])
        self.api("undo", draft)
        self.assertFalse(self.api("state")["canUndo"])
        self.assertEqual(self.source.read_bytes(), b"x = 1\n")
        self.assertEqual((self.root / "notes.txt").read_bytes(), b"keep me")
        self.assertFalse((self.root / "later.py").exists())

    def test_undo_rejects_external_edits(self):
        draft = {'id': self.stage()}
        self.api("apply", draft)
        self.source.write_bytes(b"x = 4\n")
        self.api("undo", draft, status=409)
        self.assertEqual(self.source.read_bytes(), b"x = 4\n")

    def test_job_context_events_and_transcript(self):
        self.api("discard", {'id': self.stage()})
        history = [{"role": "user", "content": "Измени число"},
                   {"role": "assistant", "content": "Готово"}]
        events = [{"kind": "read", "text": "main.py"}, {"kind": "check", "text": "ok"}]
        received = {}

        def answer(workspace, task, *, execute, emit, history, cancel):
            received.update(task=task, execute=execute, history=history)
            for event in events:
                emit(event)
            return RESULT

        self.solve.side_effect = answer
        task = {"task": "Объясни", "active": "main.py", "selection": "x = 1", "check": True}
        job_id = self.api("ask", task)["id"]
        self.assertEqual(self.finish(job_id), {"done": True, "events": events,
                                               "result": RESULT, "error": None})
        self.assertEqual(self.api("job", {"id": job_id})["events"], events)
        self.assertEqual(received["history"], history)
        self.assertIs(received["execute"], True)
        for field in ("task", "active", "selection"):
            self.assertIn(task[field], received["task"])
        self.assertEqual(self.api("state")["history"], history + [
            {"role": "user", "content": "Объясни"}, {"role": "assistant", "content": "Готово"}])

    def test_unknown_tokens_remain_null_in_job_and_reloaded_trace(self):
        def answer(workspace, task, *, emit, **kwargs):
            emit(dict(kind='read', text='main.py'))
            return dict(RESULT, input=inputs, output=outputs)

        self.solve.side_effect = answer
        for inputs, outputs in ((None, 0), (11, None), (None, None)):
            with self.subTest(inputs=inputs, outputs=outputs):
                ref = self.api('ask', dict(task='Объясни'))
                job = self.finish(ref['id'])
                run = self.api('state')['runs'][-1]
                self.assertEqual(run['id'], ref['id'])
                self.assertEqual(run['events'], [dict(kind='read', text='main.py')])
                for reply in (job['result'], run):
                    self.assertEqual((reply['input'], reply['output']), (inputs, outputs))

    def test_provider_forbidden_explains_compatibility_and_survives_reload(self):
        self.solve.side_effect = ide.Failure('auth', 'http_403')
        job = self.finish(self.api('ask', dict(task='Задача'))['id'])
        for part in ('Hollow', 'gpt-6.2-sol', '403', 'совместимость клиента'):
            self.assertIn(part, job['error'])
        self.assertEqual(self.api('state')['failedJob']['error'], job['error'])

    def test_suite_requires_explicit_boolean_check_and_suite(self):
        for options in ({'suite': True}, {'check': False, 'suite': True},
                        {'check': 1, 'suite': True}, {'check': True, 'suite': 1},
                        {'check': True, 'suite': 'false'}, {'suite': None}):
            with self.subTest(options=options):
                self.api('ask', dict(task='Fix', **options), status=400)
        self.solve.assert_not_called()

        def legacy(workspace, task, *, execute, emit, cancel, history):
            return dict(RESULT, answer='checked' if execute else 'disabled')

        self.solve.side_effect = legacy
        for check, answer in ((False, 'disabled'), (True, 'checked')):
            ref = self.api('ask', dict(task='Explain', check=check, suite=False))
            self.assertEqual(self.finish(ref['id'])['result'], dict(RESULT, answer=answer))

    def test_attached_selection_must_match_the_opened_revision_before_start(self):
        saved = self.api('read', {'path': 'main.py'})
        task = dict(task='Объясни выделение', active='main.py', selection='x = 1',
                    sourceVersion=saved['version'], chatId=None)
        self.source.write_bytes(b'x = 1\ny = 2\n')  # The selection alone still matches.
        self.api('ask', task, status=409)
        self.source.unlink()
        self.api('ask', task, status=409)
        self.source.write_bytes(b'x = 1\n')
        self.api('ask', dict(task, sourceVersion=None), status=400)
        self.api('ask', dict(task, active=None), status=400)
        self.solve.assert_not_called()
        self.assertNotIn('activeJob', self.api('state'))
        self.solve.side_effect = lambda *a, **kw: RESULT
        self.assertEqual(self.finish(self.api('ask', task)['id'])['result'], RESULT)
        prompt = self.solve.call_args.args[1]
        self.assertIn('x = 1', prompt)
        self.assertNotIn(task['sourceVersion'], prompt)

    def test_stale_tab_cannot_attach_new_task_to_unseen_history(self):
        self.solve.side_effect = lambda *a, **kw: RESULT
        request = dict(task='Explain', chatId=None)
        previous = self.api('ask', request)
        self.finish(previous['id'])
        self.api('ask', request, status=409)
        updated = dict(request, task='Continue', chatId=previous['id'])
        self.finish(self.api('ask', updated)['id'])
        self.api('ask', updated, status=409)
        self.assertEqual(self.solve.call_count, 2)
        self.assertEqual(len(self.api('state')['history']), 4)

    def test_switch_from_stale_tab_cannot_clear_unseen_history(self):
        draft = {'id': self.stage()}
        self.api('apply', draft)
        with patch.object(ide, '_choose_folder', return_value=self.root.parent) as picker:
            self.api('folder', {'chatId': None}, status=409)
            picker.assert_not_called()
            self.assertEqual(self.api('state')['undoId'], draft['id'])
            self.assertTrue(self.api('folder', {'chatId': draft['id']})['changed'])
            picker.assert_called_once()
        self.assertEqual(self.api('state')['history'], [])

    def test_reload_keeps_turn_events_usage_and_suite_out_of_model_history(self):
        events = [dict(kind='edit', text='main.py'), dict(kind='suite', text='Running tests')]
        checks = dict(passed=1, failed=0, stale=0, regressions=0, items=[])
        suite = dict(ok=False, output='AssertionError: 2 != 1',
                     summary=dict(run=1, failures=1, errors=0, skipped=0, expected_failures=0,
                                  unexpected_successes=0),
                     location=dict(path='main.py', line=1, version=ide._version('x = 2\n')))
        result = dict(RESULT, verified=False, verification='failed', checks=checks, suite=suite)
        received = []

        def edit(workspace, task, *, execute, suite, emit, cancel, history):
            received.append((execute, suite))
            workspace.write('main.py', 'x = 2\n')
            for event in events:
                emit(dict(event, internal='excluded'))
            clock.return_value = 13.75
            return result

        self.solve.side_effect = edit
        with patch.object(ide, 'monotonic', return_value=12.5) as clock:
            draft = self.api('ask', dict(task='Fix', selection='editor only', check=True, suite=True))
            job = self.finish(draft['id'])
        self.assertEqual(received, [(True, True)])
        self.assertEqual(job, dict(done=True, events=events, result=result, error=None))
        run = dict(**draft, index=0, events=events, elapsed=1.25, calls=2, input=17, output=5,
                   verification='failed', checks=checks, suite=suite, decision='pending')
        history = [dict(role='user', content='Fix'), dict(role='assistant', content='Готово')]
        for _ in range(2):
            state = self.api('state')
            self.assertEqual(state['runs'], [run])
            self.assertEqual(state['history'], history)
            self.assertEqual((state['draftId'], state['verification'], state['checks']),
                             (draft['id'], 'failed', checks))
        self.api('apply', draft)
        self.assertEqual(self.api('job', draft), job)
        self.solve.side_effect = lambda *a, **kw: RESULT
        reply = self.api('ask', dict(task='Fix'))
        self.finish(reply['id'])
        self.assertEqual(self.solve.call_args.kwargs['history'], history)
        state = self.api('state')
        self.assertEqual(state['history'], history * 2)
        self.assertEqual(state['runs'][0], dict(run, decision='applied'))
        answer = state['runs'][1].copy()
        self.assertGreaterEqual(answer.pop('elapsed'), 0)
        self.assertEqual(answer, dict(**reply, index=2, events=[], calls=2, input=17, output=5,
                                      verification='passed', decision='answer'))
        self.assertNotIn('checks', state)
        self.assertNotIn('verification', state)
        self.api('undo', draft)
        self.assertEqual(self.api('state')['runs'], [dict(run, decision='undone'), state['runs'][1]])

    def test_cancelled_suite_and_failed_checks_restore_options_without_new_runs(self):
        self.api('discard', {'id': self.stage()})
        before = self.api('state')
        started = threading.Event()

        def interrupted(workspace, task, *, cancel, emit, **kwargs):
            workspace.write('main.py', 'x = 9\n')
            emit(dict(kind='edit', text='partial'))
            started.set()
            cancel.wait(4)
            return RESULT

        self.solve.side_effect = interrupted
        request = dict(task='Fix', check=True, suite=True)
        ref = self.api('ask', request)
        try:
            self.assertTrue(started.wait(2))
            active = self.api('state')['activeJob']
        finally:
            self.api('cancel', ref)
        error = self.finish(ref['id'])['error']
        self.assertEqual(active, {**ref, **request})
        state = self.api('state')
        self.assertEqual(state['failedJob'], {**ref, **request, 'error': error})
        for key in ('runs', 'history', 'changes'):
            self.assertEqual(state[key], before[key])
        self.solve.side_effect = ide.Failure('transport', 'connection')
        ref = self.api('ask', dict(task='Fix', check=True))
        error = self.finish(ref['id'])['error']
        state = self.api('state')
        self.assertEqual(state['failedJob'], dict(**ref, task='Fix', check=True, error=error))
        self.assertEqual(state['runs'], before['runs'])

    def test_duplicate_drafts_and_conflicts_cannot_relabel_another_run(self):
        old = {'id': self.stage()}
        self.api('discard', old)
        current = {'id': self.stage()}
        self.api('apply', old, status=409)
        self.api('discard', old, status=409)
        self.source.write_bytes(b'x = 9\n')
        self.api('apply', current, status=409)
        runs = self.api('state')['runs']
        self.assertEqual([(r['id'], r['decision']) for r in runs],
                         [(old['id'], 'discarded'), (current['id'], 'pending')])
        self.source.write_bytes(b'x = 1\n')
        self.api('apply', current)
        self.api('undo', old, status=409)
        self.source.write_bytes(b'x = 9\n')
        self.api('undo', current, status=409)
        self.assertEqual(self.api('state')['runs'], [runs[0], dict(runs[1], decision='applied')])

    def test_runs_keep_last_successes_with_absolute_indices_even_after_job_eviction(self):
        with patch.object(ide, 'MAX_JOBS', 2):
            draft = {'id': self.stage()}
            self.api('apply', draft)
            second = self.stage()  # Same text on disk: answer without a draft.
            self.solve.side_effect = ide.Failure('transport', 'connection')
            self.finish(self.api('ask', dict(task='Fix'))['id'])
            self.api('job', draft, status=404)
            self.assertEqual([r['id'] for r in self.api('state')['runs']], [draft['id'], second])
            third = self.stage()
            state = self.api('state')
            self.assertEqual(len(state['history']), 6)
            self.assertEqual([(r['id'], r['index'], r['decision']) for r in state['runs']],
                             [(second, 2, 'answer'), (third, 4, 'answer')])
            self.api('undo', draft)
            self.assertEqual(self.api('state')['runs'], state['runs'])

    def test_clear_and_folder_switch_drop_runs_even_with_repeated_chat_text(self):
        draft = {'id': self.stage()}
        self.api('apply', draft)
        self.api('clear', draft)
        self.assertEqual(self.api('state')['runs'], [])
        repeat = self.stage()
        self.api('clear', draft, status=409)
        self.api('undo', draft)
        runs = self.api('state')['runs']
        self.assertEqual([(r['id'], r['index'], r['decision']) for r in runs], [(repeat, 0, 'answer')])
        other = self.root.parent / 'other'
        other.mkdir()
        with patch.object(ide, '_choose_folder', return_value=other):
            self.api('folder')
        self.assertEqual(self.api('state')['runs'], [])
        self.api('apply', {'id': repeat, 'projectRoot': str(self.root)}, status=409)

    def test_cancelled_job_cannot_publish_partial_or_late_result(self):
        started = threading.Event()

        def interrupted(workspace, task, *, execute, emit, cancel, history):
            workspace.write("partial.py", "unfinished")
            emit({"kind": "write", "text": "partial.py"})
            started.set()
            cancel.wait(4)
            return RESULT

        self.solve.side_effect = interrupted
        job_id = self.api("ask", {"task": "test"})
        self.assertTrue(started.wait(2))
        active = self.api("job", job_id)
        self.assertFalse(active["done"])
        self.assertEqual(active["events"][0]["text"], "partial.py")
        state = self.api('state')
        self.assertEqual(state['changes'], [])
        self.assertEqual(state['activeJob'], {**job_id, 'task': 'test', 'check': False})
        self.assertEqual(self.api('job', {'id': state['activeJob']['id']}), active)
        self.api("ask", {"task": "next"}, status=409)
        self.api("discard", status=409)
        self.api("cancel", job_id)
        final = self.finish(job_id["id"])
        self.assertNotIn('activeJob', self.api('state'))
        self.assertIsNone(final["result"])
        self.assertTrue(final["error"])
        self.assertEqual(self.api("state")["history"], [])
        self.assertEqual(self.api("state")["changes"], [])

    def test_failed_solver_releases_lock_and_never_publishes_its_draft(self):
        def fail(workspace, task, *, execute, **kwargs):
            workspace.write("partial.py", "unfinished")
            if execute:
                return RESULT
            raise ide.Failure("config", "missing_key")

        self.solve.side_effect = fail
        job = self.finish(self.api("ask", {"task": "test"})["id"])
        self.assertIsNone(job["result"])
        self.assertIn("missing_key", job["error"])
        self.assertEqual(self.api("state")["changes"], [])
        self.stage()

    def test_completed_error_can_be_recovered_once_the_page_reloads(self):
        self.solve.side_effect = ide.Failure('transport', 'connection')
        ref = self.api('ask', {'task': 'Keep my prompt', 'selection': 'not part of the prompt'})
        error = self.finish(ref['id'])['error']
        state = self.api('state')
        self.assertEqual(state['failedJob'], dict(id=ref['id'], task='Keep my prompt', error=error))
        self.assertEqual(state['history'], [])
        self.api('clear', {'id': state['chatId']})
        self.assertNotIn('failedJob', self.api('state'))

    def test_old_chat_cannot_clear_a_newer_reply_even_after_a_failed_job(self):
        self.solve.side_effect = lambda *a, **kw: RESULT
        self.finish(self.api('ask', {'task': 'A'})['id'])
        first = self.api('state')['chatId']
        self.finish(self.api('ask', {'task': 'B'})['id'])
        second = self.api('state')['chatId']
        self.api('clear', {'id': first}, status=409)
        self.api('clear', status=409)
        self.assertEqual(len(self.api('state')['history']), 4)
        self.solve.side_effect = ide.Failure('rate', 'http_429')
        self.finish(self.api('ask', {'task': 'C'})['id'])
        self.api('clear', {'id': second}, status=409)
        self.assertEqual(self.api('state')['failedJob']['task'], 'C')
        self.api('clear', {'id': self.api('state')['chatId']})
        self.assertEqual(self.api('state')['history'], [])

    def test_project_tests_use_exact_draft_and_leave_agent_verdict_and_disk_alone(self):
        tests = self.root / 'tests'
        tests.mkdir()
        (tests / 'test_api.py').write_bytes(
            b'import unittest, main\nfrom pathlib import Path\nclass API(unittest.TestCase):\n'
            b'    def test_current(self):\n        Path("output.txt").touch()\n        self.assertEqual(main.x, 1)\n')
        (self.root / 'test_smoke.py').write_bytes(
            b'import unittest\nclass Smoke(unittest.TestCase):\n    def test_load(self): import main\n')
        saved = self.api('test', {'id': None})
        self.assertTrue(saved['ok'], saved['output'])
        self.assertIn('Ran 2 tests', saved['output'])
        draft = {'id': self.stage()}
        before = self.api('state')
        self.api('test', {'id': None}, status=409)
        self.api('test', {'id': 'older'}, status=409)
        report = self.api('test', draft)
        self.assertFalse(report['ok'])
        self.assertIn('AssertionError: 2 != 1', report['output'])
        self.assertEqual(self.api('state'), before)
        self.assertFalse((self.root / 'output.txt').exists())
        self.assertEqual(self.source.read_bytes(), b'x = 1\n')
        self.api('discard', draft)
        self.api('test', draft, status=409)
        (tests / '__init__.py').touch()
        self.assertIn('Ran 2 tests', self.api('test', {'id': None})['output'])

    def test_project_tests_do_not_report_empty_skipped_or_interrupted_suite_as_success(self):
        test = self.root / 'test_empty.py'
        for source in ('', 'raise SystemExit(0)', 'import os; os._exit(0)',
                       'import unittest\n@unittest.skip("offline")\nclass C(unittest.TestCase):\n    def test_x(self): pass'):
            with self.subTest(source=source):
                test.write_text(source, encoding='utf-8')
                result = self.api('test', {'id': None})
                self.assertFalse(result['ok'])
                self.assertTrue(result['output'].strip())

    def test_project_tests_reject_an_outdated_editor_before_executing_any_code(self):
        known = self.api('read', {'path': 'main.py'})
        self.source.write_text('x = 2\n', encoding='utf-8')
        with patch.object(ide, 'run_tests', return_value={'ok': True, 'output': 'fresh'}) as run:
            request = {'id': None, 'versions': {'main.py': known['version']}}
            self.api('test', request, status=409)
            self.api('test', {**request, 'versions': {'gone.py': known['version']}}, status=409)
            self.api('test', {**request, 'versions': []}, status=400)
            run.assert_not_called()
            request['versions']['main.py'] = self.api('read', {'path': 'main.py'})['version']
            self.assertEqual(self.api('test', request)['output'], 'fresh')

    def test_navigation_checks_the_tested_version_and_draft_before_showing_source(self):
        saved = self.api('read', {'path': 'main.py'})
        request = dict(path='main.py', id=None, version=saved['version'])
        self.assertEqual(self.api('test-source', request), {**saved, 'draft': False})
        draft_id = self.stage()
        self.api('test-source', request, status=409)
        request['id'] = draft_id
        self.api('test-source', request, status=409)
        request['version'] = ide._version('x = 2\n')
        self.assertEqual(self.api('test-source', request),
                         dict(text='x = 2\n', version=request['version'], draft=True))
        self.assertEqual(self.source.read_bytes(), b'x = 1\n')
        self.api('discard', {'id': draft_id})
        self.api('test-source', request, status=409)
        self.source.write_bytes(b'x = 3\n')
        self.api('test-source', {**request, 'id': None}, status=409)
        self.source.unlink()
        self.api('test-source', {**request, 'id': None}, status=409)

    def test_version_change_while_copying_an_open_file_stops_before_interpreter_start(self):
        expected = self.api('read', {'path': 'main.py'})['version']
        entries = Workspace._entries
        for replacement in (b'x = 2\n', None):
            def changed(workspace):
                if replacement is None:
                    self.source.unlink()
                else:
                    self.source.write_bytes(replacement)
                yield from entries(workspace)

            self.source.write_bytes(b'x = 1\n')
            with (self.subTest(replacement=replacement), patch.object(Workspace, '_entries', changed),
                  patch('rivet.workspace._run', return_value={'ok': False, 'output': 'already ran'}) as run):
                self.api('test', {'id': None, 'versions': {'main.py': expected}}, status=409)
                run.assert_not_called()

    def test_draft_copy_pins_dependencies_but_uses_the_overlay_for_an_open_file(self):
        helper = self.root / 'helper.py'
        helper.write_bytes(b'value = 42\n')
        (self.root / 'test_current.py').write_bytes(
            b'import unittest, main, helper\nclass Suite(unittest.TestCase):\n'
            b'    def test_x(self): self.assertEqual(main.x + helper.value, 44)\n')
        versions = {p: self.api('read', {'path': p})['version'] for p in ('main.py', 'helper.py')}
        request = {'id': self.stage(), 'versions': versions}
        self.assertTrue(self.api('test', request)['ok'])
        entries = Workspace._entries

        def changed(workspace):
            helper.write_bytes(b'value = 99\n')
            yield from entries(workspace)

        with patch.object(Workspace, '_entries', changed):
            self.api('test', request, status=409)
        self.assertEqual(self.source.read_bytes(), b'x = 1\n')

    @unittest.skipUnless(Path('A') == Path('a'), 'Windows path identity')
    def test_source_follows_the_same_draft_after_a_case_only_path_change(self):
        path = self.root / 'test_api.py'
        path.write_bytes(b'pass\n')
        saved = self.api('read', {'path': path.name})['version']
        text = 'import unittest\nclass Case(unittest.TestCase):\n    def test_x(self): self.fail("draft")\n'

        def edit(workspace, *args, **kwargs):
            workspace.write('test_api.py', '# initial draft')
            workspace.write('test_API.py', text)
            return RESULT

        self.solve.side_effect = edit
        job = self.api('ask', {'task': 'Add test'})['id']
        self.finish(job)
        for names in (('test_api.py', 'test_API.py'), ('test_API.py', 'test_api.py')):
            with self.subTest(names=names):
                report = self.api('test', {'id': job, 'versions': dict.fromkeys(names, saved)})
                location = report['location']
                for name in (location['path'], *names):
                    request = {'id': job, 'path': name, 'version': location['version']}
                    self.assertEqual(self.api('test-source', request),
                                     dict(draft=True, text=text, version=ide._version(text)))
                    self.api('test-source', {**request, 'version': saved}, status=409)
        self.assertEqual(path.read_bytes(), b'pass\n')

    def test_run_uses_saved_python_in_disposable_copy(self):
        nested = self.root / "nested"
        nested.mkdir()
        (nested / "sibling.py").write_bytes(b"n = 42\n")
        (nested / "script.py").write_bytes(
            b"from sibling import n\nif __name__ == '__main__':\n"
            b"    print(n)\n    open('result.txt', 'w').close()\n")
        report = self.api("run", {"path": "nested/script.py"})
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["output"].strip(), "42")
        self.assertFalse((self.root / "result.txt").exists())
        self.api("run", {"path": "data.txt"}, status=400)
        self.api("run", {"path": "missing.py"}, status=404)

    def test_run_python_rejects_invalid_paths_with_value_error(self):
        workspace = Workspace(self.root)
        for path in (None, "", str(self.source), "../main.py", "missing.py", "main.py/child.py",
                     "main.py --help", "main.py; echo unsafe", "notes.txt"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                run_python(workspace, path)

    def test_preview_uses_the_whole_draft_without_publishing_or_verifying_it(self):
        original = b"print('saved')\n"
        self.source.write_bytes(original)
        new_script = "tools/пример '2'.py"

        def edit(workspace, task, **kwargs):
            workspace.write("main.py", "from values import n\nif __name__ == '__main__':\n"
                            "    print(n)\n    open('result.txt', 'w').close()\n")
            workspace.write("values.py", "n = 42\n")
            workspace.write(new_script, "from main import n\nprint(n * 2)\n")
            return dict(RESULT, verified=False, verification="not_run")

        self.solve.side_effect = edit
        job_id = self.api("ask", {"task": "Измени программу", "check": False})["id"]
        job = self.finish(job_id)
        before = self.api("state")
        self.assertEqual(before["verification"], "not_run")
        self.assertEqual(self.api("preview", {"id": job_id, "path": "main.py"}), {"ok": True, "output": "42\n"})
        self.assertEqual(self.api("preview", {"id": job_id, "path": new_script}), {"ok": True, "output": "84\n"})
        self.assertEqual(self.api("run", {"path": "main.py"}), {"ok": True, "output": "saved\n"})
        self.api("run", {"path": new_script}, status=404)
        self.assertEqual(self.api("state"), before)
        self.assertEqual(self.api("job", {"id": job_id}), job)
        self.assertEqual(self.source.read_bytes(), original)
        self.assertEqual(list(self.root.iterdir()), [self.source])

    def test_failed_preview_preserves_verified_draft(self):
        def edit(workspace, task, **kwargs):
            workspace.write("main.py", "raise RuntimeError('preview failed')\n")
            return RESULT

        self.solve.side_effect = edit
        self.finish(self.api("ask", {"task": "Измени программу", "check": True})["id"])
        before = self.api("state")
        self.assertEqual(before["verification"], "passed")
        report = self.api("preview", {"id": before['draftId'], "path": "main.py"})
        self.assertFalse(report["ok"])
        self.assertIn("RuntimeError: preview failed", report["output"])
        self.assertEqual(self.api("state"), before)
        self.assertEqual(self.source.read_bytes(), b"x = 1\n")

    def test_preview_requires_an_exact_changed_python_path(self):
        check = self.enterContext(patch.object(Workspace, "check", side_effect=AssertionError))
        self.api("preview", {"path": "main.py"}, status=409)

        def edit(workspace, task, **kwargs):
            workspace.write("tools/new.py", "print(42)\n")
            workspace.write("notes.txt", "print(1)\n")
            return RESULT

        self.solve.side_effect = edit
        self.finish(self.api("ask", {"task": "Добавь файлы"})["id"])
        before = self.api("state")
        draft = {'id': before['draftId']}
        self.api("preview", draft, status=400)
        for path in (None, 1, "", "main.py", "notes.txt", "missing.py", "../main.py",
                     "tools/NEW.py", "tools\\new.py", "./tools/new.py", "tools/new.py --option"):
            with self.subTest(path=path):
                self.api("preview", {**draft, "path": path}, status=400)
        self.assertEqual(self.api("state"), before)
        self.api("discard", draft)
        self.api("preview", {"path": "tools/new.py"}, status=409)
        check.assert_not_called()

    def test_folder_switch_forgets_previous_project(self):
        previous = self.stage()
        self.api("apply", {'id': previous})
        other = self.root.parent / "other"
        other.mkdir()
        with patch.object(ide, "_choose_folder", side_effect=[None, other]):
            self.assertEqual(self.api("folder"), {"changed": False})
            self.assertTrue(self.api("state")["canUndo"])
            self.assertEqual(self.api("folder"), {"changed": True})
        state = self.api("state")
        self.assertEqual(state["root"], str(other))
        self.assertEqual(state["history"], [])
        self.assertEqual(state["files"], [])
        self.assertFalse(state["canUndo"])
        self.api("job", {"id": previous}, status=404)
        self.api('save', {'projectRoot': str(self.root), 'path': 'lost.py', 'text': 'x', 'version': None}, status=409)
        self.assertFalse((other / 'lost.py').exists())

    def test_browser_receives_fragment_but_console_does_not(self):
        logs = io.StringIO()
        with patch.object(ide.webbrowser, "open", return_value=True) as launch, \
                patch.object(ide.ThreadingHTTPServer, "serve_forever"), \
                redirect_stdout(logs), redirect_stderr(logs):
            ide.serve(self.root)
        url = launch.call_args.args[0]
        root, _, fragment = url.partition("#")
        self.assertTrue(root.startswith("http://127.0.0.1:"))
        self.assertTrue(fragment and fragment not in logs.getvalue())

    def test_no_open_prints_the_session_link_without_launching(self):
        logs = io.StringIO()
        with patch.object(ide.ThreadingHTTPServer, "serve_forever", autospec=True) as serve, \
                patch.object(ide.webbrowser, "open") as launch, redirect_stdout(logs):
            ide.serve(self.root, launch=False)
        launch.assert_not_called()
        server = serve.call_args.args[0]
        self.assertTrue(logs.getvalue().strip() == f"{server.origin}/#{server.token}")
        self.assertTrue(server.token != self.server.token)
