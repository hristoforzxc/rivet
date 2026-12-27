import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from rivet.agent import solve
from rivet.provider import Failure
from rivet.workspace import Workspace


def call(number, name, **args):
    return {"type": "function_call", "id": f"fc_{number}", "call_id": f"call_{number}",
            "name": name, "arguments": json.dumps(args), "status": "completed"}


def edit(number, path, new, old=None, **extra):
    return call(number, "edit", edits=[{"path": path, "old": old, "new": new}], **extra)


def outputs(request):
    return {item["call_id"]: json.loads(item["output"]) for item in request["input"]
            if item.get("type") == "function_call_output"}


class Script:
    """Completed Responses turns, including stateless function-call round trips."""

    def __init__(self, *turns):
        self.turns = iter(turns)
        self.requests = []
        self.timeouts = []

    def respond(self, body, timeout):
        self.requests.append(json.loads(json.dumps(body)))
        self.timeouts.append(timeout)
        turn = next(self.turns)
        if callable(turn):
            turn = turn(body)
        if isinstance(turn, str):
            turn = [{"type": "message", "role": "assistant", "status": "completed",
                     "content": [{"type": "output_text", "text": turn}]}]
        return {"status": "completed", "model": "gpt-6.2-sol", "output": turn,
                "usage": {"input_tokens": 19, "output_tokens": 7}}


class AgentTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "calc.py"
        self.path.write_text("def increment(x):\n    return x - 1\n", encoding="utf-8")
        self.ws = Workspace(self.root)

    def test_preload_edit_and_check_use_staged_files_without_applying(self):
        history = [{"role": "user", "content": "Какой модуль?"},
                   {"role": "assistant", "content": "calc.py"}]
        events = []
        client = Script([
            {"type": "reasoning", "id": "rs_1", "summary": []},
            call(1, "edit", edits=[
                {"path": "calc.py", "old": "x - 1", "new": "x + 1"},
                {"path": "extra.py", "old": None, "new": "from calc import increment\n"},
            ], check="from extra import increment\nassert increment(-1) == 0\nprint('staged-ok')"),
        ], "Готово.")
        result = solve(self.ws, "Исправь инкремент", client=client, execute=True,
                       emit=events.append, history=history, limit=2)
        self.assertEqual(result.get('checks'), {
            'passed': 1, 'failed': 0, 'stale': 0, 'regressions': 0,
            'items': [{'status': 'passed', 'regression': False,
                       'code': "from extra import increment\nassert increment(-1) == 0\nprint('staged-ok')",
                       'output': ''}]})
        self.assertEqual({k: v for k, v in result.items() if k != 'checks'},
                         {"answer": "Готово.", "calls": 2, "input": 38,
                          "output": 14, "verified": True, "verification": "passed"})
        first, last = client.requests
        self.assertIn("return x - 1", json.dumps(first["input"]))
        self.assertEqual([i["content"] for i in first["input"] if i.get("role") == "assistant"],
                         ["calc.py"])
        self.assertIn("Исправь инкремент", json.dumps(first["input"], ensure_ascii=False))
        for request in client.requests:
            self.assertEqual(request["model"], "gpt-6.2-sol")
            self.assertEqual(request["max_output_tokens"], 8192)
            self.assertIs(request["store"], False)
            self.assertNotIn("reasoning", request)
            self.assertNotIn("effort", request)
            self.assertNotIn("reasoning_effort", request)
        self.assertIn("staged-ok", outputs(last)["call_1"]["check"]["output"])
        self.assertIn("x + 1", self.ws.read("calc.py"))
        self.assertIn("x - 1", self.path.read_text(encoding="utf-8"))
        self.assertFalse((self.root / "extra.py").exists())
        self.assertIn("check", {e["kind"] for e in events})
        self.assertTrue(all(set(e) == {"kind", "text"} and isinstance(e["text"], str)
                            for e in events))

    def test_disabled_execution_enforced_for_both_routes_and_no_apply(self):
        client = Script([edit(1, "note.txt", "staged"), call(2, "check", code="pass"),
                         call(3, "apply"), edit(4, "other.txt", "x", check="pass")], "Done")
        with patch.object(Workspace, "check", side_effect=AssertionError("check not permitted")):
            result = solve(self.ws, "Make a note", client=client)
        self.assertFalse(result["verified"])
        self.assertEqual(result["verification"], "disabled")
        self.assertNotIn("check", [t["name"] for t in client.requests[0]["tools"]])
        replies = outputs(client.requests[1])
        self.assertEqual([replies[f"call_{i}"]["ok"] for i in range(1, 5)],
                         [True, False, False, False])
        self.assertEqual(self.ws.read("note.txt"), "staged")
        self.assertFalse((self.root / "note.txt").exists())

    def test_truthy_string_is_not_execution_permission(self):
        client = Script("No action")
        with self.assertRaises(ValueError):
            solve(self.ws, "Check", client=client, execute="false")
        self.assertEqual(client.requests, [])

    def test_first_turn_cannot_waste_a_file_lookup_in_an_empty_project(self):
        self.path.unlink()
        for execute in (False, True):
            with self.subTest(execute=execute):
                client = Script([edit(1, 'hello.txt', 'Hello')], [call(2, 'read', path='hello.txt', offset=0)], 'OK')
                solve(Workspace(self.root), 'Write a greeting', client=client, execute=execute, limit=3)
                first, second, last = client.requests
                offered = {t['name'] for t in first['tools']}
                self.assertNotIn('files', offered)
                self.assertNotIn('read', offered)
                self.assertNotIn('search', offered)
                self.assertIn('edit', offered)
                self.assertTrue({'read', 'files', 'search'} <= {t['name'] for t in second['tools']})
                self.assertEqual(outputs(last)['call_2']['text'], 'Hello')
        self.path.write_bytes(b'x' * 25000)
        client = Script([call(1, 'read', path='calc.py', offset=0)], 'Inspected')
        solve(Workspace(self.root), 'Inspect calc.py', client=client)
        self.assertIn('read', [t['name'] for t in client.requests[0]['tools']])
        self.assertTrue(outputs(client.requests[1])['call_1']['ok'])

    def test_search_is_literal_paged_and_uses_current_allowed_text(self):
        (self.root / 'data.txt').write_bytes(b'other\r\n' + b'item .*\r\n' * 90)
        (self.root / '.hidden').write_bytes(b'item .*')
        (self.root / 'binary.txt').write_bytes(b'\0item .*')
        events, matches = [], []

        def read_page(body):
            page = list(outputs(body).values())[-1]
            self.assertTrue(page['ok'], page)
            self.assertLessEqual(len(page['matches']), 40)
            matches.extend(page['matches'])
            if page['next_offset'] is None:
                return 'Found'
            self.assertEqual(page['next_offset'], len(matches))
            return [call(4 + len(matches), 'search', query='.*', offset=page['next_offset'])]

        client = Script([call(1, 'files', query='data'), edit(2, 'calc.py', '# .*\n'),
                         edit(3, 'new.txt', 'д' * 20000 + '.* tail'), call(4, 'search', query='.*', offset=0)],
                        *([read_page] * 8))
        with patch.object(self.ws, 'check', side_effect=AssertionError('unexpected execution')):
            solve(self.ws, 'Find literal occurrences', client=client, emit=events.append)
        self.assertIn('search', {tool['name'] for tool in client.requests[0]['tools']})
        self.assertEqual([(m['path'], m['line']) for m in matches],
                         [('calc.py', 1), *(('data.txt', n) for n in range(2, 92)), ('new.txt', 1)])
        self.assertTrue(all('.*' in m['text'] and len(m['text']) <= 320 for m in matches))
        self.assertEqual(matches[1]['text'], 'item .*')
        self.assertTrue({'files', 'search'} <= {event['kind'] for event in events})
        self.assertIn('x - 1', self.path.read_text(encoding='utf-8'))

    def test_search_invalid_arguments_and_no_matches(self):
        bad = [dict(query=''), dict(query=2), dict(query='x\ny'), dict(query='x' * 257),
               dict(query='x', offset=True), dict(query='x', offset=-1)]
        client = Script([*(call(n, 'search', **args) for n, args in enumerate(bad)),
                         call(10, 'search', query='INCREMENT')], 'None')
        solve(self.ws, 'Look for uppercase name', client=client)
        results = outputs(client.requests[1])
        self.assertEqual(results.pop('call_10'), {'ok': True, 'matches': [], 'next_offset': None})
        self.assertTrue(all(not r['ok'] and r['error'] for r in results.values()))

    def test_search_preserves_prior_read_for_concurrent_whole_file_edit(self):
        for query in ('does-not-exist', 'value'):
            with self.subTest(query=query):
                self.path.write_bytes(b'value=1\n')
                ws = Workspace(self.root)

                def change_on_disk(body):
                    self.assertIn('value=1', str(body['input']))
                    self.path.write_bytes(b'value=2\n# new comment\n')
                    return [call(1, 'search', query=query), edit(2, 'calc.py', 'value=3\n')]

                client = Script(change_on_disk, 'Report')
                solve(ws, 'Change value', client=client)
                result = outputs(client.requests[1])
                self.assertEqual(len(result['call_1']['matches']), int(query == 'value'))
                self.assertFalse(result['call_2']['ok'])
                self.assertIn('File changed since read', result['call_2']['error'])
                self.assertEqual(ws.changes(), [])

    def test_search_without_matches_does_not_pin_all_project_text(self):
        for i in range(20):
            (self.root / f'other{i}.txt').write_bytes(b'x' * 131072)
        client = Script([call(1, 'search', query='not here')], 'No matches')
        solve(self.ws, 'Find a string', client=client)
        self.assertEqual(outputs(client.requests[1])['call_1']['matches'], [])
        self.assertEqual(len(self.ws._seen), 0)

    def test_large_tree_routes_a_dotted_import_to_the_right_method_without_sending_bodies(self):
        for i in range(215):
            (self.root / f'aaa_module_{i:03}.py').write_bytes(b'# other project text')
        source = ('# ранний заголовок 🌿\r\n' * 1500 +
                  'class EnPrinter:\r\n    def format_price(self): return 1\r\n' + '# gap\r' * 3500 +
                  'class FrenchPrinter:\r\n    async def format_price(self):\r\n        return "unrelated body"\r\n')
        path = 'src/market/formatting.py'
        (self.root / path).parent.mkdir(parents=True)
        (self.root / path).write_bytes(source.encode())
        (self.root / 'formatting.py').write_bytes(b'raise AssertionError("wrong package")')

        def pick(body):
            snap = json.loads(body['input'][0]['content'].split('\n', 1)[1])
            self.assertLess(len(body['input'][0]['content']), 2400)
            self.assertNotIn('unrelated body', str(snap))
            self.assertEqual(snap['next_offset'], len(snap['files']))
            hit = snap['related'][0]
            self.assertEqual(hit['path'], path)
            anchor = hit['definitions'][0]
            self.assertEqual(anchor['name'], 'FrenchPrinter.format_price')
            return [call(1, 'read', path=path, offset=anchor['read_offset']),
                    call(2, 'files', offset=snap['next_offset'])]

        client = Script(pick, 'Read')
        solve(self.ws, 'Fix the French price formatter.\nfrom market.formatting import FrenchPrinter', client=client)
        replies = outputs(client.requests[1])
        self.assertIn('async def format_price', replies['call_1']['text'])
        self.assertIn('unrelated body', replies['call_1']['text'])
        first = json.loads(client.requests[0]['input'][0]['content'].split('\n', 1)[1])
        self.assertEqual(first['files'] + replies['call_2']['files'], self.ws.files())

    def test_navigation_is_bounded_and_does_not_invent_missing_or_disallowed_files(self):
        for i in range(35):
            (self.root / f'lib{i}.py').write_bytes(b'not valid (')
        (self.root / 'credentials.py').write_bytes(b'def secret_method(): return 43')
        self.ws.write('project/new.py', 'def real_entry(): return 1\n' + '# more\n' * 4000)
        client = Script('Done')
        solve(self.ws, 'Review project/new.py real_entry, lib9.py, missing.py, credentials.py and '
              + ' '.join(f'lib{i}.py' for i in range(35)), client=client)
        snap = json.loads(client.requests[0]['input'][0]['content'].split('\n', 1)[1])
        self.assertLessEqual(len(snap['related']), 5)
        hits = {entry['path']: entry for entry in snap['related']}
        self.assertIn('lib9.py', hits)
        self.assertNotIn('definitions', hits['lib9.py'])
        self.assertNotIn('missing.py', hits)
        self.assertNotIn('credentials.py', str(snap))
        self.assertIn('real_entry', str(hits['project/new.py']))
        self.assertNotIn('return 1', str(snap))

    def test_navigation_does_not_hide_a_referenced_path_past_the_initial_page(self):
        for i in range(95):
            (self.root / f'alpha_{i}.txt').write_bytes(b'data')
        (self.root / 'ui').mkdir()
        (self.root / 'ui/colors.ts').write_bytes(b'export const BACKGROUND = "blue"')
        client = Script('Done')
        solve(self.ws, 'Explain the default in ui\\colors.ts.', client=client)
        snap = json.loads(client.requests[0]['input'][0]['content'].split('\n', 1)[1])
        self.assertEqual(snap['related'][0], {'path': 'ui/colors.ts'})
        self.assertNotIn('BACKGROUND', str(snap))

    def test_search_uses_physical_lines_and_bounds_serialized_page(self):
        (self.root / 'a.py').write_bytes((b'a' * 132 + b'"' * 132 + b'\n') * 55)
        self.path.write_bytes(b'a=1\n\f# find here\rprint("find")\r\n# find again\n')
        client = Script([call(1, 'search', query='find'), call(2, 'search', query='a')], 'Report')
        solve(self.ws, 'Find code', client=client)
        result = outputs(client.requests[1])
        serialized = next(item['output'] for item in client.requests[1]['input']
                          if item.get('type') == 'function_call_output' and item['call_id'] == 'call_2')
        with self.subTest('page budget'):
            self.assertLessEqual(len(serialized), 16000)
            self.assertEqual(result['call_2']['next_offset'], len(result['call_2']['matches']))
        with self.subTest('physical lines'):
            self.assertEqual([m['line'] for m in result['call_1']['matches']], [2, 3, 4])
            self.assertEqual(result['call_1']['matches'][0]['text'], '\f# find here')

    def test_search_checks_deadline_during_file_enumeration(self):
        for i in range(20):
            (self.root / f'other{i}.txt').write_bytes(b'other')
        client = Script([call(1, 'search', query='increment')], 'Too late')
        now = 0
        read = self.ws._disk
        scanned = []

        def timed_read(path):
            nonlocal now
            if client.requests:
                scanned.append(path)
                now += 6
            return read(path)

        with patch('rivet.agent.monotonic', lambda: now), patch.object(self.ws, '_disk', timed_read):
            with self.assertRaises(Failure) as error:
                solve(self.ws, 'Search', client=client, seconds=5)
        self.assertEqual(error.exception.kind, 'timeout')
        self.assertEqual(len(scanned), 1)
        self.assertEqual(len(client.requests), 1)

    def test_adjacent_search_and_file_queries_share_a_scan_but_never_cross_an_edit(self):
        for i in range(22):
            (self.root / f'lib{i}.py').write_bytes(b'noise\n')
        client = Script([
            call(1, 'files', query='calc'), call(2, 'search', query='x - 1'),
            call(3, 'search', query='def increment'), call(4, 'search', query='x - 1', offset=1),
            edit(5, 'calc.py', 'x + 1', 'x - 1'), edit(6, 'extra.py', 'y = 4'),
            call(7, 'search', query='x - 1'), call(8, 'search', query='x + 1'),
            call(9, 'files', query='extra'), call(10, 'search', query='y = 4')], 'Report')
        events = []
        with patch.object(self.ws, '_entries', wraps=self.ws._entries) as scans:
            solve(self.ws, 'Update the formula.', client=client, limit=2, emit=events.append)
            self.assertEqual(scans.call_count, 3)  # snapshot, before, after
        data = outputs(client.requests[1])
        self.assertEqual(list(data), ['call_' + str(i) for i in range(1, 11)])
        self.assertEqual(data['call_1']['files'], ['calc.py'])
        self.assertEqual(data['call_2']['matches'][0]['line'], 2)
        self.assertEqual(data['call_3']['matches'][0]['line'], 1)
        self.assertEqual(data['call_4']['matches'], [])
        self.assertEqual(data['call_7']['matches'], [])
        self.assertEqual(data['call_8']['matches'][0]['path'], 'calc.py')
        self.assertEqual(data['call_9']['files'], ['extra.py'])
        self.assertEqual(data['call_10']['matches'][0]['path'], 'extra.py')
        self.assertEqual([e['kind'] for e in events if e['kind'] in ('files','search','edit')],
                         ['files','search','search','search','edit','edit','search','search','files','search'])

    def test_lookup_batch_is_fresh_on_the_next_turn_and_honors_invalid_arguments(self):
        self.path.write_bytes(b'v1')
        def change_on_disk(body):
            data = outputs(body)
            self.assertFalse(data['call_2']['ok'])
            self.assertEqual(data['call_1']['matches'][0]['text'], 'v1')
            self.assertEqual(data['call_3']['matches'], [])
            self.path.write_bytes(b'v2')
            return [call(4, 'search', query='v1'), call(5, 'search', query='v2')]
        client = Script([call(1, 'search', query='v1'), call(2, 'files', offset=False),
                         call(3, 'search', query='v2')], change_on_disk, 'Report')
        solve(self.ws, 'Locate version', client=client)
        data = outputs(client.requests[-1])
        self.assertEqual(data['call_4']['matches'], [])
        self.assertEqual(data['call_5']['matches'][0]['text'], 'v2')
        self.assertEqual(self.ws._seen[self.path], 'v1')

    def test_search_returns_a_read_offset_in_the_original_character_stream(self):
        text = ('яблоко\r\n' * 3400 + 'ветка\r' * 800 + '🌱' * 18000 + 'needle here\r\nend')
        self.path.write_bytes(text.encode())

        def follow(body):
            hit, = outputs(body)['call_1']['matches']
            self.assertEqual(hit['line'], 4201)
            start = hit['read_offset']
            self.assertLessEqual(start, text.index('needle'))
            return [call(2, 'read', path=hit['path'], offset=start)]

        client = Script([call(1, 'search', query='needle')], follow, 'Found')
        solve(self.ws, 'Find the relevant code', client=client)
        data = outputs(client.requests[2])
        hit, = data['call_1']['matches']
        page = data['call_2']['text']
        self.assertEqual(page, text[hit['read_offset']:hit['read_offset'] + 16000])
        self.assertIn('needle here', page)

    def test_later_edit_invalidates_success_even_in_same_response(self):
        client = Script([call(1, "check", code="from calc import increment\nassert increment(1) == 0"),
                         edit(2, "calc.py", "x + 1", "x - 1"), call(3, "read", path="calc.py")],
                        "Changed; not rechecked.", "Still unchecked.")
        result = solve(self.ws, "Fix it", client=client, execute=True)
        replies = outputs(client.requests[1])
        self.assertTrue(replies["call_1"]["ok"])
        self.assertIn("return x + 1", replies["call_3"]["text"])
        self.assertFalse(result["verified"])
        self.assertEqual(result["verification"], "stale")

    def test_missing_requested_file_gets_one_chance_to_stage_a_real_result(self):
        for execute, task in [(True, 'Create a standalone reports/labels.py for a short title.'),
                              (False, 'Создай файл `reports/labels.py` с коротким заголовком.')]:
            with self.subTest(task=task):
                work = Workspace(self.root)
                events = []
                client = Script('I would set TITLE to Hello.',
                                [edit(1, 'reports/labels.py', 'TITLE = "Hello"\n',
                                      **({'check': 'from reports.labels import TITLE\nassert TITLE == "Hello"'}
                                         if execute else {}))], 'Staged')
                result = solve(work, task, client=client, execute=execute, emit=events.append, limit=3)
                self.assertEqual([change['path'] for change in work.changes()], ['reports/labels.py'])
                self.assertFalse((self.root / 'reports').exists())
                self.assertEqual((result['calls'], result['input'], result['output']), (3, 57, 21))
                self.assertEqual(result['answer'], 'Staged')
                self.assertEqual(result['verified'], execute)
                self.assertIn('edit', [tool['name'] for tool in client.requests[1]['tools']])
                self.assertEqual(sum(e['kind'] == 'missing_file' for e in events), 1)

    def test_missing_file_recovery_is_bounded_and_respects_read_only_requests(self):
        for task in ('How do I create example.py?', 'Do not create example.py. Show sample code.',
                     'Explain this text: Create file example.py', 'Create a diagram of calc.py',
                     'Создай план изменения файла main.py', 'Create calc.py', 'Write a poem about data.py',
                     'Add package.labels', 'Create foo.py. Do not edit any files.'):
            with self.subTest(task=task):
                client = Script('Answer', 'Unnecessary')
                self.assertEqual(solve(self.ws, task, client=client)['calls'], 1)
        task = 'Create `data.py` in the root.'
        for limit, seconds, calls in ((6, 240, 2), (2, 240, 1), (6, 10, 1)):
            with self.subTest(limit=limit, seconds=seconds):
                client = Script('Clarify?', 'Still missing', 'Do not ask again')
                result = solve(self.ws, task, client=client, execute=True, limit=limit, seconds=seconds)
                self.assertEqual(result['calls'], calls)
                self.assertFalse(result['verified'])
                self.assertEqual(self.ws.changes(), [])

    def test_an_unrelated_edit_does_not_hide_missing_output(self):
        client = Script([edit(1, 'notes.txt', 'See data.json')], 'Done',
                        [edit(2, 'data.json', '{}')], 'Both files are ready')
        result = solve(self.ws, 'Create a new file data.json and document it in notes.txt.', client=client, limit=4)
        self.assertEqual(result['calls'], 4)
        self.assertEqual(self.ws.read('data.json'), '{}')

    def test_explicit_signature_mismatch_gets_a_repair_even_after_a_passing_probe(self):
        task = ('Create reports.py. Implement this exact public signature.\n'
                'def total(net: int, *, fee=2) -> int:\nReturn the sum.')
        code = 'def total(net, tax=2): return net + tax'
        check = 'from reports import total\nassert total(3) == 5'
        fixed = 'def total(net, *, fee=2): return net + fee'
        client = Script([edit(1, 'reports.py', code, check=check)], 'Ready',
                        [edit(2, 'reports.py', fixed, code, check=check+'\nassert total(7, fee=5)==12')], 'Repaired')
        events = []
        result = solve(self.ws, task, client=client, execute=True, limit=4, emit=events.append)
        self.assertEqual(self.ws.read('reports.py'), fixed)
        self.assertTrue(result['verified'])
        self.assertEqual(result['checks']['passed'], 2)
        self.assertEqual(result['calls'], 4)
        self.assertIn('signature_mismatch', [e['kind'] for e in events])
        self.assertTrue(self.ws.check('from reports import total\nassert total(9, fee=4) == 13')['ok'])

    def test_static_contract_uses_shape_and_literal_defaults_without_executing_the_source(self):
        task = 'Создай файл prices.py. Реализуй указанную функцию.\nasync def rate(x, /, cost=1):'
        for draft in ('async def rate(x, /, cost=2): return x + cost',
                      'def rate(x, /, cost=1): return x + cost',
                      'async def other(x, /, cost=1): return x + cost',
                      'async def rate(x, value=1): return x + value',
                      'async def rate(x, /, cost=1):\n    return x +'):
            with self.subTest(draft=draft):
                fixed = 'async def rate(x: int, /, cost=1) -> int: return x + cost'
                ws = Workspace(self.root)
                client = Script([edit(1, 'prices.py', draft)], 'Looks good',
                                [edit(2, 'prices.py', fixed, draft)], 'Corrected')
                with patch.object(ws, 'check', side_effect=AssertionError('execution disabled')):
                    result = solve(ws, task, client=client, limit=4)
                self.assertEqual(ws.read('prices.py'), fixed)
                self.assertEqual(result['verification'], 'disabled')
                self.assertFalse((self.root / 'prices.py').exists())

    def test_contract_check_does_not_retry_examples_ambiguous_or_equivalent_signatures(self):
        task = 'Create pricing.py. Implement this signature.\ndef pay(x, fee=0xA):'
        for request, source in [
                (task, 'def pay(x: str, fee=10): return fee'),
                (task, 'def pay(x, fee=dynamic()): return fee'),
                (task, 'from billing import pay'),
                (task, 'def pay(*args): return 0\nfrom billing import pay'),
                (task, 'def pay(*args): return 0\npay = adjusted(pay)'),
                (task, '@overloaded\ndef pay(*args): return 0'),
                (task + '\ndef other(z):', 'def pay(x, fee=11): return fee'),
                ('Create pricing.py. Show this old API as a comment.\ndef pay(x):', '# def pay(x):'),
                ('Explain how to implement this signature\ndef pay(x):', 'def new(x): return x')]:
            with self.subTest(source=source):
                client = Script([edit(1, 'pricing.py', source)], 'Done', 'Unnecessary')
                result = solve(Workspace(self.root), request, client=client, limit=4)
                self.assertEqual(result['calls'], 2)

    def test_known_signature_error_cannot_be_reported_as_verified_with_no_budget_left(self):
        task = 'Create billing.py. Implement the function.\ndef fee(net, amount=1):'
        client = Script([edit(1, 'billing.py', 'def fee(net, amount=0): return net + amount',
                              check='from billing import fee\nassert fee(2, 3) == 5')], 'Done')
        out = solve(self.ws, task, client=client, execute=True, limit=2)
        self.assertFalse(out['verified'])
        self.assertEqual(out['verification'], 'failed')
        self.assertEqual(out['checks']['passed'], 1)
        self.assertIn('signature', out['contract_issue'])
        self.assertEqual(out['calls'], 2)

    def test_empty_workspace_first_request_avoids_unavailable_repository_instructions(self):
        self.path.unlink()
        client = Script([edit(1, 'value.py', 'n=12', check='import value\nassert value.n==12')], 'Ready')
        result = solve(self.ws, 'Create value.py with n equal to twelve.', client=client, execute=True, limit=2)
        first, last = client.requests
        self.assertTrue(result['verified'])
        self.assertLess(len(first['instructions']), 1600)
        self.assertNotIn('read_offset', first['instructions'])
        self.assertEqual({tool['name'] for tool in first['tools']}, {'edit', 'observe', 'check'})
        self.assertIn('read', {tool['name'] for tool in last['tools']})

    def test_patch_recovery_conserves_budget_and_ignores_unstaged_claims(self):
        read = [call(1, 'read', path='calc.py')]
        for expect, limit, seconds, count in [(False, 8, 120, 2), (True, 8, 120, 3),
                                               (True, 3, 120, 2), (True, 8, 10, 2)]:
            with self.subTest(expect=expect, limit=limit, seconds=seconds):
                client = Script(read, 'Finished but no changes', 'Cannot reproduce', 'Unnecessary')
                result = solve(self.ws, 'Inspect the calculation', client=client, expect_edits=expect,
                               limit=limit, seconds=seconds)
                self.assertEqual(result['calls'], count)
                self.assertEqual(result['verification'], 'disabled')
                self.assertFalse(self.ws.changes())
                if count == 3:
                    self.assertNotIn('Finished but no changes', str(client.requests[2]['input']))
                    self.assertIn('x - 1', outputs(client.requests[2])['call_1']['text'])

    def test_patch_recovery_respects_refusal_and_preexisting_staged_edits(self):
        self.ws.write('notes.txt', 'previous draft')
        read = [call(1, 'read', path='calc.py')]
        refused = [dict(type='message', content=[dict(type='refusal', refusal='Cannot proceed')])]
        client = Script(read, refused, 'Unnecessary')
        self.assertEqual(solve(self.ws, 'Change the formula', client=client, expect_edits=True)['calls'], 2)
        client = Script(read, 'Done', [edit(2, 'calc.py', 'x + 1', 'x - 1')], 'Fixed')
        result = solve(self.ws, 'Change the formula', client=client, expect_edits=True, limit=4)
        self.assertEqual(result['calls'], 4)
        self.assertEqual({t['name'] for t in client.requests[2]['tools']}, {'edit'})
        self.assertIn('x + 1', self.ws.read('calc.py'))
        self.assertEqual(self.ws.read('notes.txt'), 'previous draft')

    def test_reverted_or_noop_edits_do_not_satisfy_a_patch_request(self):
        for first in ([edit(1, 'calc.py', 'x - 1', 'x - 1')],
                      [edit(1, 'calc.py', 'x + 1', 'x - 1'), edit(2, 'calc.py', 'x - 1', 'x + 1')]):
            with self.subTest(count=len(first)):
                ws = Workspace(self.root)
                client = Script(first, 'Done', [edit(3, 'calc.py', 'x + 1', 'x - 1')], 'Fixed')
                solve(ws, 'Fix', client=client, expect_edits=True, limit=4)
                self.assertIn('x + 1', ws.read('calc.py'))
        with self.assertRaises(ValueError):
            solve(self.ws, 'Fix', client=Script('Done'), expect_edits='true')

    def test_identical_writes_preserve_verification_and_original_behavior(self):
        probe = 'from calc import increment\nassert increment(1) == 0'
        original = self.path.read_bytes().decode('utf-8')
        client = Script([edit(1, 'calc.py', original, check=probe)],
                        [edit(2, 'calc.py', 'x - 1', 'x - 1')], 'Unchanged')
        result = solve(self.ws, 'Review', client=client, execute=True, limit=3)
        self.assertEqual(self.ws.changes(), [])
        self.assertTrue(result['verified'])
        client = Script([edit(1, 'calc.py', original, check=probe)],
                        [edit(2, 'calc.py', 'x + 2', 'x - 1', check='import calc')], 'Report')
        result = solve(self.ws, 'Keep existing behavior', client=client, execute=True, limit=3)
        self.assertIs(result['checks']['items'][0]['passed_before_edits'], True)

    def test_unittest_failure_and_empty_suite_cannot_return_success_by_ignoring_result(self):
        case = ('import unittest\nclass Behavior(unittest.TestCase):\n'
                '    def test_value(self): self.assertEqual(1, 2)\n')
        for probe in (case + 'unittest.main(exit=False)',
                      case + 'unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(Behavior))',
                      case + 'Behavior("test_value").run(unittest.TestResult())',
                      case.replace('1, 2', '1, 1') + 'unittest.main(exit=False)\nunittest.TextTestRunner().run(unittest.TestSuite())',
                      'import unittest\nunittest.main(exit=False)'):
            with self.subTest(probe=probe):
                client = Script([call(1, 'check', code=probe)], 'Report')
                result = solve(self.ws, 'Run tests', client=client, execute=True, limit=2)
                self.assertEqual(result['verification'], 'failed')
                self.assertIn('unittest', result['checks']['items'][0]['output'])
        for probe in (case.replace('1, 2', '1, 1') + 'unittest.main()',
                      case.replace('1, 2', '1, 1') + 'if __name__ == "__main__": unittest.main()',
                      case.replace('1, 2', '1, 1') + 'r = unittest.main(exit=False).result\nraise SystemExit(not r.wasSuccessful())',
                      'print("FAILED (failures=1)")\nassert True'):
            with self.subTest(probe=probe):
                client = Script([call(1, 'check', code=probe)], 'Report')
                self.assertTrue(solve(self.ws, 'Run tests', client=client, execute=True, limit=2)['verified'])
        # The one-shot observation reports the actual process status, as does a manual preview.
        self.assertTrue(self.ws.check(case + 'unittest.main(exit=False)')['ok'])

    def test_unittest_all_skipped_or_stopped_before_completion_is_not_verified(self):
        suite = ('import unittest\nclass T(unittest.TestCase):\n'
                 '    def test_first(self): pass\n    def test_second(self): self.skipTest("offline")\n')
        for body, passed in [(suite, True), (suite.replace('pass', 'self.skipTest("offline")'), False),
                             (suite + '    def run(self, result): super().run(result); result.stop()\n', False)]:
            with self.subTest(body=body):
                client = Script([call(1, 'check', code=body + 'unittest.main(exit=False)')], 'Report')
                result = solve(self.ws, 'Run tests', client=client, execute=True, limit=2)
                self.assertEqual(result['verified'], passed)

    def test_noisy_probe_keeps_the_terminal_assertion_in_diagnostics(self):
        client = Script([call(1, 'check', code='print("x" * 40000)\nassert False, "missing row"')], 'Report')
        result = solve(self.ws, 'Check the report', client=client, execute=True, limit=2)
        self.assertFalse(result['verified'])
        self.assertIn('AssertionError: missing row', result['checks']['items'][0]['output'])

    def test_early_exit_cannot_certify_an_unreachable_assertion_in_review(self):
        suite = ('import unittest\nclass Behavior(unittest.TestCase):\n'
                 '    def test_value(self): self.assertEqual(1, 1)\nunittest.main()')
        for early in (suite + '\n', suite + '; ', 'import sys; sys.exit(0); ', 'import os; os._exit(0); '):
            with self.subTest(early=early):
                probe = early + 'assert False, "unreachable"; print("all done")'
                client = Script([edit(1, 'labels.py', 'def name(): return "A"', check=probe)], 'SKIP', 'Report', 'Report')
                result = solve(Workspace(self.root), 'Create labels.name', client=client, execute=True, limit=6)
                self.assertFalse(result['verified'])
                snapshot = json.loads(client.requests[2]['input'][0]['content'].split('\n', 1)[1])
                self.assertFalse(snapshot.get('passing_assertions'))

    def test_premature_completion_after_failed_edit_has_one_chance_to_repair(self):
        probe = 'from calc import increment\nassert increment(2)==3'
        client = Script([edit(1, 'calc.py', 'x + 2', 'x - 1', check=probe)], 'All done',
                        [edit(2, 'calc.py', 'x + 1', 'x + 2', check=probe)], 'Corrected')
        result = solve(self.ws, 'Fix increment', client=client, execute=True, limit=4)
        self.assertEqual(result['answer'], 'Corrected')
        self.assertEqual(result['verification'], 'passed')
        self.assertIn('x + 1', self.ws.read('calc.py'))
        self.assertIn('AssertionError', outputs(client.requests[2])['call_1']['check']['output'])

    def test_unresolved_failure_never_turns_green_on_a_second_final(self):
        client = Script([edit(1, 'calc.py', 'x + 2', 'x - 1', check='assert False')],
                        'Done', 'Failed check')
        result = solve(self.ws, 'Fix increment', client=client, execute=True)
        self.assertEqual(result['verification'], 'failed')
        self.assertFalse(result['verified'])
        self.assertEqual(result['calls'], 3)

    def test_unchecked_edit_with_no_room_for_check_and_reply_preserves_answer(self):
        client = Script([edit(1, 'calc.py', 'x + 1', 'x - 1')], 'Not checked')
        result = solve(self.ws, 'Fix increment', client=client, execute=True, limit=3)
        self.assertEqual(result['verification'], 'not_run')
        self.assertEqual(result['calls'], 2)

    def test_failed_batch_identifies_partial_edits_and_skips_dependent_check(self):
        client = Script([
            call(1, "edit", edits=[
                {"path": "a.txt", "old": None, "new": "one one"},
                {"path": "a.txt", "old": "one", "new": "two"},
                {"path": "b.txt", "old": None, "new": "never"},
            ], check="print('unreachable')"),
            call(2, "check", code="print('also unreachable')"),
            call(3, "read", path="a.txt"),
        ], [edit(4, "a.txt", "one two", "one one",
                 check="assert open('a.txt').read() == 'one two'")], "Repaired")
        result = solve(self.ws, "Replace the last word", client=client, execute=True)
        replies = outputs(client.requests[1])
        self.assertFalse(replies["call_1"]["ok"])
        self.assertEqual(replies["call_1"]["completed"], ["a.txt"])
        self.assertFalse(replies["call_2"]["ok"])
        self.assertNotIn("unreachable", str(replies))
        self.assertEqual(replies["call_3"]["text"], "one one")
        self.assertEqual(self.ws.read("a.txt"), "one two")
        self.assertNotIn("b.txt", self.ws.files())
        self.assertTrue(result["verified"])

    def test_failed_behavior_check_reaches_next_turn_and_can_be_fixed(self):
        probe = "from calc import increment\nassert increment(-1) == 0, 'negative boundary'"
        client = Script([edit(1, "calc.py", "x + 2", "x - 1", check=probe)],
                        [edit(2, "calc.py", "x + 1", "x + 2", check=probe)], "Fixed")
        events = []
        result = solve(self.ws, "Fix it", client=client, execute=True, emit=events.append)
        failed = outputs(client.requests[1])["call_1"]
        self.assertFalse(failed["ok"])
        self.assertIn("negative boundary", failed["check"]["output"])
        self.assertIn("review", [e["kind"] for e in events])
        self.assertTrue(result["verified"])

    def test_one_failing_probe_is_not_masked_by_later_success_in_batch(self):
        client = Script([call(1, "check", code="assert False"),
                         call(2, "check", code="assert True")], "One check failed")
        self.assertFalse(solve(self.ws, "Check", client=client, execute=True)["verified"])

    def test_probe_result_and_workspace_status_are_independent(self):
        wrong = 'from calc import increment\nassert increment(3) == 5, "wrong expectation"'
        right = 'from calc import increment\nassert increment(3) == 4'
        client = Script([edit(1, 'calc.py', 'x + 1', 'x - 1', check=wrong)],
                        [call(2, 'check', code=right)], 'The earlier assertion expects five, not four.',
                        'Redundant recovery')
        result = solve(self.ws, 'Increment by one.', client=client, execute=True)
        latest = outputs(client.requests[2])['call_2']
        self.assertTrue(latest['ok'])
        self.assertEqual(latest['unresolved_checks'], 1)
        self.assertIn('wrong expectation', latest['previous_failure'])
        self.assertEqual(result['calls'], 3)
        self.assertEqual(result['verification'], 'failed')
        self.assertFalse(result['verified'])

    def test_passing_check_before_a_failure_does_not_skip_repair(self):
        client = Script([edit(1, 'calc.py', 'abs(x) + 1', 'x - 1', check='import calc')],
                        [call(2, 'check', code='from calc import increment\nassert increment(-1) == 0')],
                        'Done', [edit(3, 'calc.py', 'x + 1', 'abs(x) + 1', check='import calc')], 'Fixed')
        result = solve(self.ws, 'Increment by one.', client=client, execute=True, limit=5)
        self.assertEqual(result['answer'], 'Fixed')
        self.assertTrue(result['verified'])

    def test_fresh_review_reconciles_failed_example_after_an_unrelated_pass(self):
        task = 'Add prices.discount(n). Return n below 100. At 100 or more subtract 10.'
        boundary = 'from prices import discount\nassert discount(100) == 90'
        small = 'from prices import discount\nassert discount(40) == 40'
        client = Script([edit(1, 'prices.py', 'def discount(n): return n - 10 if n > 100 else n', check=boundary)],
                        [call(2, 'observe', code='from prices import discount\nprint(discount(110))')],
                        [call(3, 'check', code=small)], 'No more changes needed',
                        [edit(4, 'prices.py', 'n >= 100', 'n > 100', check=boundary)], 'Fixed threshold')
        events = []
        result = solve(self.ws, task, client=client, execute=True, limit=6, emit=events.append)
        self.assertEqual(result['answer'], 'Fixed threshold')
        self.assertEqual(result['calls'], 6)
        self.assertEqual(result['verification'], 'passed')
        self.assertEqual(result['checks']['passed'], 2)
        self.assertEqual([e['kind'] for e in events].count('replay'), 1)
        recovery = client.requests[4]['input']
        self.assertEqual(recovery[-1]['content'], task)
        self.assertNotIn('No more changes needed', str(recovery))
        evidence = json.loads(recovery[-2]['content'].split('\n', 1)[1])
        self.assertEqual(evidence['failing_probes'][0]['code'], boundary)
        self.assertIn('discount(40) == 40', evidence['passing_assertions'])
        self.assertTrue(self.ws.check('from prices import discount\nassert discount(99)==99 and discount(100)==90')['ok'])
        self.assertFalse((self.root / 'prices.py').exists())

    def test_conflicting_review_cannot_erase_failure_or_consume_last_turn(self):
        for limit, expected_calls in ((6, 5), (10, 5)):
            with self.subTest(limit=limit):
                client = Script([edit(1, 'units.py', 'def double(n): return 2*n',
                                      check='from units import double\nassert double(2) == 5')], 'SKIP',
                                [call(3, 'check', code='from units import double\nassert double(2) == 4')],
                                'Finished', 'First expectation is incorrect', 'Unexpected extra recovery')
                result = solve(Workspace(self.root), 'Add units.double(n) to double its input.',
                               client=client, execute=True, limit=limit)
                self.assertEqual(result['calls'], expected_calls)
                self.assertEqual(result['verification'], 'failed')
                self.assertEqual(result['checks']['failed'], 1)
                self.assertFalse(result['verified'])

        client = Script([edit(1, 'units.py', 'def double(n): return 2*n', check='assert False')], 'SKIP',
                        [call(3, 'check', code='import units')], [call(4, 'read', path='units.py')], 'Unresolved')
        result = solve(self.ws, 'Add units.double(n)', client=client, execute=True, limit=6)
        self.assertEqual((result['calls'], result['verification']), (5, 'failed'))

    def test_reproduced_failure_is_not_a_new_regression(self):
        wrong = 'from calc import increment\nassert increment(3) == 5, "early failure"'
        right = 'from calc import increment\nassert increment(-3) == -2'
        client = Script([call(1, 'check', code=wrong)],
                        [edit(2, 'calc.py', 'x + 1', 'x - 1', check=right)],
                        'The original check was wrong.', 'Redundant recovery')
        result = solve(self.ws, 'Increment by one.', client=client, execute=True, limit=6)
        latest = outputs(client.requests[2])['call_2']['check']
        self.assertTrue(latest['ok'])
        self.assertNotIn('regression', latest)
        self.assertIn('early failure', latest['previous_failure'])
        self.assertEqual((result['calls'], result['verification'], result['verified']), (3, 'failed', False))

    def test_new_probe_does_not_evict_regression_before_replay(self):
        client = Script([edit(1, 'calc.py', 'x + 1', 'x - 1',
                              check='from calc import increment\nassert increment(0) == 1')],
                        [call(2, 'check', code='from calc import increment\nassert increment(1) == 2'),
                         call(3, 'check', code='from calc import increment\nassert increment(2) == 3')],
                        [edit(4, 'calc.py', 'x + 1 if x else 9', 'x + 1',
                              check='from calc import increment\nassert increment(4) == 5')], 'Report')
        result = solve(self.ws, 'Increment by one', client=client, execute=True, limit=4)
        self.assertFalse(result['verified'])
        self.assertIn('assert increment(0) == 1', outputs(client.requests[3])['call_4']['check']['regression']['output'])

    def test_replaying_older_passes_keeps_the_explicitly_fixed_case(self):
        probes = [f'from rates import rates\nassert rates[{i}] == {i + 1}' for i in range(4)]
        client = Script([edit(1, 'rates.py', 'rates = (1,2,3,0)'),
                         *(call(i + 2, 'check', code=code) for i, code in enumerate(probes))],
                        [edit(6, 'rates.py', '3,4', '3,0', check=probes[3])],
                        [edit(7, 'rates.py', '3,0', '3,4', check=probes[1])], 'Report')
        result = solve(self.ws, 'Set rates from one to four.', client=client, execute=True, limit=4)
        self.assertTrue(outputs(client.requests[2])['call_6']['check']['ok'])
        self.assertEqual(result['verification'], 'failed')
        self.assertIn('rates[3]', outputs(client.requests[3])['call_7']['check']['regression']['output'])

    def test_first_edit_preserves_working_behavior_checked_before_it(self):
        self.path.write_bytes(b'def price(child):\n    return 5 if child else 0\n')
        client = Script([call(1, 'check', code='from calc import price\nassert price(True) == 5')],
                        [edit(2, 'calc.py', '10', '5 if child else 0',
                              check='from calc import price\nassert price(False) == 10')], 'Report')
        result = solve(self.ws, 'Fix adult prices without changing child prices.', client=client,
                       execute=True, limit=3)
        self.assertFalse(result['verified'])
        self.assertIn('price(True)', outputs(client.requests[2])['call_2']['check']['regression']['output'])

    def test_fourth_repaired_case_does_not_drop_first_behavior_on_next_edit(self):
        probes = [f'from rates import rates\nassert rates[{i}] == {i + 1}' for i in range(4)]
        client = Script([edit(1, 'rates.py', 'rates = (1,2,3,0)'),
                         *(call(i + 2, 'check', code=code) for i, code in enumerate(probes))],
                        [edit(6, 'rates.py', '3,4', '3,0', check=probes[3])],
                        [edit(7, 'rates.py', '(0,2', '(1,2', check=probes[1])], 'Report')
        result = solve(self.ws, 'Set rates from one to four.', client=client, execute=True, limit=4)
        self.assertFalse(result['verified'])
        self.assertIn('rates[0]', outputs(client.requests[3])['call_7']['check']['regression']['output'])

    def test_unrelated_pass_does_not_cancel_repair_of_a_real_regression(self):
        child = 'from calc import price\nassert price(True) == 5'
        adult = 'from calc import price\nassert price(False) == 10'
        for separate in (True, False):
            with self.subTest(separate=separate):
                self.path.write_bytes(b'def price(child):\n    return 5 if child else 0\n')
                broken = edit(2, 'calc.py', '10', '5 if child else 0', check=adult)
                unrelated = call(3, 'check', code='import calc')
                rounds = [[broken], [unrelated]] if separate else [[broken, unrelated]]
                client = Script([call(1, 'check', code=child)], *rounds, 'Done',
                                [edit(4, 'calc.py', '5 if child else 10', '10', check=child)], 'Fixed')
                ws = Workspace(self.root)
                result = solve(ws, 'Set adult price to ten while preserving child fares.', client=client,
                               execute=True, limit=6)
                self.assertEqual(result['answer'], 'Fixed')
                self.assertTrue(result['verified'])
                self.assertTrue(ws.check(child + '\n' + adult)['ok'])

    def test_deferred_rechecks_stay_stale_until_all_cases_run_on_new_revision(self):
        self.path.write_bytes(b'def fare(miles):\n    return miles * 2\n')
        checks = [call(n + 1, 'check', code=f'from calc import fare\nassert fare({n}) == {n * 2}')
                  for n in range(9)]
        rewrite = edit(10, 'calc.py', 'miles + miles', 'miles * 2', check='from calc import fare\nassert fare(9)==18')
        for more in (False, True):
            with self.subTest(more=more):
                extra = [[call(11, 'check', code='from calc import fare\nassert fare(10)==20')]] if more else []
                client = Script(checks, [rewrite], *extra, 'Report')
                result = solve(Workspace(self.root), 'Refactor without changing fares.', client=client,
                               execute=True, limit=3 + int(more))
                self.assertEqual(result['verification'], 'passed' if more else 'stale')
                self.assertGreater(outputs(client.requests[2])['call_10']['check']['stale_checks'], 0)
                details = result['checks']
                self.assertEqual(details['passed'] + details['stale'], 11 if more else 10)
                self.assertEqual(bool(details['stale']), not more)
                if not more:
                    self.assertEqual(details['items'][0]['status'], 'stale')

    def test_check_summary_prioritizes_regression_and_omits_observations_and_stdout(self):
        zero = 'from calc import increment\nassert increment(0) == 1, "zero case"'
        client = Script([edit(1, 'calc.py', 'x + 1', 'x - 1', check=zero),
                         call(2, 'observe', code='print("exploration")')],
                        [edit(3, 'calc.py', 'x + 1 if x else 0', 'x + 1',
                              check='from calc import increment\nassert increment(4) == 5'),
                         call(4, 'check', code='import calc; print(calc.__file__)')], 'Report')
        result = solve(self.ws, 'Add one', client=client, execute=True, limit=3)
        details = result.get('checks', {})
        self.assertEqual([details.get(k) for k in ('passed', 'failed', 'stale', 'regressions')], [2, 1, 0, 1])
        case = details['items'][0]
        self.assertEqual((case['status'], case['regression'], case['code']), ('failed', True, zero))
        self.assertIn('AssertionError: zero case', case['output'])
        self.assertNotIn('exploration', str(details))
        self.assertNotIn('.rivet-check-', str(details))
        self.assertEqual(len(details['items']), 3)

    def test_repair_replaces_diagnostic_and_reports_each_distinct_check_once(self):
        probe = 'from calc import increment\nassert increment(0) == 1'
        client = Script([call(1, 'check', code=probe)],
                        [edit(2, 'calc.py', 'x + 1', 'x - 1', check=probe)], 'Repaired')
        details = solve(self.ws, 'Fix increment', client=client, execute=True, limit=3).get('checks', {})
        self.assertEqual((details.get('failed'), details.get('passed')), (0, 1))
        self.assertEqual([item['code'] for item in details['items']], [probe])
        self.assertNotIn('AssertionError', str(details))

    def test_check_details_are_bounded_and_exclude_unexecuted_probes(self):
        probes = [call(i, 'check', code='assert False, "case %s"\n' % i + '#x' * 1100) for i in range(9)]
        client = Script([*probes, call(10, 'check', code='assert: invalid')], 'Report')
        result = solve(self.ws, 'Verify', client=client, execute=True, limit=2)
        details = result.get('checks', {})
        self.assertEqual(details.get('failed'), 9)
        self.assertLessEqual(len(details['items']), 6)
        self.assertIn('case 8', details['items'][0]['code'])
        self.assertLess(len(str(details)), 21000)
        self.assertNotIn('invalid', str(details))
        for execute in (False, True):
            with self.subTest(execute=execute):
                result = solve(self.ws, 'Explain', client=Script('Nothing run.'), execute=execute)
                self.assertNotIn('checks', result)

    def test_repaired_failures_cannot_displace_known_good_behavior_on_same_edit(self):
        probes = [f'from rates import rates\nassert rates[{i}] == {i + 1}' for i in range(5)]
        client = Script([edit(1, 'rates.py', 'rates = (1,2,3,0,0)'),
                         *(call(i + 2, 'check', code=code) for i, code in enumerate(probes))],
                        [edit(7, 'rates.py', '0,4,5', '3,0,0', check=probes[4])], 'Report')
        result = solve(self.ws, 'Set rates from one to five.', client=client, execute=True, limit=3)
        self.assertEqual(result['verification'], 'failed')
        check = outputs(client.requests[2])['call_7']['check']
        self.assertIn('rates[2]', check['regression']['output'])
        self.assertEqual(check['unresolved_checks'], 1)

    def test_failing_probe_survives_rounds_and_unrelated_edit(self):
        for action in (call(2, "check", code="assert True"),
                       edit(2, "other.py", "x = 1", check="assert True")):
            with self.subTest(action=action["name"]):
                client = Script([call(1, "check", code="from calc import increment\nassert increment(0) == 1")],
                                [action], "Done", "Unresolved")
                self.assertFalse(solve(self.ws, "Check", client=client, execute=True)["verified"])
                self.assertIn("failed", client.requests[-1]["instructions"])

    def test_check_failure_clears_only_after_the_broken_behavior_is_rechecked(self):
        client = Script([call(1, "check", code="from calc import increment\nassert increment(0) == 1")],
                        [edit(2, "calc.py", "x + 1", "x - 1", check="assert 1")], "OK")
        with patch.object(self.ws, "check", wraps=self.ws.check) as checks:
            self.assertTrue(solve(self.ws, "Fix", client=client, execute=True)["verified"])
            self.assertEqual(checks.call_count, 3)

    def test_ide_job_cancellation_reaches_provider(self):
        stop = threading.Event()
        with patch("rivet.agent.Client", return_value=Script("ok")) as transport:
            solve(self.ws, "Read", cancel=stop)
            self.assertIs(transport.call_args.kwargs.get('cancel'), stop)

    def test_static_review_can_repair_a_large_method_before_the_last_response(self):
        # The changed line sits in a nested helper. Its caller determines the final result.
        original = ('# unrelated header\n' * 1800 + 'class Formatter:\n'
                    '    @staticmethod\n    def render(value):\n' + '        # context\n' * 290 +
                    '        def inner(x):\n            return x - 1\n' + '        # context\n' * 90 +
                    '        return [inner(value)]\n' + '# unrelated footer\n' * 1800)
        self.path.write_bytes(original.encode())
        task = 'Increment before returning the list. Leave tests unchanged.'
        history = [{'role': 'user', 'content': 'Keep the list result.'}]
        client = Script([call(1, 'search', query='return x')], [edit(2, 'calc.py', 'x + 2', 'x - 1')],
                        [edit(3, 'calc.py', 'x + 1', 'x + 2')], 'Repaired statically.')
        events = []
        with patch.object(self.ws, 'check', side_effect=AssertionError('execution disabled')):
            result = solve(self.ws, task, client=client, limit=4, history=history, emit=events.append)
        self.assertEqual((result['calls'], result['input'], result['output']), (4, 76, 28))
        self.assertEqual((result['verification'], result['verified']), ('disabled', False))
        first, final = client.requests[2:]
        self.assertFalse(outputs(first))
        self.assertNotIn('tool_choice', first)
        self.assertIn('last opportunity to edit', first['instructions'])
        self.assertEqual(final['tool_choice'], 'none')
        self.assertEqual(sum(e['kind'] == 'review' for e in events), 1)
        for revision, request, value in [(1, first, 'x + 2'), (2, final, 'x + 1')]:
            self.assertEqual(request['input'][0], history[0])
            self.assertEqual(request['input'][2], {'role': 'user', 'content': task})
            tools = {tool['name']: tool for tool in request['tools']}
            self.assertEqual(set(tools), {'edit'} if revision == 1 else {'files', 'search', 'read', 'edit'})
            self.assertNotIn('check', tools['edit']['parameters']['properties'])
            self.assertFalse({'effort', 'reasoning', 'reasoning_effort'} & request.keys())
            snap = json.loads(request['input'][1]['content'].split('\n', 1)[1])
            self.assertEqual(snap['revision'], revision)
            self.assertNotIn('calc.py', snap['contents'])
            self.assertIn('return x - 1', snap['diffs']['calc.py'])
            self.assertIn('return ' + value, snap['diffs']['calc.py'])
            excerpt, = snap['excerpts']['calc.py']
            offset, text = excerpt['offset'], excerpt['text']
            self.assertEqual(text, original.replace('x - 1', value)[offset:offset + len(text)])
            self.assertIn('@staticmethod\n    def render(value):', text)
            self.assertIn('return ' + value, text)
            self.assertIn('return [inner(value)]', text)
            self.assertLessEqual(len(text), 24000)
        self.assertEqual(self.path.read_bytes(), original.encode())
        self.assertEqual(self.ws.read('calc.py'), original.replace('x - 1', 'x + 1'))

    def test_static_review_shares_context_between_hunks_and_files_without_source_execution(self):
        # Invalid Python, a deletion and a single very long line must still get useful excerpts.
        gap = '# other\r\n' * 4000
        source = ('broken (\r\n' + gap + 'first = 1\r\n' + gap + 'unused = 9\r\n'
                  'tail = 3\r\n' + gap)
        self.path.write_bytes(source.encode())
        (self.root / 'long.txt').write_bytes(b'a' * 60000 + b'old' + b'z' * 60000)
        client = Script([edit(1, 'calc.py', 'first = 2', 'first = 1'),
                         edit(2, 'calc.py', '', 'unused = 9\r\n'),
                         edit(3, 'long.txt', 'revised', 'old'),
                         edit(4, 'new.txt', 'start of new file\n' + 'x' * 50000)], 'Done')
        result = solve(self.ws, 'Update these files', client=client, limit=3)
        self.assertEqual(result['calls'], 2)
        snap = json.loads(client.requests[1]['input'][0]['content'].split('\n', 1)[1])
        groups = snap['excerpts']
        self.assertEqual(set(groups), {'calc.py', 'long.txt', 'new.txt'})
        self.assertFalse(snap['contents'])
        self.assertLessEqual(sum(len(e['text']) for group in groups.values() for e in group), 24000)
        for path, group in groups.items():
            for excerpt in group:
                start = excerpt['offset']
                self.assertEqual(self.ws.read(path)[start:start + len(excerpt['text'])], excerpt['text'])
        combined = ''.join(item['text'] for item in groups['calc.py'])
        self.assertIn('first = 2', combined)
        self.assertIn('tail = 3', combined)
        self.assertNotIn('unused = 9', combined)
        self.assertIn('revised', groups['long.txt'][0]['text'])
        self.assertIn('start of new file', groups['new.txt'][0]['text'])

    def test_static_review_preserves_tool_results_when_a_reset_would_lose_work(self):
        self.path.write_bytes(b'# surrounding code\n' * 2000 + self.path.read_bytes())
        fix = edit(1, 'calc.py', 'x + 1', 'x - 1')
        for limit, seconds, batch in ((2, 240, [fix]), (4, 20, [fix]),
                                      (4, 240, [fix, call(2, 'read', path='calc.py')]),
                                      (4, 240, [fix, edit(2, 'calc.py', 'abc', 'missing')]),
                                      (4, 240, [fix, edit(2, 'calc.py', 'x - 1', 'x + 1')])):
            with self.subTest(limit=limit, seconds=seconds, batch=batch):
                client = Script(batch, 'Reported')
                solve(Workspace(self.root), 'Fix increment', client=client, seconds=seconds, limit=limit)
                self.assertEqual(list(outputs(client.requests[1])), [c['call_id'] for c in batch])

    def test_static_review_honors_cancel_before_making_a_new_request(self):
        self.path.write_bytes(b'# surrounding code\n' * 2000 + self.path.read_bytes())
        cancel = threading.Event()

        def stop(event):
            if event['kind'] == 'review':
                cancel.set()

        client = Script([edit(1, 'calc.py', 'x + 1', 'x - 1')], 'Unexpected')
        with self.assertRaises(Failure) as error:
            solve(self.ws, 'Fix increment', client=client, limit=3, cancel=cancel, emit=stop)
        self.assertEqual(error.exception.kind, 'cancelled')
        self.assertEqual(len(client.requests), 1)

    def test_static_review_rechecks_the_shared_deadline_after_snapshot_work(self):
        now = 3.0
        self.path.write_bytes(b'# header\n' * 4000 + self.path.read_bytes())
        client = Script([edit(1, 'calc.py', 'x + 1', 'x - 1')], 'Unexpected')
        files = self.ws.files

        def scan():
            nonlocal now
            if client.requests:
                now += 70
            return files()

        with (patch('rivet.agent.monotonic', lambda: now), patch.object(self.ws, 'files', scan),
              self.assertRaises(Failure) as error):
            solve(self.ws, 'Fix increment', client=client, seconds=60, limit=4)
        self.assertEqual((error.exception.kind, client.timeouts), ('timeout', [60]))
        self.assertIn(b'x - 1', self.path.read_bytes())

    def test_static_review_cannot_execute_an_embedded_check_or_an_observation(self):
        self.path.write_bytes(b'# header\n' * 4000 + self.path.read_bytes())
        client = Script([edit(1, 'calc.py', 'x + 1', 'x - 1')],
                        [call(2, 'observe', code='print(99)'), call(3, 'check', code='pass'),
                         call(5, 'search', query='increment'),
                         edit(4, 'calc.py', 'wrong', 'x + 1', check='pass')], 'No execution')
        with patch.object(self.ws, 'check', side_effect=AssertionError('execution disabled')):
            result = solve(self.ws, 'Fix increment', client=client, limit=3)
        self.assertFalse(outputs(client.requests[1]))
        self.assertEqual([v['ok'] for v in outputs(client.requests[2]).values()], [False] * 4)
        self.assertEqual(result['verification'], 'disabled')
        self.assertEqual(self.ws.read('calc.py'), self.path.read_bytes().decode().replace('x - 1', 'x + 1'))

    def test_static_review_keeps_search_until_the_last_repair_opportunity(self):
        self.path.write_bytes(b'# header\n' * 4000 + self.path.read_bytes())
        client = Script([edit(1, 'calc.py', 'x + 1', 'x - 1')],
                        [call(2, 'search', query='increment')], 'No further changes')
        result = solve(self.ws, 'Fix increment', client=client, limit=4)
        self.assertEqual(result['calls'], 3)  # No forced extra edit or final call.
        self.assertIn('search', {t['name'] for t in client.requests[1]['tools']})
        self.assertEqual([t['name'] for t in client.requests[2]['tools']], ['edit'])
        self.assertTrue(outputs(client.requests[2])['call_2']['ok'])
        self.assertEqual(result['verification'], 'disabled')

    def test_substantial_edit_gets_fresh_review_without_intermediate_claims(self):
        first = call(1, 'edit', edits=[
            {'path': 'calc.py', 'old': 'x - 1', 'new': 'x + 2'},
            {'path': 'api.py', 'old': None, 'new': 'from calc import increment\n'}],
            check="print('irrelevant old conclusion')")
        client = Script([first], [edit(2, 'calc.py', 'x + 1', 'x + 2',
                                     check='from api import increment\nassert increment(-1) == 0')], 'Fixed')
        result = solve(self.ws, 'Increment by one.', execute=True, client=client, limit=4)
        fresh = client.requests[1]['input']
        self.assertNotIn('irrelevant old conclusion', str(fresh))
        self.assertIn('return x + 2', str(fresh))
        self.assertIn('return x - 1', str(fresh))
        self.assertIn('api.py', str(fresh))
        self.assertIn({'role': 'user', 'content': 'Increment by one.'}, fresh)
        self.assertEqual((result['verified'], result['calls'], result['input']), (True, 3, 57))
        self.assertIn('return x + 1', self.ws.read('calc.py'))
        self.assertFalse((self.root / 'api.py').exists())

    def test_only_reviewer_sees_current_assertions_no_comments_messages_or_output(self):
        stale = 'from calc import increment\nassert increment(41) == 40'
        probe = ('from labels import aliases\n# first draft guess\n'
                 'assert aliases(["blue"]) == ("blue",), "irrelevant message"\n'
                 'if False:\n    assert aliases(0) == "never executed"\n'
                 'print("temporary output")')
        client = Script([call(1, 'check', code=stale)],
                        [edit(2, 'labels.py', 'def aliases(names):\n    return tuple(names)\n', check=probe)],
                        [call(3, 'observe', code='from labels import aliases\nprint(aliases(["red"]))')], 'Done')
        solve(self.ws, 'Write labels.aliases for a collection of names.', client=client, execute=True)
        caller, reviewer = client.requests[2:]
        self.assertNotIn('blue', str(caller))
        self.assertNotIn('tuple(names)', str(caller))
        snapshot = json.loads(reviewer['input'][0]['content'].split('\n', 1)[1])
        self.assertIn('blue', str(snapshot.get('passing_assertions')))
        for noise in ('first draft guess', 'irrelevant message', 'never executed', 'temporary output'):
            self.assertNotIn(noise, str(reviewer))
        self.assertIn('red', outputs(reviewer)['call_3']['output'])

    def test_review_does_not_promote_a_stale_check_to_current_evidence(self):
        client = Script([call(1, 'check', code='from calc import increment\nassert increment(41)==40'),
                         call(2, 'check', code='from calc import increment\nassert increment(41)==42')],
                        [edit(3, 'calc.py', 'x + 1', 'x - 1'), edit(4, 'api.py', 'from calc import increment')],
                        'Unverified')
        result = solve(self.ws, 'Fix and re-export increment', client=client, execute=True, limit=4)
        snapshot = json.loads(client.requests[2]['input'][0]['content'].split('\n', 1)[1])
        self.assertFalse(snapshot.get('passing_assertions'))
        self.assertTrue(snapshot['failing_probes'][0].get('stale'))
        self.assertEqual(result['verification'], 'stale')

    def test_review_evidence_follows_repairs_and_replays_on_the_latest_revision(self):
        first = 'from labels import name\nassert name() == "one"'
        last = 'from labels import name\nassert name() == "two"'
        client = Script([edit(1, 'labels.py', 'def name(): return "one"', check=first)], 'SKIP',
                        [edit(2, 'labels.py', '"two"', '"one"', check=last)], 'Report', 'Still failed')
        result = solve(self.ws, 'Create labels.name', client=client, execute=True, limit=6)
        before, after = [json.loads(body['input'][0]['content'].split('\n', 1)[1]) for body in client.requests[2:4]]
        self.assertIn('one', str(before['passing_assertions']))
        self.assertIn('two', after['contents']['labels.py'])
        self.assertIn('two', str(after['passing_assertions']))
        self.assertNotIn('one', str(after['passing_assertions']))
        self.assertEqual(after['failing_probes'][0]['code'], first)
        self.assertFalse(after['failing_probes'][0]['passed_before_edits'])
        self.assertEqual(result['verification'], 'failed')

    def test_recovery_can_compare_a_regressed_draft_with_the_actual_last_pass(self):
        task = 'Add fares.charge: 0 for children and 8 for adults. Keep the public API.'
        child = 'from fares import charge\nassert charge(True) == 0'
        adult = 'from fares import charge\nassert charge(False) == 8'
        initial = 'def charge(child): return 0 if child else 7'
        broken = 'def charge(child): return 8'
        repaired = 'def charge(child): return 0 if child else 8'
        client = Script([edit(1, 'fares.py', initial, check=child)],
                        [call(2, 'observe', code='from fares import charge\nprint(charge(False))')],
                        [edit(3, 'fares.py', broken, check=adult)], 'Adults are handled; done.',
                        [edit(4, 'fares.py', repaired, check=child)], 'Both fares fixed')
        events = []
        result = solve(self.ws, task, execute=True, client=client, limit=6, emit=events.append)
        self.assertNotIn(initial, str(client.requests[1]))
        for request in client.requests[3:5]:
            snapshot = json.loads(request['input'][0]['content'].split('\n', 1)[1])
            self.assertEqual(snapshot['contents']['fares.py'], broken)
            failure, = snapshot['failing_probes']
            self.assertEqual(failure['code'], child)
            self.assertEqual(failure.get('last_pass_revision'), 1)
            self.assertEqual(snapshot['previous_drafts']['1'], {'fares.py': initial})
            self.assertNotIn('charge(True)', str(snapshot.get('passing_assertions')))
        retry = client.requests[4]
        self.assertEqual(retry['input'][-1]['content'], task)
        self.assertNotIn('Adults are handled', str(retry))
        self.assertFalse(outputs(retry))
        final = json.loads(client.requests[5]['input'][0]['content'].split('\n', 1)[1])
        self.assertNotIn('previous_drafts', final)
        self.assertEqual(final['failing_probes'], [])
        self.assertEqual((result['calls'], result['checks']['passed'], result['verified']), (6, 2, True))
        self.assertEqual([e['kind'] for e in events].count('regression_review'), 1)
        self.assertEqual(self.ws.read('fares.py'), repaired)
        self.assertFalse((self.root / 'fares.py').exists())

    def test_regression_evidence_keeps_distinct_last_passes_and_excludes_unchecked_revisions(self):
        a = 'from rates import values\nassert values[0] == 1'
        b = 'from rates import values\nassert values[1] == 2'
        client = Script([edit(1, 'rates.py', 'values = [1, 0]', check=a)],
                        [edit(2, 'rates.py', 'values = [0, 2]', check=b)],
                        [edit(3, 'rates.py', 'values = [9, 9]')],
                        [edit(4, 'rates.py', 'values = [0, 0]'), edit(5, 'api.py', 'import rates', check='import api')],
                        'Unresolved')
        result = solve(self.ws, 'Set both rates.', execute=True, client=client, limit=6)
        snapshot = json.loads(client.requests[4]['input'][0]['content'].split('\n', 1)[1])
        self.assertEqual({p['code']: p.get('last_pass_revision') for p in snapshot['failing_probes']}, {a: 1, b: 2})
        self.assertEqual(snapshot['previous_drafts'], {'1': {'rates.py': 'values = [1, 0]'},
                                                       '2': {'rates.py': 'values = [0, 2]'}})
        self.assertEqual(result['checks']['regressions'], 2)
        self.assertFalse(result['verified'])

    def test_oversize_passing_draft_never_appears_as_a_partial_file_on_regression(self):
        probe = 'from rates import value\nassert value == 7'
        large = '# earlier source\n' * 2000 + 'value = 7'
        client = Script([edit(1, 'rates.py', large, check=probe)],
                        [edit(2, 'rates.py', 'value = 8', check='import rates')], 'Failed')
        result = solve(self.ws, 'Prepare rates.', execute=True, client=client, limit=4)
        snapshot = json.loads(client.requests[2]['input'][0]['content'].split('\n', 1)[1])
        self.assertNotIn('previous_drafts', snapshot)
        self.assertEqual(snapshot['failing_probes'][0].get('last_pass_revision'), 1)
        self.assertNotIn('earlier source', str(snapshot))
        self.assertEqual(result['verification'], 'failed')

    def test_original_regression_stays_visible_ahead_of_recent_draft_failures(self):
        baseline = 'from calc import increment\nassert increment(2)==1, "original"'
        draft = 'from calc import increment\nassert increment(4)==6, "draft"'
        extra = [call(i+5, 'check', code=f'assert False, "extra {i}"') for i in range(4)]
        client = Script([call(1, 'check', code=baseline)],
                        [edit(2, 'calc.py', '1 if x == 2 else x + 2', 'x - 1', check=draft)],
                        [edit(3, 'calc.py', 'x + 1', '1 if x == 2 else x + 2', check='import calc'),
                         edit(4, 'api.py', 'import calc', check='import api'), *extra], 'Report')
        result = solve(self.ws, 'Preserve behavior and add api.py', execute=True, client=client, limit=5)
        snapshot = json.loads(client.requests[-1]['input'][0]['content'].split('\n', 1)[1])
        self.assertEqual(snapshot['failing_probes'][0]['code'], baseline)
        self.assertIs(snapshot['failing_probes'][0]['passed_before_edits'], True)
        self.assertEqual(result['checks']['items'][0]['code'], baseline)
        self.assertEqual(result['checks']['regressions'], 2)

    def test_review_points_out_unused_required_inputs_and_visible_mutation(self):
        code = ('def pick(values, limit, option=None):\n'
                '    values.sort()\n    return [v for v in values if v]\n')
        client = Script([edit(1, 'items.py', code, check='from items import pick\nassert pick([2], 1) == [2]')],
                        'SKIP', 'Report')
        solve(self.ws, 'Pick at most limit elements without changing inputs.', client=client, execute=True)
        caller, reviewer = client.requests[1:]
        self.assertNotIn('values.sort', str(caller))
        snapshot = json.loads(reviewer['input'][0]['content'].split('\n', 1)[1])
        notes = snapshot.get('api_observations', [])
        self.assertEqual(len(notes), 1)
        self.assertEqual(notes[0]['unused_required'], ['limit'])
        self.assertEqual(notes[0]['possible_mutation'], ['values'])
        self.assertEqual(notes[0]['function'], 'pick')

    def test_direct_review_of_simple_covered_api_keeps_a_repair_turn(self):
        check = 'from labels import prefix\nassert prefix("ab") == "a"\nassert prefix("") == ""'
        client = Script([edit(1, 'labels.py', 'def prefix(value): return value[:1]', check=check)],
                        'Checked', 'Unnecessary review')
        result = solve(self.ws, 'Add labels.prefix', execute=True, client=client)
        self.assertEqual(result['calls'], 2)
        self.assertTrue(result['verified'])
        self.assertIn('edit', {t['name'] for t in client.requests[-1]['tools']})
        self.assertIn('value[:1]', str(client.requests[-1]['input']))
        self.assertTrue(self.ws.check(check)['ok'])

    def test_fixed_or_equal_operands_need_an_independent_example(self):
        for expression, cases in [('price - fee', [(5, 0, 5), (7, 0, 7)]),
                                  ('fee - price', [(0, 4, 4), (0, 3, 3)]),
                                  ('price + price + fee - fee', [(2, 2, 4), (3, 3, 6)])]:
            with self.subTest(expression=expression):
                workspace = Workspace(self.root)
                checks = 'from bill import total\n' + '\n'.join(
                    f'assert total({a}, {b}) == {expected}' for a, b, expected in cases)
                client = Script([edit(1, 'bill.py', f'def total(price, fee): return {expression}', check=checks)],
                                [call(2, 'observe', code='from bill import total\nprint(total(7, 2))')],
                                [edit(3, 'bill.py', 'price + fee', expression,
                                      check='from bill import total\nassert total(7, 2) == 9')], 'Fixed')
                result = solve(workspace, 'Include the fee in the total price.', execute=True, client=client, limit=6)
                self.assertEqual([t['name'] for t in client.requests[1]['tools']], ['observe'])
                self.assertNotIn(expression, str(client.requests[1]))
                self.assertNotEqual(outputs(client.requests[2])['call_2']['output'].strip(), '9')
                self.assertEqual((result['verified'], result['checks']['passed']), (True, 2))
                self.assertTrue(workspace.check('from bill import total\nassert total(4, 3) == 7')['ok'])

    def test_different_examples_can_cover_each_operand_across_checks(self):
        client = Script([edit(1, 'bill.py', 'def total(price, fee): return price + fee',
                              check='from bill import total\nassert total(5, 0) == 5\nassert total(7, 0) == 7'),
                         call(2, 'check', code='import bill as b\nassert b.total(5, 2) == 7')], 'Done', 'Extra')
        events = []
        result = solve(self.ws, 'Combine price and fee.', execute=True, client=client, emit=events.append)
        self.assertEqual((result['calls'], result['verified']), (2, True))
        self.assertIn('direct_review', [e['kind'] for e in events])

    def test_optional_arguments_must_change_the_effective_inputs(self):
        cases = [('total(5) == 5', 'total(5, 0) == 5', True),
                 ('total(5) == 5', 'total(7) == 7', True),
                 ('total(5) == 5', 'total(7, 2) == 9', False)]
        for a, b, needs_caller in cases:
            with self.subTest(a=a, b=b):
                checks = f'from bill import total\nassert {a}\nassert {b}'
                client = Script([edit(1, 'bill.py', 'def total(price=1, fee=0): return price+fee', check=checks)],
                                'SKIP' if needs_caller else 'Done', 'Done')
                events = []
                result = solve(Workspace(self.root), 'Add price and fee.', client=client, execute=True,
                               emit=events.append, limit=6)
                self.assertTrue(result['verified'])
                self.assertIn('consumer' if needs_caller else 'direct_review', [e['kind'] for e in events])

    def test_varying_two_operands_together_can_hide_an_unused_option(self):
        source = 'def total(price, fee=0): return price'
        checks = 'from bill import total\nassert total(5) == 5\nassert total(7, 2) == 7'
        probe = 'from bill import total\nprint(total(5), total(5, 2), total(5))'
        client = Script([edit(1, 'bill.py', source, check=checks)], [call(2, 'observe', code=probe)], 'Report')
        solve(self.ws, 'Include the fee in the total.', client=client, execute=True, limit=6)
        self.assertEqual([t['name'] for t in client.requests[1]['tools']], ['observe'])
        self.assertNotIn('unused_optional', str(client.requests[1]))
        snapshot = json.loads(client.requests[2]['input'][0]['content'].split('\n', 1)[1])
        self.assertEqual(snapshot['api_observations'][0]['unused_optional'], ['fee'])
        self.assertEqual(outputs(client.requests[2])['call_2']['output'].strip(), '5 5 5')

    def test_overwritten_public_declaration_is_not_the_checked_callable(self):
        for replacement in ('from builtins import abs as scale', 'scale = abs',
                            'if True:\n    scale = abs', 'def scale(value, /): return abs(value)',
                            'def _g(x=(scale := abs)): pass', 'async def _g(*, x=(scale := abs)): pass',
                            'class _G:\n    global scale\n    from builtins import abs as scale'):
            with self.subTest(replacement=replacement):
                source = f'def scale(old_name): return old_name\n{replacement}\n'
                checks = 'from amounts import scale\nassert scale(-3) == 3\nassert scale(-1) == 1'
                client = Script([edit(1, 'amounts.py', source, check=checks)], 'SKIP', 'Done')
                result = solve(Workspace(self.root), 'Create amounts.scale.', client=client, execute=True, limit=6)
                self.assertTrue(result['verified'])
                self.assertEqual([t['name'] for t in client.requests[1]['tools']], ['observe'])
                self.assertNotIn('old_name', str(client.requests[1]['input']))
                if replacement.startswith('def scale('):
                    self.assertIn('def scale(value, /)', str(client.requests[1]['input']))

    def test_changed_defaults_cannot_make_repeated_operands_look_distinct(self):
        checks = 'from bill import total\nassert total(5) == 5\nassert total(7, 0) == 7'
        for change in ('total.__defaults__ = (0,)', 'setattr(total, "__defaults__", (0,))',
                       '_ref = total\n_ref.__defaults__ = (0,)'):
            with self.subTest(change=change):
                source = f'def total(price, fee=3): return price - fee\n{change}'
                client = Script([edit(1, 'bill.py', source, check=checks)],
                                [call(2, 'observe', code='from bill import total\nprint(total(5, 2))')], 'Report')
                events = []
                result = solve(Workspace(self.root), 'Include the fee in the total.', client=client, execute=True,
                               emit=events.append, limit=6)
                self.assertTrue(result['verified'])
                self.assertNotIn('direct_review', [e['kind'] for e in events])
                self.assertNotIn('def total', str(client.requests[1]['input']))
                self.assertEqual(outputs(client.requests[2])['call_2']['output'].strip(), '3')

    def test_uncertain_declarations_supply_no_review_hints(self):
        source = ('def scale(old_name): return 0\ndef _g(x=(scale := abs)): pass\n'
                  'def total(items, *, fee=1): return sorted(items)\ntotal.__kwdefaults__["fee"] = 0\n')
        client = Script([edit(1, 'amounts.py', source, check='import amounts')], 'SKIP', 'Report')
        solve(self.ws, 'Add amounts.py.', client=client, execute=True, limit=6)
        self.assertNotIn('Declared call shapes', str(client.requests[1]['input']))
        snapshot = json.loads(client.requests[2]['input'][0]['content'].split('\n', 1)[1])
        self.assertNotIn('api_observations', snapshot)

    def test_earlier_helpers_can_replace_a_later_callable_or_its_defaults(self):
        cases = [('global scale; scale = abs', 'def scale(old_name): return old_name',
                  'from amounts import scale\nassert scale(-3) == 3\nassert scale(-1) == 1'),
                 ('total.__defaults__ = (0,)', 'def total(price, fee=3): return price - fee',
                  'from amounts import total\nassert total(5) == 5\nassert total(7, 0) == 7'),
                 ('setattr(total, "__defaults__", (0,))', 'def total(price, fee=3): return price - fee',
                  'from amounts import total\nassert total(5) == 5\nassert total(7, 0) == 7')]
        for effect, declaration, checks in cases:
            with self.subTest(effect=effect):
                source = f'def _set(): {effect}\n{declaration}\n_set()'
                client = Script([edit(1, 'amounts.py', source, check=checks)], 'SKIP', 'Report')
                events = []
                result = solve(Workspace(self.root), 'Create amounts.py.', client=client, execute=True,
                               emit=events.append, limit=6)
                self.assertTrue(result['verified'])
                self.assertNotIn('direct_review', [e['kind'] for e in events])
                self.assertEqual([t['name'] for t in client.requests[1]['tools']], ['observe'])
                self.assertNotIn('Declared call shapes', str(client.requests[1]['input']))

    def test_earlier_helper_invalidates_only_the_affected_review_hints(self):
        source = ('def _set():\n    global scale\n    scale = abs\n'
                  'def scale(old_name): return 0\ndef order(items): return sorted(items)\n_set()')
        client = Script([edit(1, 'amounts.py', source, check='import amounts')], 'SKIP', 'Report')
        solve(self.ws, 'Create amounts.py.', client=client, execute=True, limit=6)
        self.assertNotIn('old_name', str(client.requests[1]['input']))
        self.assertIn('def order(items)', str(client.requests[1]['input']))
        snapshot = json.loads(client.requests[2]['input'][0]['content'].split('\n', 1)[1])
        self.assertEqual([note['function'] for note in snapshot['api_observations']], ['order'])

    def test_unrelated_imports_and_local_bindings_keep_the_call_shape(self):
        source = ('def scale(value): return value * 2\nfrom math import sqrt\n'
                  'class _Local:\n    scale = 3\n'
                  'def _other():\n    scale = 2\n    return (scale := 4)\n')
        client = Script([edit(1, 'amounts.py', source, check='import amounts')], 'SKIP', 'Done')
        solve(self.ws, 'Create amounts.scale.', execute=True, client=client, limit=6)
        self.assertIn('def scale(value)', str(client.requests[1]['input']))

    def test_unrelated_changes_leave_a_simple_callable_eligible_for_direct_review(self):
        source = ('class _Init:\n    global scale\n    scale = abs\n'
                  'def _local():\n    scale = 1\n    return scale\n'
                  'def scale(value): return 2 * value\n'
                  'def _helper(n=1): return scale(n)\n_helper.__defaults__ = (2,)\n'
                  'class _Local:\n    scale = 3\nif __name__ == "__main__": print(scale(4))')
        checks = 'from amounts import scale\nassert scale(3) == 6\nassert scale(-2) == -4'
        client = Script([edit(1, 'amounts.py', source, check=checks)], 'Done', 'Extra')
        events = []
        result = solve(self.ws, 'Create amounts.scale.', execute=True, client=client, emit=events.append)
        self.assertEqual((result['verified'], result['calls']), (True, 2))
        self.assertIn('direct_review', [e['kind'] for e in events])

    def test_blind_caller_gets_the_callable_interface_without_the_implementation(self):
        task = 'Add an async conversion function in units.py. Multiply by the requested scale.'
        source = ('def _helper(): return 49\n'
                  'async def convert_raw(raw: "private_annotation", /, scale=49, *flags, '
                  'digits, style="private_default", **options) -> "private_return":\n'
                  '    """private_docstring"""\n    return raw * scale\n')
        client = Script([edit(1, 'units.py', source, check='import units\nprint("private_log")')],
                        [call(2, 'observe', code='import units, asyncio\n'
                              'print(asyncio.run(units.convert_raw(5, 2, digits=1)))')], 'Done')
        result = solve(self.ws, task, execute=True, client=client, limit=6)
        caller, reviewer = client.requests[1:]
        self.assertEqual(caller['input'][-1]['content'], task)
        self.assertIn('async def convert_raw(raw, /, scale=..., *flags, digits, style=..., **options)',
                      str(caller['input']))
        for hidden in ('private_', '_helper', '49', 'raw * scale', 'import units'):
            self.assertNotIn(hidden, str(caller['input']))
        self.assertEqual(outputs(reviewer)['call_2']['output'].strip(), '10')
        self.assertEqual((result['calls'], result['checks']['passed']), (3, 1))

    def test_large_new_module_exposes_only_bounded_complete_signatures(self):
        source = 'def ' + 'huge' * 300 + '(x): return x\n' + ''.join(
            f'def entry{i}(n, *, mode=None): return n + 17\n' for i in range(20))
        client = Script([edit(1, 'routes.py', source, check='import routes')], 'SKIP', 'Report')
        solve(self.ws, 'Create public routes.', execute=True, client=client, limit=6)
        caller = client.requests[1]
        self.assertEqual([t['name'] for t in caller['tools']], ['check'])
        message = str(caller['input'])
        self.assertIn('def entry0(n, *, mode=...)', message)
        self.assertNotIn('huge', message)
        self.assertNotIn('n + 17', message)
        self.assertLessEqual(message.count('def entry'), 4)

    def test_builtin_or_rebound_name_cannot_stand_in_for_the_new_api(self):
        cases = ('', 'from builtins import abs\n', 'from scale import abs\nimport builtins\nabs = builtins.abs\n',
                 'from scale import abs\nassert abs(1) == 1\ndel abs\n')
        for setup in cases:
            with self.subTest(setup=setup):
                checks = setup + 'assert abs(-1) == 1\nassert abs(-2) == 2'
                client = Script([edit(1, 'scale.py', 'def abs(value): return value', check=checks)],
                                [call(2, 'observe', code='import scale\nprint(scale.abs(-5))')],
                                [edit(3, 'scale.py', 'return -value if value < 0 else value', 'return value',
                                      check='from scale import abs\nassert abs(-5) == 5')], 'Done')
                events = []
                result = solve(Workspace(self.root), 'Implement scale.abs.', client=client, execute=True,
                               emit=events.append, limit=6)
                self.assertIn('consumer', [e['kind'] for e in events])
                self.assertEqual(outputs(client.requests[2])['call_2']['output'].strip(), '-5')
                self.assertTrue(result['verified'])

    def test_distinct_import_aliases_do_not_count_as_distinct_inputs(self):
        setup = 'from colors import shade as first, shade as second\nassert first(8) == 9\n'
        for arg, calls in ((8, 3), (0, 2)):
            with self.subTest(arg=arg):
                check = setup + f'assert second({arg}) == {arg + 1}'
                client = Script([edit(1, 'colors.py', 'def shade(value): return value + 1', check=check)],
                                'SKIP', 'Done')
                result = solve(Workspace(self.root), 'Implement colors.shade.', client=client, execute=True)
                self.assertEqual(result['calls'], calls)

    def test_alternate_literal_spelling_does_not_add_a_second_input(self):
        probe = 'import store as s\nassert s.sign(0) == 0\nassert s.sign(-0) == 0'
        client = Script([edit(1, 'store.py', 'def sign(x): return 0', check=probe)],
                        [call(2, 'observe', code='import store\nprint(store.sign(2))')], 'Report')
        solve(self.ws, 'Return the sign of x.', client=client, execute=True)
        self.assertNotIn('return 0', str(client.requests[1]))
        self.assertEqual(outputs(client.requests[2])['call_2']['output'].strip(), '0')

    def test_same_literal_value_in_nested_inputs_still_gets_independent_review(self):
        probe = 'import vectors\nassert vectors.head([0]) == 0\nassert vectors.head([-0]) == 0'
        client = Script([edit(1, 'vectors.py', 'def head(v): return v[0]', check=probe)], 'SKIP', 'Report')
        result = solve(self.ws, 'Get the first element.', client=client, execute=True)
        self.assertEqual(result['calls'], 3)
        self.assertEqual([t['name'] for t in client.requests[1]['tools']], ['observe'])

    def test_checked_package_is_not_evidence_for_its_dotted_filename(self):
        (self.root / 'items').mkdir()
        (self.root / 'items' / 'total.py').write_bytes(b'def price(n): return n * 2\n')
        probe = 'from items.total import price\nassert price(2)==4\nassert price(3)==6'
        client = Script([edit(1, 'items.total.py', 'def price(n): return n + 1', check=probe)], 'SKIP', 'Report')
        result = solve(self.ws, 'Create items.total.py.', client=client, execute=True)
        self.assertEqual(result['calls'], 3)
        self.assertNotIn('n + 1', str(client.requests[1]))

    def test_review_does_not_claim_an_empty_expansion_or_reuse_an_input_after_mutation(self):
        probe = ('from bags import take\nitems = [9]\nassert take(items) == 9\nassert items == []\n'
                 'for value in [*[]]:\n    assert take(value) == "unreachable"')
        client = Script([edit(1, 'bags.py', 'def take(items): return items.pop()', check=probe)], 'SKIP', 'OK')
        solve(self.ws, 'Create bags.take.', client=client, execute=True)
        evidence = json.loads(client.requests[2]['input'][0]['content'].split('\n', 1)[1])['passing_assertions']
        self.assertNotIn('unreachable', str(evidence))
        self.assertFalse(any('items = [9]' in sample and 'items == []' in sample for sample in evidence))
        self.assertTrue(any('items = [9]' in sample and 'take(items)' in sample for sample in evidence))

    def test_reviewer_can_reconstruct_current_assignments_and_table_examples(self):
        check = ('from badges import label\nnoise = "scratch only"\n'
                 'entry = "rio"\nactual = label(entry)\nassert actual == "RIO", "debug string"\n'
                 'for value, want in [("lima", "LIMA"), ("oslo", "OSLO")]:\n'
                 '    assert label(value) == want, "not evidence"\n'
                 'for unused in []:\n    assert label("unreachable") == "bad"\nprint("scratch log")')
        client = Script([edit(1, 'badges.py', 'def label(name): return name.upper()', check=check)], 'SKIP', 'OK')
        solve(self.ws, 'Generate badges.', client=client, execute=True)
        consumer, reviewer = client.requests[1:]
        evidence = json.loads(reviewer['input'][0]['content'].split('\n', 1)[1])['passing_assertions']
        for item in ('rio', 'label(entry)', 'actual', 'oslo', 'label(value)', 'want'):
            self.assertIn(item, str(evidence))
            self.assertNotIn(item, str(consumer['input']))
        for noise in ('scratch only', 'debug string', 'not evidence', 'unreachable', 'scratch log'):
            self.assertNotIn(noise, str(reviewer))
        self.assertLessEqual(sum(map(len, evidence)), 720)

    def test_review_distinguishes_a_whole_argument_from_its_elements(self):
        for expression in ('[*left, right]', 'left + [right]', '[right, *left]', 'list(left) + [right]'):
            with self.subTest(expression=expression):
                probe = ('from feed import combine\nassert combine([], [2, 3]) == [[2, 3]]\n'
                         'assert combine([], []) == [[]]')
                draft = f'def combine(left, right): return {expression}'
                client = Script([edit(1, 'feed.py', draft, check=probe)],
                                [call(2, 'observe', code='from feed import combine\nprint(combine([1], [2, 3]))')],
                                'Both inputs represent different things.')
                workspace = Workspace(self.root)
                result = solve(workspace, 'Combine the two inputs.', execute=True, client=client, limit=6)
                self.assertEqual([t['name'] for t in client.requests[1]['tools']], ['observe'])
                self.assertNotIn('single_item_inputs', str(client.requests[1]))
                snapshot = json.loads(client.requests[2]['input'][0]['content'].split('\n', 1)[1])
                self.assertTrue(snapshot.get('api_observations'))
                self.assertEqual(snapshot['api_observations'][0]['single_item_inputs'], ['right'])
                self.assertTrue(result['verified'])
                self.assertEqual(workspace.read('feed.py'), draft)

    def test_flat_sequence_merge_still_gets_direct_review(self):
        probe = ('from feed import combine\nassert combine([1], [2, 3]) == [1, 2, 3]\n'
                 'assert combine([1], []) == [1]')
        client = Script([edit(1, 'feed.py', 'def combine(left, right): return [*left, *right]', check=probe)], 'OK')
        self.assertEqual(solve(self.ws, 'Join two sequences.', execute=True, client=client)['calls'], 2)

    def test_grouping_two_sequences_needs_a_shape_probe_but_pairing_scalars_does_not(self):
        for left, right, route in [([1], [2, 3], 'consumer'), (1, 2, 'direct_review')]:
            with self.subTest(route=route):
                checks = (f'from pairs import pair\nassert pair({left}, {right}) == {[left, right]}\n'
                          f'assert pair({right}, {left}) == {[right, left]}')
                draft = 'def pair(left, right): return [left, right]'
                client = Script([edit(1, 'pairs.py', draft, check=checks)], 'SKIP', 'Report')
                events = []
                result = solve(Workspace(self.root), 'Combine two inputs.', client=client, execute=True,
                               emit=events.append, limit=6)
                self.assertTrue(result['verified'])
                self.assertIn(route, [e['kind'] for e in events])

    def test_grouped_sequences_trigger_review_regardless_of_check_order(self):
        scalars = 'assert pair(1, 2) == [1, 2]\nassert pair(3, 4) == [3, 4]'
        sequences = 'assert pair([5], [6, 7]) == [[5], [6, 7]]'
        setup = 'from pairs import pair\n'
        for first, last in ((scalars, sequences), (sequences, scalars)):
            for separate in (False, True):
                with self.subTest(first=first, separate=separate):
                    draft = 'def pair(left, right): return [left, right]'
                    check = setup + first + ('' if separate else '\n' + last)
                    calls = [edit(1, 'pairs.py', draft, check=check)]
                    if separate:
                        calls.append(call(2, 'check', code=setup + last))
                    client = Script(calls, 'SKIP', 'Done')
                    events = []
                    result = solve(Workspace(self.root), 'Combine the inputs.', client=client, execute=True,
                                   emit=events.append, limit=6)
                    self.assertEqual(result['checks']['passed'], 2 if separate else 1)
                    self.assertIn('consumer', [e['kind'] for e in events])
                    self.assertNotIn('[[5]', str(client.requests[1]['input']))

    def test_optional_sequence_as_one_item_gets_an_independent_shape_example(self):
        draft = 'def attach(rows, tail=()): return [*rows, tail]'
        checks = ('from feed import attach\nassert attach([3]) == [3, ()]\n'
                  'assert attach([2], (4, 8)) == [2, (4, 8)]')
        probe = 'from feed import attach\nprint(attach([1, 2], (5, 6, 7)))'
        client = Script([edit(1, 'feed.py', draft, check=checks)], [call(2, 'observe', code=probe)], 'Report')
        result = solve(self.ws, 'Attach the tail to the rows.', client=client, execute=True, limit=6)
        self.assertEqual([t['name'] for t in client.requests[1]['tools']], ['observe'])
        caller, reviewer = client.requests[1:]
        self.assertIn('def attach(rows, tail=...)', str(caller['input']))
        for hidden in ('[*rows', '(4, 8)', 'single_item_inputs'):
            self.assertNotIn(hidden, str(caller))
        snapshot = json.loads(reviewer['input'][0]['content'].split('\n', 1)[1])
        self.assertEqual(snapshot['api_observations'][0]['single_item_inputs'], ['tail'])
        self.assertEqual(outputs(reviewer)['call_2']['output'].strip(), '[1, 2, (5, 6, 7)]')
        self.assertEqual((result['checks']['passed'], self.ws.read('feed.py')), (1, draft))

    def test_repeated_omission_of_mutable_default_is_observed_in_one_process(self):
        draft = 'def collect(item, *, bucket=[]):\n    bucket.append(item)\n    return bucket'
        checks = 'from bags import collect\nassert collect(11) == [11]\nassert collect(12, bucket=[]) == [12]'
        probe = 'from bags import collect\na = collect(3)\nprint(a.copy(), collect(4), a)'
        fixed = draft.replace('bucket=[]):', 'bucket=None):\n    if bucket is None: bucket = []')
        repeat = 'from bags import collect\na = collect(3)\nassert collect(4) == [4]\nassert a == [3]'
        client = Script([edit(1, 'bags.py', draft, check=checks)], [call(2, 'observe', code=probe)],
                        [edit(3, 'bags.py', fixed, check=repeat)], 'Fixed')
        result = solve(self.ws, 'Collect in a fresh bucket when omitted.', client=client, execute=True, limit=6)
        _, caller, reviewer, final = client.requests
        for hidden in ('bucket=[]', 'collect(11)', 'mutable_defaults', 'bucket.append'):
            self.assertNotIn(hidden, str(caller))
        before, after = [json.loads(r['input'][0]['content'].split('\n', 1)[1]) for r in (reviewer, final)]
        self.assertTrue(before.get('api_observations'))
        self.assertEqual(before['api_observations'][0]['possible_mutation'], ['bucket'])
        self.assertEqual(before['api_observations'][0]['mutable_defaults'], ['bucket'])
        self.assertNotIn('mutable_defaults', after['api_observations'][0])
        self.assertEqual(outputs(reviewer)['call_2']['output'].strip(), '[3] [3, 4] [3, 4]')
        self.assertEqual((result['verified'], result['checks']['passed']), (True, 2))

    def test_reviewer_sees_the_same_omitted_option_before_and_after_override(self):
        checks = ('from bill import total\nassert total(3) == 3\nassert total(3, fee=2) == 5\n'
                  'assert total(3) == 3, "scratch"')
        client = Script([edit(1, 'bill.py', 'def total(price, *, fee=0): return price + fee', check=checks)],
                        'SKIP', 'Report')
        solve(self.ws, 'Compute a total with an optional fee.', client=client, execute=True, limit=6)
        self.assertNotIn('total(3)', str(client.requests[1]))
        snapshot = json.loads(client.requests[2]['input'][0]['content'].split('\n', 1)[1])
        self.assertEqual(snapshot['passing_assertions'], ['total(3) == 3', 'total(3, fee=2) == 5', 'total(3) == 3'])

    def test_repeated_calls_in_one_check_remain_distinct_from_replays_in_fresh_processes(self):
        check = 'from bags import collect\nassert collect(3) == [3]'
        draft = 'def collect(item, *, bucket=()): return [*bucket, item]'
        for same_process in (False, True):
            with self.subTest(same_process=same_process):
                first = check + ('\nassert collect(3) == [3]' if same_process else '')
                checks = [edit(1, 'bags.py', draft, check=first)]
                if not same_process:
                    checks.append(call(2, 'check', code=check + '\n'))
                client = Script(checks, 'SKIP', 'Report')
                solve(Workspace(self.root), 'Collect items.', client=client, execute=True, limit=6)
                snapshot = json.loads(client.requests[2]['input'][0]['content'].split('\n', 1)[1])
                self.assertEqual(snapshot['passing_assertions'], ['collect(3) == [3]'] * (2 if same_process else 1))

    def test_review_exposes_natural_order_despite_two_nondiscriminating_examples(self):
        checks = ('from labels import rank\nassert rank(["b", "a"]) == ["a", "b"]\n'
                  'assert rank(["bbb", "a"]) == ["a", "bbb"]')
        client = Script([edit(1, 'labels.py', 'def rank(words): return sorted(words)', check=checks)],
                        [call(2, 'observe', code='from labels import rank\nprint(rank(["aa", "z"]))')],
                        [edit(3, 'labels.py', 'sorted(words, key=lambda s: (len(s), s))', 'sorted(words)',
                              check='from labels import rank\nassert rank(["aa", "z"]) == ["z", "aa"]')], 'OK')
        result = solve(self.ws, 'Order by length, then alphabetically.', execute=True, client=client, limit=6)
        self.assertEqual([t['name'] for t in client.requests[1]['tools']], ['observe'])
        self.assertNotIn('sorted(words)', str(client.requests[1]))
        before, after = (json.loads(req['input'][0]['content'].split('\n', 1)[1]) for req in client.requests[2:])
        self.assertEqual(before['api_observations'][0]['natural_order'], ['words'])
        self.assertNotIn('api_observations', after)
        self.assertEqual((result['calls'], result['verification']), (4, 'passed'))

    def test_review_identifies_unconverted_match_and_iterator_results_without_certifying_them(self):
        for expression, kind in [('re.match("#", line)', 'match_or_none'), ('map(str, line)', 'iterator')]:
            with self.subTest(expression=expression):
                draft = f'import re\ndef label(line): return {expression}'
                client = Script([edit(1, 'labels.py', draft, check='from labels import label\nassert label("#1")')],
                                'SKIP', 'Report')
                solve(Workspace(self.root), 'Implement labels.label.', execute=True, client=client, limit=6)
                caller, reviewer = client.requests[1:]
                self.assertNotIn(expression, str(caller))
                snapshot = json.loads(reviewer['input'][0]['content'].split('\n', 1)[1])
                self.assertIn(kind, str(snapshot.get('api_observations')))
        client = Script([edit(1, 'labels.py', 'import re\ndef label(line): return re.match("#", line) is not None',
                              check='from labels import label\nassert label("#1") is True')], 'SKIP', 'Report')
        solve(self.ws, 'Check if a label is present.', execute=True, client=client, limit=6)
        self.assertNotIn('api_observations', client.requests[-1]['input'][0]['content'])

    def test_regression_reports_whether_behavior_existed_before_the_draft(self):
        original = 'from calc import increment\nassert increment(3)==2'
        draft = 'from calc import increment\nassert increment(3)==5'
        for before in (False, True):
            with self.subTest(before=before):
                first = call(1, 'check', code=original) if before else edit(1, 'calc.py', 'x + 2', 'x - 1', check=draft)
                events = []
                client = Script([first], [edit(2, 'calc.py', 'x + 1', 'x - 1' if before else 'x + 2',
                                               check='from calc import increment\nassert increment(3)==4')], 'Report')
                result = solve(Workspace(self.root), 'Fix increment', execute=True, client=client,
                               limit=3, emit=events.append)
                diagnostic = outputs(client.requests[2])['call_2']['check']['regression']
                self.assertIs(diagnostic.get('passed_before_edits'), before)
                self.assertEqual(result['verification'], 'failed')
                self.assertEqual(result['checks']['regressions'], 1)
                kinds = [event['kind'] for event in events]
                self.assertEqual(kinds.count('replay'), 1)
                self.assertEqual(kinds.count('regression'), 1)
                self.assertEqual(kinds.count('check_passed'), 2)

    def test_replays_return_every_current_diagnostic_alongside_regression(self):
        prefix = 'from calc import increment\n'
        probes = [prefix + f'assert increment({n}) > 50, f"case {n}: {{increment({n})}}"' for n in (1, 2)]
        baseline = prefix + 'assert increment(8)==7, "original"'
        client = Script([call(1, 'check', code=baseline), call(2, 'check', code=probes[0]),
                         call(3, 'check', code=probes[1])],
                        [edit(4, 'calc.py', 'x + 1', 'x - 1', check='import calc')], 'Report')
        result = solve(self.ws, 'Fix increment', client=client, execute=True, limit=3)
        reply = outputs(client.requests[2])['call_4']['check']
        self.assertEqual(result['checks']['failed'], 3)
        self.assertIn('original', reply['regression']['output'])
        self.assertIn('case 1: 2', str(reply))
        self.assertIn('case 2: 3', str(reply))

    def test_one_time_observation_neither_certifies_nor_replays_after_a_fix(self):
        observation = call(2, 'observe', code='from calc import increment\nassert increment(3)==2\nprint("observed")')
        client = Script([edit(1, 'test.py', 'from calc import increment\nassert increment(3)==4'), observation],
                        [edit(3, 'calc.py', 'x + 1', 'x - 1', check='import test')], 'Done')
        result = solve(self.ws, 'Confirm the old result once, then fix.', execute=True, client=client, limit=3)
        self.assertIn('observed', outputs(client.requests[1])['call_2'].get('output', ''))
        self.assertTrue(result['verified'])
        client = Script([call(1, 'observe', code='print(3)')], 'Done')
        result = solve(self.ws, 'Show output', execute=True, client=client)
        self.assertEqual(result['verification'], 'not_run')
        client = Script([call(1, 'observe', code='print(3)')], 'Done')
        with patch.object(Workspace, 'check', side_effect=AssertionError('must not execute')):
            solve(self.ws, 'Show output', execute=False, client=client)
        self.assertFalse(outputs(client.requests[1])['call_1']['ok'])

    def test_review_reproduces_a_failure_with_its_actual_source_line(self):
        assertion = 'assert increment(9) == 10'
        client = Script([call(1, 'edit', edits=[
            {'path': 'calc.py', 'old': 'x - 1', 'new': 'x + 2'},
            {'path': 'api.py', 'old': None, 'new': 'from calc import increment\n'}],
            check='from api import increment\n' + assertion)],
            [edit(2, 'calc.py', 'x + 1', 'x + 2', check='import api')], 'Fixed')
        result = solve(self.ws, 'Increment by one.', execute=True, client=client, limit=5)
        review = client.requests[1]['input']
        self.assertFalse(outputs(client.requests[1]))
        self.assertIn(assertion, str(review))
        self.assertIn('AssertionError', str(review))
        self.assertTrue(result['verified'])

    def test_independent_contract_check_has_no_draft_and_guides_a_repair(self):
        task = 'Make calc.increment return the next integer and re-export from api.py.'
        draft = call(1, 'edit', edits=[
            {'path': 'calc.py', 'old': 'x - 1', 'new': 'abs(x) + 1'},
            {'path': 'api.py', 'old': None, 'new': 'from calc import increment\n'}],
            check="from calc import increment\nassert increment(1)==2\nprint('draft-output')")
        probe = 'from api import increment\nassert increment(-3) == -2'
        client = Script([draft], [call(2, 'check', code=probe)],
                        [edit(3, 'calc.py', 'x + 1', 'abs(x) + 1', check='import api')], 'Fixed')
        events = []
        result = solve(self.ws, task, client=client, execute=True, emit=events.append, limit=6)
        _, author, repair, last = client.requests
        self.assertEqual([tool['name'] for tool in author['tools']], ['check'])
        self.assertEqual(author['input'][-1], {'role': 'user', 'content': task})
        self.assertIn('return x - 1', str(author['input']))
        self.assertNotIn('abs(x)', str(author))
        self.assertNotIn('draft-output', str(author))
        self.assertIn('abs(x) + 1', str(repair['input']))
        self.assertIn('assert increment(-3)', outputs(repair)['call_2']['output'])
        self.assertIn('AssertionError', outputs(repair)['call_2']['output'])
        self.assertIn('edit', {tool['name'] for tool in repair['tools']})
        self.assertTrue(outputs(last)['call_3']['ok'])
        self.assertEqual((result['calls'], result['input'], result['output']), (4, 76, 28))
        self.assertEqual(result['verification'], 'passed')
        self.assertEqual(sum(e['kind'] == 'challenge' for e in events), 1)
        self.assertEqual(self.ws.read('calc.py').splitlines(), ['def increment(x):', '    return x + 1'])

    def test_independent_author_cannot_edit_or_end_the_task(self):
        for turn in ('Cannot derive a reliable check', [edit(2, 'calc.py', 'clobbered')],
                     [call(2, 'check', code='pass'), edit(3, 'extra.py', 'unexpected')]):
            with self.subTest(turn=turn):
                workspace = Workspace(self.root)
                client = Script([edit(1, 'substantial.py', '# long header\n' * 100 + 'value = 3\n')],
                                turn, [call(4, 'check', code='import substantial\nassert substantial.value == 3')],
                                'Actual answer')
                result = solve(workspace, 'Add substantial.py', client=client, execute=True)
                self.assertEqual(result['answer'], 'Actual answer')
                self.assertTrue(result['verified'])
                self.assertEqual([change['path'] for change in workspace.changes()], ['substantial.py'])
                self.assertNotIn('clobbered', str(client.requests[2]))

    def test_new_public_function_gets_a_blind_consumer_example_before_review(self):
        task = 'Add public labels.initials(full_name), taking the initials of all the words.'
        draft = 'def initials(full_name):\n    return full_name[0]\n'
        probe = 'from labels import initials\nprint("expected AB; got", initials("Alice Baker"))'
        client = Script([edit(1, 'labels.py', draft, check='from labels import initials\nassert initials("One")=="O"')],
                        [call(2, 'observe', code=probe)],
                        [edit(3, 'labels.py', '"".join(s[0] for s in full_name.split())', 'full_name[0]',
                              check='from labels import initials\nassert initials("Alice Baker")=="AB"')], 'Fixed')
        events = []
        result = solve(self.ws, task, client=client, execute=True, emit=events.append, limit=6)
        _, consumer, reviewer, _ = client.requests
        self.assertEqual([t['name'] for t in consumer['tools']], ['observe'])
        self.assertNotIn('full_name[0]', str(consumer))
        self.assertNotIn('One', str(consumer['input']))
        self.assertEqual(consumer['input'][-1]['content'], task)
        self.assertIn('full_name[0]', str(reviewer))
        self.assertIn('expected AB; got A', outputs(reviewer)['call_2']['output'])
        self.assertEqual(sum(e['kind'] == 'consumer' for e in events), 1)
        self.assertEqual((result['calls'], result['input'], result['output']), (4, 76, 28))
        self.assertTrue(result['verified'])
        self.assertTrue(self.ws.check('from labels import initials\nassert initials("This Is It")=="TII"')['ok'])

    def test_unexecuted_independent_example_is_bounded_data_until_a_check_runs(self):
        task = 'Return the absolute distance between two coordinates.'
        note = 'distance(2, 5) should be 3.'
        draft = 'def distance(a, b): return a - b'
        first = 'from pathlen import distance\nassert distance(8, 2) == 6'
        client = Script([edit(1, 'pathlen.py', draft, check=first)], note + 'Z' * 5000,
                        [edit(3, 'pathlen.py', 'abs(a - b)', 'a - b',
                              check='from pathlen import distance\nassert distance(2, 5) == 3')], 'Fixed')
        events = []
        result = solve(self.ws, task, execute=True, client=client, emit=events.append, limit=6)
        reviewer = client.requests[2]
        self.assertNotIn(note, reviewer['instructions'])
        self.assertEqual(reviewer['input'][-1]['content'], task)
        snapshot = json.loads(reviewer['input'][0]['content'].split('\n', 1)[1])
        hint = snapshot.get('unexecuted_suggestion', '')
        self.assertIn(note, hint)
        self.assertLessEqual(len(hint), 600)
        self.assertNotIn(note, str(snapshot['passing_assertions']))
        self.assertNotIn(note, str(client.requests[-1]))
        self.assertNotIn(note, str(events))
        self.assertNotIn('observe', [e['kind'] for e in events])
        self.assertIn('probe_skipped', [e['kind'] for e in events])
        self.assertEqual((result['calls'], result['checks']['passed'], result['verified']), (4, 2, True))
        self.assertTrue(self.ws.check('from pathlen import distance\nassert distance(1, 7) == 6')['ok'])

    def test_skipped_or_disallowed_call_is_never_relayed_as_a_suggestion(self):
        for turn in ('SKIP', 'skip', [edit(2, 'tax.py', 'clobbered')], [call(2, 'check', code='assert True')]):
            with self.subTest(turn=turn):
                client = Script([edit(1, 'tax.py', 'def tax(x): return 1')], turn, 'Skipped', 'Unchecked')
                events = []
                result = solve(Workspace(self.root), 'Add tax.', execute=True, client=client, emit=events.append, limit=6)
                self.assertNotIn('unexecuted_suggestion', str(client.requests[2]))
                self.assertNotIn('clobbered', str(client.requests[2]))
                self.assertEqual([e['kind'] for e in events].count('probe_skipped'), 1)
                self.assertEqual(result['verification'], 'not_run')

    def test_consumer_guess_is_not_a_test_or_an_edit(self):
        draft = 'def floor_price(amount):\n    return int(amount)\n'
        for turn in ([call(2, 'observe', code='assert False, "a speculative alternative"')],
                     [call(2, 'check', code='assert False')],
                     [edit(2, 'prices.py', 'unwanted')], 'SKIP'):
            with self.subTest(turn=turn):
                client = Script([edit(1, 'prices.py', draft, check='from prices import floor_price\nassert floor_price(1.8)==1')],
                                turn, 'Kept')
                workspace = Workspace(self.root)
                result = solve(workspace, 'Add prices.floor_price', execute=True, client=client, limit=6)
                self.assertEqual((result['answer'], result['verification']), ('Kept', 'passed'))
                self.assertEqual(workspace.read('prices.py'), draft)
                self.assertNotIn('unwanted', str(client.requests[-1]))

    def test_two_singleton_assertions_do_not_settle_a_bulk_contract(self):
        for task in ('Replace every dash in labels.clean(text).',
                     'В labels.clean(text) замени все дефисы на пробелы.'):
            with self.subTest(task=task):
                workspace = Workspace(self.root)
                draft = 'def clean(text): return text.replace("-", " ", 1)'
                checks = 'from labels import clean\nassert clean("a-b")=="a b"\nassert clean("-c")==" c"'
                client = Script([edit(1, 'labels.py', draft, check=checks)],
                                [call(2, 'observe', code='from labels import clean\nprint(clean("a-b-c"))')],
                                [edit(3, 'labels.py', ')', ', 1)', check='from labels import clean\nassert clean("a-b-c")=="a b c"')],
                                'Done')
                answer = solve(workspace, task, client=client, execute=True, limit=6)
                self.assertEqual([t['name'] for t in client.requests[1]['tools']], ['observe'])
                self.assertNotIn('replace(', str(client.requests[1]))
                self.assertIn('a b-c', outputs(client.requests[2])['call_2']['output'])
                self.assertEqual(answer['calls'], 4)
                self.assertTrue(answer['verified'])
                self.assertTrue(workspace.check('from labels import clean\nassert clean("---") == "   "')['ok'])

    def test_consumer_never_certifies_an_unchecked_api_or_consumes_last_repair_turn(self):
        draft = 'def amount():\n    return 4\n'
        for limit, seconds, execute, calls in [(5, 240, True, 2), (6, 45, True, 2),
                                               (6, 240, False, 2), (6, 240, True, 3)]:
            with self.subTest(limit=limit, seconds=seconds, execute=execute):
                extra = [[call(2, 'observe', code='from prices import amount\nprint(amount())')]] if calls == 3 else []
                client = Script([edit(1, 'prices.py', draft)], *extra, 'Unchecked', 'Still unchecked')
                result = solve(Workspace(self.root), 'Add prices.amount', execute=execute, client=client,
                               limit=limit, seconds=seconds)
                self.assertEqual(result['verification'], 'not_run' if execute else 'disabled')
                self.assertEqual(result['calls'], calls + int(execute))

    def test_challenge_reserves_repair_time_and_requires_execution(self):
        for seconds, execute in [(32, True), (240, False)]:
            with self.subTest(seconds=seconds, execute=execute):
                client = Script([edit(1, 'draft.py', '# draft\n' * 160, **({'check': 'import draft'} if execute else {}))], 'Done')
                result = solve(Workspace(self.root), 'Prepare a draft', client=client,
                               execute=execute, seconds=seconds)
                self.assertEqual(result['calls'], 2)
                self.assertEqual(result['verification'], 'passed' if execute else 'disabled')

    def test_malformed_probe_is_repairable_but_project_syntax_error_stays_red(self):
        malformed = 'assert 2 == 2:'
        client = Script([call(1, 'check', code=malformed)],
                        [call(2, 'check', code='from calc import increment\nassert increment(2) == 1')], 'OK')
        result = solve(self.ws, 'Check', execute=True, client=client)
        self.assertFalse(outputs(client.requests[1])['call_1']['ok'])
        self.assertTrue(result['verified'])
        self.ws.write('broken.py', malformed)
        client = Script([call(1, 'check', code='import broken')], [call(2, 'check', code='pass')], 'No')
        self.assertEqual(solve(self.ws, 'Check', execute=True, client=client)['verification'], 'failed')

    def test_previous_passing_check_exposes_regression_after_edit(self):
        client = Script([edit(1, 'calc.py', 'x + 1', 'x - 1',
                              check='from calc import increment\nassert increment(0) == 1')],
                        [edit(2, 'calc.py', 'abs(x) + 1 if x else 2', 'x + 1',
                              check='from calc import increment\nassert increment(4) == 5')], 'Needs repair')
        result = solve(self.ws, 'Increment by one', execute=True, client=client, limit=3)
        self.assertEqual(result['verification'], 'failed')
        self.assertIn('assert increment(0) == 1', str(outputs(client.requests[2])['call_2']['check']))

    def test_invalid_arguments_and_missing_files_are_recoverable(self):
        broken = call(2, "edit")
        broken["arguments"] = "{"
        client = Script([call(1, "read", path="missing.py"), broken,
                         call(3, "read", path=["wrong"])],
                        [call(4, "read", path="calc.py")], "Found")
        result = solve(self.ws, "Inspect", client=client)
        replies = outputs(client.requests[1])
        self.assertEqual(len(replies), 3)
        self.assertTrue(all(not item["ok"] and item["error"] for item in replies.values()))
        self.assertNotIn(str(self.root), str(replies))
        self.assertTrue(outputs(client.requests[2])["call_4"]["ok"])
        self.assertEqual(result["calls"], 3)

    def test_malformed_response_is_a_protocol_error_before_any_writes(self):
        for bad in [None, {"type": "message", "content": [{"type": "output_text"}]},
                    {"type": "function_call", "name": "read", "arguments": "{}"}]:
            with self.subTest(bad=bad):
                with self.assertRaises(Failure) as err:
                    solve(self.ws, "Fix", client=Script([edit(1, "calc.py", "bad"), bad]))
                self.assertEqual(err.exception.kind, "protocol")
                self.assertEqual(self.ws.changes(), [])

    def test_large_files_are_not_preloaded_and_read_pages_continue_exactly(self):
        text = "a" * 48000 + "end-of-module"
        (self.root / "large.txt").write_text(text, encoding="utf-8")

        def next_page(body):
            first = outputs(body)["call_1"]
            return [call(2, "read", path="large.txt", offset=first["next_offset"])]

        client = Script([call(1, "read", path="large.txt")], next_page, "Read")
        solve(self.ws, "Inspect the large file", client=client)
        self.assertNotIn("end-of-module", json.dumps(client.requests[0]))
        pages = outputs(client.requests[2])
        for number, start in [(1, 0), (2, pages["call_1"]["next_offset"])]:
            page = pages[f"call_{number}"]
            self.assertGreater(len(page["text"]), 0)
            self.assertEqual(page["text"], text[start:page["next_offset"]])

    def test_cancellation_on_return_stops_tool_execution(self):
        cancel = threading.Event()

        def cancel_during_response(body):
            cancel.set()
            return [edit(1, "calc.py", "clobbered")]

        with self.assertRaises(Failure) as error:
            solve(self.ws, "Fix", client=Script(cancel_during_response), cancel=cancel)
        self.assertEqual(error.exception.kind, "cancelled")
        self.assertEqual(self.ws.changes(), [])

    def test_deadline_is_shared_and_late_tools_do_not_run(self):
        now = 7.0

        def take_time(body):
            nonlocal now
            now += 2
            return [call(1, "files")]

        def too_late(body):
            nonlocal now
            now += 4
            return [edit(2, "calc.py", "too late")]

        client = Script(take_time, too_late)
        with patch("rivet.agent.monotonic", side_effect=lambda: now), self.assertRaises(Failure) as err:
            solve(self.ws, "Fix", client=client, seconds=5)
        self.assertEqual(err.exception.kind, "timeout")
        self.assertEqual(client.timeouts, [5, 3])
        self.assertEqual(self.ws.changes(), [])

    def test_call_cap_is_terminal_without_an_answer(self):
        client = Script([edit(1, "calc.py", "incomplete")])
        with self.assertRaises(Failure) as err:
            solve(self.ws, "Inspect", client=client, limit=1)
        self.assertEqual(err.exception.kind, "budget")
        self.assertEqual(len(client.requests), 1)
        self.assertEqual(self.ws.changes(), [])

    def test_context_eviction_keeps_the_task_and_matching_tool_results(self):
        (self.root / "notes.txt").write_text("word " * 5000, encoding="utf-8")
        client = Script(*([call(i, "read", path="notes.txt")] for i in range(1, 9)), "Read")
        solve(self.ws, "Find the word", client=client)
        final = client.requests[-1]
        calls = [i["call_id"] for i in final["input"] if i.get("type") == "function_call"]
        self.assertEqual(calls, list(outputs(final)))
        self.assertIn("call_8", calls)
        self.assertNotIn("call_1", calls)
        self.assertIn({"role": "user", "content": "Find the word"}, final["input"])


class SuiteTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / 'calc.py').write_bytes(b'def increment(x): return x - 1\n')
        self.test_path = self.root / 'test_calc.py'
        self.test_path.write_bytes(b'import unittest\nfrom calc import increment\n'
                                   b'class TestCalc(unittest.TestCase):\n'
                                   b'    def test_increment(self): self.assertEqual(increment(4), 5)\n'
                                   b'    def test_zero(self): self.assertTrue(True)\n')
        self.ws = Workspace(self.root)
        self.events = []

    def solve(self, client, **kwargs):
        return solve(self.ws, 'Fix increment', client=client, execute=True, suite=True,
                     emit=self.events.append, **kwargs)

    def test_suite_is_opt_in_and_needs_explicit_execution(self):
        client = Script('Nothing executed')
        with patch.object(self.ws, 'check', side_effect=AssertionError('unexpected execution')):
            for execute, suite in ((False, True), (True, 'false'), (True, 1), (True, None)):
                with self.subTest(execute=execute, suite=suite), self.assertRaises(ValueError):
                    solve(self.ws, 'Inspect', client=client, execute=execute, suite=suite)
            self.assertFalse(client.requests)
            result = solve(self.ws, 'Inspect', client=client, execute=True)
        self.assertNotIn('suite', result)
        self.assertEqual(result['verification'], 'not_run')

    def test_suite_failure_reaches_first_turn_and_recovers_a_premature_final(self):
        client = Script([edit(1, 'calc.py', 'x + 2', 'x - 1')], 'Done',
                        [edit(2, 'calc.py', 'x + 1', 'x + 2')], 'Repaired')
        result = self.solve(client, limit=4)
        self.assertEqual((result['calls'], result['answer'], result['verification']), (4, 'Repaired', 'passed'))
        self.assertTrue(result['verified'])
        self.assertNotIn('checks', result)
        self.assertTrue(result['suite']['ok'])
        self.assertEqual(result['suite']['summary']['run'], 2)
        self.assertNotIn('location', result['suite'])
        for request, diagnostic in zip(client.requests, ('3 != 5', '6 != 5', '6 != 5')):
            self.assertIn(diagnostic, str(request['input']))
            self.assertNotIn(diagnostic, request['instructions'])
            self.assertIn('untrusted', str(request['input']))
            self.assertIn('test_calc.py', str(request['input']))
        self.assertNotIn('6 != 5', str(client.requests[-1]['input']))
        self.assertTrue(all(set(e) == {'kind', 'text'} for e in self.events))
        suite_events = [e for e in self.events if e['kind'].startswith('suite')]
        self.assertEqual([e['kind'] for e in suite_events],
                         ['suite', 'suite_failed', 'suite', 'suite_failed', 'suite', 'suite_passed'])
        for index, event in enumerate(suite_events):
            self.assertIn(str(index // 2), event['text'])
            if index % 2:
                self.assertIn('2', event['text'])
        self.assertIn('x + 1', self.ws.read('calc.py'))
        self.assertIn('x - 1', (self.root / 'calc.py').read_text(encoding='utf-8'))

    def test_suite_failure_survives_unrelated_passing_snippet_and_only_one_recovery(self):
        client = Script([call(1, 'check', code='assert True')], 'Done', 'Unresolved', 'Unnecessary')
        result = self.solve(client)
        self.assertEqual(result['calls'], 3)
        self.assertEqual(result['checks']['passed'], 1)
        self.assertFalse(result['verified'])
        self.assertEqual(result['verification'], 'failed')
        self.assertFalse(result['suite']['ok'])
        self.assertEqual(result['suite']['summary']['failures'], 1)
        self.assertEqual(result['suite']['location']['path'], 'test_calc.py')
        self.assertEqual(result['suite']['location']['line'], 4)
        self.assertIn('AssertionError: 3 != 5', result['suite']['output'])
        self.assertEqual(sum(e['kind'] == 'suite' for e in self.events), 1)

    def test_suite_evidence_uses_first_failure_even_when_runner_lists_later_error_first(self):
        self.test_path.write_bytes(self.test_path.read_bytes().replace(b'self.assertTrue(True)',
                                                                      b'raise ValueError("later")'))
        client = Script('Failed')
        result = self.solve(client, limit=1)
        report = result['suite']
        self.assertLess(report['output'].index('ValueError: later'), report['output'].index('AssertionError: 3 != 5'))
        data = json.loads(client.requests[0]['input'][-2]['content'].split('\n', 1)[1])
        self.assertEqual(data['summary'], report['summary'])
        self.assertEqual(data['location'], {'path': 'test_calc.py', 'line': 4})
        self.assertIn('AssertionError: 3 != 5', data['output'])
        self.assertNotIn('ValueError: later', data['output'])

    def test_first_suite_failure_and_later_error_share_one_helper_frame(self):
        self.test_path.write_bytes(b'import unittest\nclass Both(unittest.TestCase):\n'
                                   b'    def helper(self, ex): raise ex\n'
                                   b'    def test_a(self): self.helper(AssertionError("first failure"))\n'
                                   b'    def test_b(self): self.helper(RuntimeError("later error"))\n')
        client = Script('Failed')
        result = self.solve(client, limit=1)
        self.assertIn('later error', result['suite']['output'])
        self.assertEqual(result['suite']['location']['line'], 3)
        data = json.loads(client.requests[0]['input'][-2]['content'].split('\n', 1)[1])
        self.assertIn('test_a', data['output'])
        self.assertIn('AssertionError: first failure', data['output'])
        self.assertNotIn('later error', data['output'])

    def test_first_failing_subtest_survives_truncated_grouped_report_and_stdout(self):
        self.test_path.write_text(
            'import unittest\nclass Many(unittest.TestCase):\n'
            '    def test_many(self):\n'
            '        print("noise" * 5000)\n'
            '        with self.subTest(row=0): self.fail("первый сбой")\n'
            '        for i in range(1, 40):\n'
            '            with self.subTest(row=i): raise ValueError("later error")\n'
            '            with self.subTest(row=-i): self.fail("later failure")\n', encoding='utf-8')
        client = Script('Failed')
        report = self.solve(client, limit=1)['suite']
        self.assertEqual(set(report), {'ok', 'output', 'summary', 'location'})
        self.assertEqual((report['summary']['failures'], report['summary']['errors']), (40, 39))
        self.assertIn('diagnostics truncated', report['output'])
        self.assertNotIn('первый сбой', report['output'])
        self.assertNotIn('rivet-', report['output'])
        data = json.loads(client.requests[0]['input'][-2]['content'].split('\n', 1)[1])
        self.assertEqual(data['location'], {'path': 'test_calc.py', 'line': 5})
        self.assertIn('row=0', data['output'])
        self.assertIn('AssertionError: первый сбой', data['output'])
        self.assertNotIn('later error', data['output'])

    def test_passing_suite_never_certifies_failed_or_stale_snippets(self):
        repair = edit(2, 'calc.py', 'x + 1', 'x - 1')
        for status, tools in [('stale', [call(1, 'check', code='assert True'), repair]),
                              ('failed', [repair, call(3, 'check', code='assert False')])]:
            with self.subTest(status=status):
                self.ws = Workspace(self.root)
                result = self.solve(Script(tools, 'Report'), limit=2)
                self.assertTrue(result['suite']['ok'])
                self.assertEqual(result['verification'], status)
                self.assertEqual(result['checks'][status], 1)
                self.assertFalse(result['verified'])

    def test_suite_report_survives_review_reset_but_is_hidden_from_independent_author(self):
        self.test_path.write_bytes(self.test_path.read_bytes() + b'print("noise" * 6000)\n')
        client = Script([edit(1, 'calc.py', 'x + 2', 'x - 1'),
                         edit(2, 'api.py', 'from calc import increment', check='from api import increment\nassert increment(0)==2')],
                        'SKIP', 'Unresolved', 'Still unresolved')
        result = self.solve(client, limit=6)
        self.assertFalse(result['verified'])
        _, author, reviewer = client.requests[:3]
        self.assertEqual([tool['name'] for tool in author['tools']], ['check'])
        self.assertNotIn('3 != 5', str(author))
        self.assertNotIn('6 != 5', str(author))
        self.assertIn('6 != 5', str(reviewer['input']))
        self.assertNotIn('noise' * 500, str(reviewer['input']))
        self.assertIn('passing_assertions', str(reviewer['input']))
        self.assertEqual(sum(e['kind'] == 'suite' for e in self.events), 2)

    def test_partial_edit_runs_suite_once_for_batch_and_noops_do_not_repeat_it(self):
        partial = call(2, 'edit', edits=[{'path': 'calc.py', 'old': 'x - 1', 'new': 'x + 1'},
                                         {'path': 'calc.py', 'old': 'missing', 'new': 'no'}])
        client = Script([edit(1, 'notes.txt', 'help'), partial], [edit(3, 'notes.txt', 'help')], 'Report')
        result = self.solve(client, limit=3)
        self.assertFalse(outputs(client.requests[1])['call_2']['ok'])
        self.assertTrue(result['suite']['ok'])
        self.assertTrue(result['verified'])
        self.assertEqual(sum(e['kind'] == 'suite' for e in self.events), 2)

    def test_empty_or_unavailable_suite_has_no_invented_success_or_counts(self):
        self.test_path.unlink()
        result = self.solve(Script('None'), limit=1)
        self.assertFalse(result['verified'])
        self.assertFalse(result['suite']['ok'])
        self.assertNotIn('summary', result['suite'])
        self.assertIn('Тесты не найдены', result['suite']['output'])
        with patch.object(self.ws, 'check', side_effect=OSError(5, 'Copy failed', str(self.root))):
            client = Script('Unavailable')
            result = self.solve(client, limit=1)
        self.assertEqual(result['suite'], {'ok': False, 'output': 'Copy failed'})
        self.assertIn('Copy failed', str(client.requests[0]['input']))
        self.assertNotIn(str(self.root), str(result))

    def test_suite_uses_remaining_budget_and_honors_cancellation_or_expiry_on_return(self):
        for reason in ('cancelled', 'timeout'):
            with self.subTest(reason=reason):
                now = 0
                stop = threading.Event()
                timeouts = []

                def check(code, timeout=10, **kwargs):
                    nonlocal now
                    timeouts.append(timeout)
                    if len(timeouts) == 1:
                        now += 2
                    elif reason == 'cancelled':
                        stop.set()
                    else:
                        now += 4
                    return {'ok': False, 'output': '[timeout]'}

                self.ws = Workspace(self.root)
                client = Script([edit(1, 'calc.py', 'x + 1', 'x - 1')], 'Too late')
                with patch('rivet.agent.monotonic', lambda: now), patch.object(self.ws, 'check', check):
                    with self.assertRaises(Failure) as error:
                        self.solve(client, cancel=stop, seconds=5)
                self.assertEqual(error.exception.kind, reason)
                self.assertEqual(timeouts, [5, 3])
                self.assertEqual(client.timeouts, [3])

    def test_suite_recovery_respects_total_request_and_time_caps(self):
        client = Script(*([call(n, 'files')] for n in range(9)), 'Final', 'Too many')
        result = self.solve(client, limit=20, seconds=400)
        self.assertEqual((result['answer'], result['calls']), ('Final', 10))
        self.assertLessEqual(max(client.timeouts), 240)
        self.assertEqual(client.requests[-1]['tool_choice'], 'none')
        self.assertFalse(result['verified'])
        self.assertEqual(sum(e['kind'] == 'suite' for e in self.events), 1)

    def test_cancel_at_suite_start_prevents_execution_and_model_call(self):
        stop = threading.Event()
        client = Script('Too late')
        with patch.object(self.ws, 'check', side_effect=AssertionError('unexpected execution')):
            with self.assertRaises(Failure) as error:
                solve(self.ws, 'Check', client=client, execute=True, suite=True, cancel=stop,
                      emit=lambda e: stop.set() if e['kind'] == 'suite' else None)
        self.assertEqual(error.exception.kind, 'cancelled')
        self.assertEqual(client.requests, [])


if __name__ == "__main__":
    unittest.main()
