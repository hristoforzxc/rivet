"""Exercise the command line offline, with a real project and no provider."""

import io
import json
import re
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch


class TTY(io.StringIO):
    def isatty(self):
        return True


class Failure(Exception):
    kind = 'auth'
    reason = 'unauthorized'


FILE = 'пример.py'
BEFORE = 'a = 1\nb = 2\nc = 3\n'
AFTER = 'a = 1\nb = 20\nb += 1\nc = 3\n'


def checks():
    return {'passed': 4, 'failed': 2, 'regressions': 1, 'stale': 2, 'items': [
        {'code': 'assert f() == 42  # \x1b[2J', 'status': 'failed', 'regression': True,
         'output': 'Строка 3\r\nAssertionError: 41\x7f\x9b2J'},
        {'code': 'g()', 'status': 'failed', 'regression': False, 'output': 'ValueError: пусто'},
        {'code': 'old_a()', 'status': 'stale', 'regression': False, 'output': ''},
        {'code': 'old_b()', 'status': 'stale', 'regression': False, 'output': ''},
        {'code': 'ok_a()', 'status': 'passed', 'regression': False, 'output': ''},
        {'code': 'ok_b()', 'status': 'passed', 'regression': False, 'output': ''},
    ]}


def project_tests(ok):
    result = {'ok': ok, 'output': 'OK' if ok else 'AssertionError: 2 != 21\x1b[2J',
              'summary': dict(run=7, failures=0 if ok else 1, errors=0, skipped=1,
                              expected_failures=0, unexpected_successes=0)}
    if not ok:
        result['location'] = dict(path='tests/test_value.py', line=12, version='a' * 64)
    return result


class CliTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.file = self.root / FILE
        self.file.write_text(BEFORE, encoding='utf-8', newline='')
        self.turns = []
        self.launches = []

    def solve(self, workspace, task, *, execute, history, emit, **kwargs):
        current = workspace.read(FILE)
        self.turns.append((task, execute, list(history), current))
        emit({'kind': 'status', 'text': 'Промежуточное событие'})
        workspace.write(FILE, AFTER if current == BEFORE else current + '# ещё\n')
        return {'answer': 'Готово.', 'input': 13, 'output': 5, 'calls': 2, 'verified': execute}

    def checked(self, workspace, task, *, execute, history, emit):
        self.assertTrue(execute)
        self.turns.append((task, execute, list(history), workspace.read(FILE)))
        reply = {'answer': 'Готово.', 'input': 13, 'output': 5, 'calls': 2, 'verified': False}
        if task == 'Без проверок':
            return {**reply, 'verification': 'not_run'}
        if task == 'Исправь':
            workspace.write(FILE, AFTER)
        return {**reply, 'verification': 'failed', 'checks': checks()}

    def with_suite(self, workspace, task, *, execute, history, emit, suite):
        self.assertIs(execute, True)
        self.assertIs(suite, True)
        result = self.solve(workspace, task, execute=execute, history=history, emit=emit)
        emit({'kind': 'suite', 'text': 'Запуск тестов проекта'})
        if task == 'Без результата':
            return result
        if task == 'Провал':
            result.update(verified=False, verification='failed', checks=checks())
        if task == 'Устарело':
            result.update(verified=False, verification='stale')
        return {**result, 'suite': project_tests(task not in ('Провал', 'Только тесты'))}

    def invoke(self, *args, stdin='', tty=False, solve=None, bootstrap=False):
        stream = TTY if tty else io.StringIO
        source = stream(stdin) if isinstance(stdin, str) else stdin
        out, err = stream(), stream()

        def serve(root, port=0, launch=True):
            self.launches.append((root, port, launch))

        modules = {
            'rivet.agent': SimpleNamespace(solve=solve or self.solve),
            'rivet.provider': SimpleNamespace(MODEL='gpt-6.2-sol', EFFORT=None, Failure=Failure),
            'rivet.ide': SimpleNamespace(serve=serve),
        }
        if bootstrap:
            modules.update({'rivet.agent': None, 'rivet.workspace': None, 'rivet.provider': None})
        with patch.dict(sys.modules, modules), patch.multiple(sys, stdin=source, stdout=out, stderr=err):
            from rivet.cli import main
            code = main(['-C', str(self.root), *args])
        return code, out.getvalue(), err.getvalue()

    def test_help_and_ide_need_no_agent_or_stdin(self):
        code, out, err = self.invoke('--help', bootstrap=True)
        self.assertEqual((code, err), (0, ''))
        self.assertIn('--ide', out)
        self.assertIn('--check', out)
        self.assertIn('--suite', out)
        self.assertIn('/mode', out)
        self.assertIn('/trace', out)
        self.assertIn('/run путь.py', out)
        self.assertIn('/checks', out)
        self.assertRegex(out, '[а-я]')
        for flags in ((), ('--port', '4321', '--no-open')):
            self.assertEqual(self.invoke('--ide', *flags, bootstrap=True), (0, '', ''))
        self.assertEqual(self.launches, [(self.root, 0, True), (self.root, 4321, False)])

    def test_ide_rejects_invalid_ports_and_task_flags_before_launch(self):
        for flags in (('--port', '-1'), ('--port', '65536'), ('--apply',), ('--suite',), ('задача',)):
            with self.subTest(flags=flags):
                code, out, err = self.invoke('--ide', *flags, bootstrap=True)
                self.assertEqual((code, out), (2, ''))
                self.assertRegex(err, '[а-я]')
        self.assertEqual(self.launches, [])

    def test_bad_arguments_are_machine_readable_and_never_echo_private_values(self):
        for args in (('--ide', '--port', '65536'), ('--port', 'abc'), ('--no-open',),
                     ('--api-key=PRIVATE',), ('-C', str(self.file)), ('-C',), ('   ',), ()):
            with self.subTest(args=args):
                code, out, err = self.invoke('--json', *args, bootstrap=True)
                self.assertEqual((code, err), (2, ''))
                payload = json.loads(out)
                self.assertRegex(payload['error'], '[а-я]')
                self.assertEqual(payload['changes'], [])
                self.assertNotIn('PRIVATE', out)
        self.assertEqual(self.launches, [])

    def test_json_never_prompts_on_a_terminal(self):
        code, out, err = self.invoke('--json', tty=True, stdin='это не задача\n')
        self.assertEqual((code, err), (2, ''))
        self.assertTrue(json.loads(out)['error'])
        self.assertEqual(self.turns, [])

    def test_terminal_labels_requested_effort_and_preserves_known_zero_usage(self):
        def answer(workspace, task, **kwargs):
            return dict(answer='Ответ', calls=1, input=inputs, output=outputs, verified=False)

        for inputs, outputs, usage in ((None, 0, '↑ неизвестно  ↓ 0'), (7, None, '↑ 7  ↓ неизвестно'),
                                       (None, None, '↑ неизвестно  ↓ неизвестно')):
            with self.subTest(inputs=inputs, outputs=outputs):
                code, out, err = self.invoke('Задача', tty=True, solve=answer)
                self.assertEqual((code, err), (0, ''))
                self.assertIn(usage, out)
                self.assertIn('Hollow · gpt-6.2-sol · усилие: по умолчанию', out)

    def test_json_keeps_null_usage_and_trace_separate_from_requested_effort(self):
        def answer(workspace, task, *, emit, **kwargs):
            emit(dict(kind='read', text='main.py'))
            return dict(answer='Ответ', calls=1, input=None, output=0, verified=False)

        code, out, err = self.invoke('--json', 'Задача', solve=answer)
        self.assertEqual((code, err), (0, ''))
        result = json.loads(out)
        self.assertEqual((result['input'], result['output']), (None, 0))
        self.assertEqual(result['trace'][0]['text'], 'main.py')
        self.assertEqual((result['model'], result['requested_effort']), ('gpt-6.2-sol', None))

    def test_forbidden_suggests_client_compatibility_without_disclosing_details(self):
        def fail(*args, **kwargs):
            error = Failure('PRIVATE')
            error.reason = 'http_403'
            raise error

        code, out, err = self.invoke('--json', 'Задача', solve=fail)
        self.assertEqual((code, err), (1, ''))
        result = json.loads(out)
        self.assertEqual(result['kind'], 'auth')
        self.assertNotIn('PRIVATE', out)
        for part in ('Hollow', 'gpt-6.2-sol', '403', 'совместимость клиента'):
            self.assertIn(part, result['error'])

    def test_test_command_runs_existing_tests_against_draft_without_clobbering_checks(self):
        (self.root / 'tests').mkdir()
        (self.root / 'tests/test_example.py').write_text(
            'from пример import b\nimport unittest\nclass Example(unittest.TestCase):\n'
            '    def test_value(self): self.assertEqual(b, 21)\n', encoding='utf-8')
        code, out, err = self.invoke('--check', tty=True, solve=self.checked,
                                     stdin='/test\nИсправь\n/test\n/checks\n/d\n/test\n/q\n')
        self.assertEqual((code, err), (0, ''))
        self.assertEqual(out.count('AssertionError: 2 != 21'), 2)
        self.assertEqual(out.count('Ran 1 test'), 3)
        self.assertIn('Черновик', out.split('OK')[0])
        self.assertIn('Строка 3', out.split('OK')[1])
        self.assertEqual(len(self.turns), 1)
        self.assertEqual(self.file.read_text(encoding='utf-8'), BEFORE)

    def test_offline_test_exit_status_json_and_empty_discovery(self):
        for extra in ('--check', '--suite', '--apply', '--ide', 'текст'):
            self.assertEqual(self.invoke('--test', extra)[0], 2)
        code, out, err = self.invoke('--test', '--json')
        self.assertEqual((code, err), (1, ''))
        self.assertFalse(json.loads(out)['tests']['ok'])
        self.assertIn('test*.py', json.loads(out)['tests']['output'])
        test = self.root / 'test_root.py'
        test.write_bytes(b'import unittest\nclass Root(unittest.TestCase):\n    def test_value(self): pass\n')
        code, out, err = self.invoke('--test', '--json', tty=True)
        self.assertEqual((code, err), (0, ''))
        self.assertTrue(json.loads(out)['tests']['ok'])
        self.assertEqual(json.loads(out)['tests']['summary']['run'], 1)
        self.assertNotIn('location', json.loads(out)['tests'])
        test.write_bytes(test.read_bytes().replace(b'pass', b'self.fail("root failed")'))
        code, out, err = self.invoke('--test')
        self.assertEqual(code, 1)
        self.assertIn('AssertionError: root failed', out)
        self.assertIn('test_root.py:3', out)
        self.assertIn('провалов: 1', out)
        code, out, err = self.invoke('--test', '--json')
        self.assertEqual((code, err), (1, ''))
        report = json.loads(out)['tests']
        self.assertEqual(report['summary']['failures'], 1)
        self.assertEqual(report['location']['line'], 3)
        self.assertEqual(report['location']['path'], 'test_root.py')
        self.assertEqual(self.turns, [])

    def test_utf8_pipe_preview_preserves_multiline_and_returns_one_clean_object(self):
        text = 'Исправь:\n    print("мир")\n\nНе меняй стиль.'
        with io.TextIOWrapper(io.BytesIO((text + '\r\n').encode('utf-8-sig')), encoding='cp1251') as pipe:
            code, out, err = self.invoke('--json', '--check', stdin=pipe)
        self.assertEqual((code, err), (0, ''))
        self.assertEqual(self.turns, [(text, True, [], BEFORE)])
        self.assertEqual(len(out.splitlines()), 1)
        reply = json.loads(out)
        self.assertIsNone(reply['error'])
        self.assertTrue(reply['verified'])
        self.assertFalse(reply['applied'])
        self.assertEqual((reply['calls'], reply['input'], reply['output']), (2, 13, 5))
        self.assertEqual(reply['changes'][0]['after'], AFTER)
        self.assertIn('+b = 20', reply['changes'][0]['diff'])
        self.assertEqual(self.file.read_text(encoding='utf-8'), BEFORE)

    def test_windows_unicode_pipe_and_binary_input(self):
        text = 'Проверь разбор строк.'
        with io.TextIOWrapper(io.BytesIO(text.encode('utf-16')), encoding='cp1251') as pipe:
            code, _, err = self.invoke('--json', stdin=pipe)
        self.assertEqual((code, err), (0, ''))
        self.assertEqual(self.turns[0][0], text)
        code, out, _ = self.invoke('--json', stdin='x\x00y')
        self.assertEqual(code, 2)
        self.assertTrue(json.loads(out)['error'])
        self.assertEqual(len(self.turns), 1)

    def test_apply_keeps_the_review_even_when_workspace_clears_it(self):
        code, out, err = self.invoke('--apply', '--json', '--', '-задача', stdin='игнорировать')
        self.assertEqual((code, err), (0, ''))
        self.assertEqual(self.turns, [('-задача', False, [], BEFORE)])
        reply = json.loads(out)
        self.assertTrue(reply['applied'])
        self.assertEqual(reply['changes'][0]['before'], BEFORE)
        self.assertEqual(self.file.read_text(encoding='utf-8'), AFTER)

    def test_interrupt_reports_whether_the_draft_reached_disk(self):
        from rivet.workspace import Workspace

        apply = Workspace.apply
        for committed in (False, True):
            def interrupt(work):
                if committed:
                    apply(work)
                raise KeyboardInterrupt

            with self.subTest(committed=committed), patch.object(Workspace, 'apply', interrupt):
                code, out, err = self.invoke('--suite', '--apply', '--json', 'Исправь', solve=self.with_suite)
                result = json.loads(out)
                self.assertEqual((code, err, result['kind']), (130, '', 'cancelled'))
                self.assertEqual(self.file.read_bytes(), (AFTER if committed else BEFORE).encode())
                self.assertIs(result['applied'], committed)
                self.assertEqual(result['changes'][0]['after'], AFTER)
                if committed:
                    self.assertIn('записаны', result['error'])

    def test_late_interrupt_after_apply_keeps_undo_in_dialog(self):
        from rivet.workspace import Workspace

        apply = Workspace.apply

        def late_interrupt(work):
            apply(work)
            raise KeyboardInterrupt

        with patch.object(Workspace, 'apply', late_interrupt):
            code, out, err = self.invoke(tty=True, stdin='Исправь\n/apply\n/undo\n/q\n')
        self.assertEqual((code, err), (0, ''))
        self.assertEqual(self.file.read_bytes(), BEFORE.encode())
        self.assertIn('записаны', out)
        self.assertNotIn('Черновик отброшен', out)

    def test_deferred_interrupt_at_end_of_undo_consumes_the_undo_record(self):
        from _thread import interrupt_main
        from rivet.workspace import Workspace

        prune = Workspace._prune

        def finish_undo(work, created):
            prune(work, created)
            interrupt_main()

        with patch.object(Workspace, '_prune', finish_undo):
            code, out, err = self.invoke(tty=True, stdin='Исправь\n/apply\n/undo\n/undo\n/q\n')
        self.assertEqual((code, err), (0, ''))
        self.assertEqual(self.file.read_bytes(), BEFORE.encode())
        self.assertIn('Последняя запись отменена', out)
        self.assertIn('Пока нечего отменять', out)
        self.assertNotIn('Не удалось отменить запись', out)

    def test_interrupted_undo_that_rolls_back_remains_retryable(self):
        from rivet.workspace import Workspace

        publish = Workspace._publish
        interrupted = False

        def interrupt_undo(work, edit, journal):
            nonlocal interrupted
            publish(work, edit, journal)
            if edit.after == BEFORE and not interrupted:
                interrupted = True
                raise KeyboardInterrupt

        with patch.object(Workspace, '_publish', interrupt_undo):
            code, out, err = self.invoke(tty=True, stdin='Исправь\n/apply\n/undo\n/undo\n/q\n')
        self.assertEqual((code, err), (0, ''))
        self.assertTrue(interrupted)
        self.assertEqual(self.file.read_bytes(), BEFORE.encode())
        self.assertEqual(out.count('Последняя запись отменена'), 1)
        self.assertNotIn('Пока нечего отменять', out)

    def test_interrupted_publication_keeps_pending_draft_for_retry(self):
        from rivet.workspace import Workspace

        publish = Workspace._publish
        interrupted = False

        def interrupt_once(work, edit, journal):
            nonlocal interrupted
            publish(work, edit, journal)
            if not interrupted:
                interrupted = True
                raise KeyboardInterrupt

        with patch.object(Workspace, '_publish', interrupt_once):
            code, out, err = self.invoke(tty=True, stdin='Исправь\n/apply\n/apply\n/q\n')
        self.assertEqual((code, err), (0, ''))
        self.assertEqual(self.file.read_bytes(), AFTER.encode())
        self.assertEqual(out.count('Правки записаны'), 1)
        self.assertEqual(len(self.turns), 1)

    def test_suite_enables_execution_and_applies_verified_draft_without_rerunning(self):
        with patch('rivet.preview.run_tests', side_effect=AssertionError('second run')):
            code, out, err = self.invoke('--suite', '--json', '--apply', stdin='Исправь', solve=self.with_suite)
        self.assertEqual((code, err), (0, ''))
        result = json.loads(out)
        self.assertTrue(result['applied'])
        self.assertEqual(result['suite'], project_tests(True))
        self.assertEqual([event['kind'] for event in result['trace']], ['status', 'suite'])
        self.assertEqual(result['changes'][0]['after'], AFTER)
        self.assertEqual(self.file.read_text(encoding='utf-8'), AFTER)

    def test_suite_gate_keeps_review_on_failed_missing_or_stale_results(self):
        for task in ('Провал', 'Без результата', 'Устарело', 'Только тесты'):
            with self.subTest(task=task):
                code, out, err = self.invoke('--suite', '--check', '--apply', '--json', task,
                                             tty=True, solve=self.with_suite)
                self.assertEqual((code, err), (1, ''))
                result = json.loads(out)
                self.assertEqual(result['kind'], 'suite')
                self.assertIn('--apply', result['error'])
                self.assertFalse(result['applied'])
                self.assertEqual(result['changes'][0]['after'], AFTER)
                self.assertEqual(result['answer'], 'Готово.')
                self.assertEqual(self.file.read_text(encoding='utf-8'), BEFORE)
                if task == 'Провал':
                    self.assertEqual(result['suite'], project_tests(False))
                    self.assertEqual(result['checks'], checks())
                    self.assertNotRegex(out, r'[\x1b\x7f-\x9f]')

    def test_failed_suite_without_apply_reports_location_and_separates_internal_checks(self):
        for tty in (False, True):
            with self.subTest(tty=tty), patch('os.getenv', return_value='1'):
                code, out, err = self.invoke('--suite', 'Провал', tty=tty, solve=self.with_suite)
                self.assertEqual(code, 1)
                self.assertIn('unittest', err)
                for text in ('unittest', 'тестов: 7', 'провалов: 1', 'пропусков: 1', 'tests/test_value.py:12',
                             r'AssertionError: 2 != 21\x1b[2J', 'Проверки агента', 'ValueError: пусто', '+b = 20'):
                    self.assertIn(text, out)
                self.assertNotIn('\x1b', out + err)
                self.assertNotIn('Правки записаны', out)
                self.assertEqual(self.file.read_text(encoding='utf-8'), BEFORE)

    def test_suite_without_tests_fails_even_without_edits_and_shows_safe_diagnostics(self):
        def solve(workspace, task, *, execute, history, emit, suite):
            emit(dict(kind='suite', text='Запуск: Authorization: Bearer PRIVATE'))
            return dict(answer='Нет правок.', calls=1, input=2, output=3, verified=False,
                        suite=dict(ok=False, output='Не найдены test*.py\nAPI_KEY=PRIVATE\x1b[2J'))

        for args in ((), ('--json',)):
            with self.subTest(args=args), patch('os.getenv', return_value='1'):
                code, out, err = self.invoke('--suite', *args, 'Проверь', tty=True, solve=solve)
                self.assertEqual(code, 1)
                self.assertIn('Не найдены test*.py', out)
                self.assertNotRegex(out + err, 'PRIVATE|\x1b')
                if args:
                    result = json.loads(out)
                    self.assertEqual(result['changes'], [])
                    self.assertFalse(result['suite']['ok'])
                    self.assertEqual(result['trace'][0]['kind'], 'suite')

    def test_answer_and_probe_diagnostics_are_redacted_before_display_and_replay(self):
        def solve(workspace, task, **options):
            result = self.with_suite(workspace, task, **options)
            result['answer'] = 'Разбор: HOLLOW_API_KEY=FAKE_ANSWER\nИтог задачи'
            result['checks']['items'][0].update(code='assert f()\npassword = "FAKE_CODE"',
                                                output='AssertionError: Authorization: Bearer FAKE_PROBE')
            return result

        for args in (('Провал',), ('--json', 'Провал'), ()):
            with self.subTest(args=args):
                code, out, err = self.invoke('--suite', *args, solve=solve, tty=not args,
                                             stdin='Провал\n/checks\n/q\n')
                self.assertEqual(code, 1 if args else 0)
                self.assertNotIn('FAKE_', out + err)
                for text in ('Итог задачи', 'AssertionError: [скрыто]', 'assert f()', '+b = 20'):
                    self.assertIn(text, out)
                if '--json' in args:
                    self.assertEqual(json.loads(out)['changes'][0]['after'], AFTER)

    def test_manual_test_and_draft_retries_mask_the_same_output_as_suite(self):
        rerun = dict(ok=False, output='Ошибка запуска\nHOLLOW_API_KEY=FAKE_RERUN')

        def solve(workspace, task, **options):
            return {**self.with_suite(workspace, task, **options), 'suite': rerun}

        with patch('rivet.preview.run_tests', return_value=rerun):
            for args in (('--test',), ('--test', '--json'), ('--suite',)):
                with self.subTest(args=args):
                    dialog = '--suite' in args
                    code, out, err = self.invoke(*args, tty=dialog, solve=solve,
                                                 stdin='Провал\n/checks\n/test\n/q\n')
                    self.assertEqual(code, 0 if dialog else 1)
                    self.assertEqual(out.count('Ошибка запуска'), 3 if dialog else 1)
                    self.assertNotIn('FAKE_RERUN', out + err)
                    if '--json' in args:
                        self.assertIn('[скрыто]', json.loads(out)['tests']['output'])
        self.assertIn('FAKE_RERUN', rerun['output'])  # Do not mutate the runner's result.

    def test_color_sequences_cannot_split_secret_names_in_trace_or_suite(self):
        def solve(workspace, task, *, emit, **options):
            emit(dict(kind='suite', text='Шаг: \x1b[31mHOLLOW_API_KEY\x1b[0m=DUMMY_TRACE'))
            return dict(answer='Итог', calls=1, input=2, output=3, verified=False,
                        suite=dict(ok=False, output='Лог: \x1b[31mHOLLOW_API_KEY\x1b[0m=DUMMY_LOG\n'
                                                    'Детали: Auth\x9b32morization\x9b0m: DUMMY_HEADER'))

        for args in (('Проверь',), ('--json', 'Проверь'), ()):
            with self.subTest(args=args), patch('os.getenv', return_value='1'):
                code, out, err = self.invoke('--suite', *args, tty=True, solve=solve,
                                             stdin='Проверь\n/trace\n/checks\n/q\n')
                self.assertEqual(code, 1 if args else 0)
                self.assertNotRegex(out + err, 'DUMMY_|\x1b|\x9b')
                for text in ('Шаг', 'Лог', 'Детали'):
                    self.assertIn(text + ': [скрыто]', out)

    def test_trace_uses_local_elapsed_seconds_and_ignores_extra_fields(self):
        def solve(workspace, task, *, execute, history, emit):
            self.assertFalse(execute)
            clock.return_value = 100.25
            emit(dict(kind='read', text='Читаю файл', elapsed=999, error='PRIVATE'))
            clock.return_value = 102.5
            emit(dict(kind='review', text='Сверяю\x1b[2J', secret='PRIVATE'))
            clock.return_value = 104.75
            return dict(answer='Ответ', calls=1, input=1, output=1, verified=False, trace=['PRIVATE'], elapsed=999)

        with patch('rivet.cli.monotonic', return_value=100) as clock:
            code, out, err = self.invoke('--json', 'Объясни', tty=True, solve=solve)
        self.assertEqual((code, err), (0, ''))
        self.assertNotRegex(out, 'PRIVATE|\x1b')
        self.assertEqual(json.loads(out)['elapsed'], 4.75)
        self.assertEqual(json.loads(out).get('trace'), [
            dict(kind='read', text='Читаю файл', elapsed=0.25),
            dict(kind='review', text=r'Сверяю\x1b[2J', elapsed=2.5)])

    def test_unexpected_provider_code_is_not_exposed_and_preserves_trace(self):
        def fail(workspace, task, *, emit, **options):
            emit(dict(kind='status', text='Шаг 1', details='PRIVATE'))
            failure = Failure('PRIVATE')
            failure.kind = 'PRIVATE'
            raise failure

        code, out, err = self.invoke('--json', '--suite', 'Проверь', solve=fail)
        self.assertEqual((code, err), (1, ''))
        self.assertNotIn('PRIVATE', out)
        result = json.loads(out)
        self.assertTrue(result['error'])
        self.assertEqual(result['trace'][0]['text'], 'Шаг 1')

    def test_dialog_switches_execution_for_next_task_and_replays_only_latest_trace(self):
        modes = []

        def solve(workspace, task, *, execute, history, emit, **options):
            modes.append((execute, options))
            emit(dict(kind='read', text='Читаю ' + task))
            if options:
                return self.with_suite(workspace, task, execute=execute, history=history, emit=emit, **options)
            return self.solve(workspace, task, execute=execute, history=history, emit=emit)

        script = ('/mode\nПровал\n/mode check\n/trace\n/checks\n/d\nВторой\n/d\n/trace\n'
                  '/mode off\n/mode PRIVATE\nТретий\n/d\n/mode suite\nЧетвёртый\n/a\n/trace\n/clear\n/trace\n/q\n')
        with patch('os.getenv', return_value='1'):
            code, out, err = self.invoke('--suite', stdin=script, tty=True, solve=solve)
        self.assertEqual((code, err), (0, ''))
        self.assertEqual(modes, [(True, {'suite': True}), (True, {}), (False, {}), (True, {'suite': True})])
        self.assertIn('suite', out.split('Читаю Провал')[0])
        self.assertNotIn('PRIVATE', out)
        for task, times in [('Провал', 2), ('Второй', 2), ('Третий', 1), ('Четвёртый', 2)]:
            self.assertEqual(out.count('Читаю ' + task), times)
        self.assertRegex(out, r'\d+\.\d+ с[^\n]*Читаю Провал')
        self.assertEqual(out.count('tests/test_value.py:12'), 2)
        self.assertNotIn('Читаю', out.split('Новый диалог.')[-1])
        self.assertEqual(self.file.read_text(encoding='utf-8'), AFTER)

    def test_ctrl_c_reports_partial_trace_without_publishing_draft_and_dialog_recovers(self):
        def interrupted(workspace, task, *, emit, **options):
            if task == 'Ещё':
                return self.solve(workspace, task, emit=emit, **options)
            emit(dict(kind='status', text='Начало задачи'))
            workspace.write(FILE, 'PRIVATE')
            raise KeyboardInterrupt('PRIVATE')

        code, out, err = self.invoke('--json', '--apply', 'Задача', solve=interrupted)
        self.assertEqual((code, err), (130, ''))
        result = json.loads(out)
        self.assertEqual(result['kind'], 'cancelled')
        self.assertEqual(result['changes'], [])
        self.assertFalse(result['applied'])
        self.assertNotIn('PRIVATE', out)
        self.assertEqual([e['text'] for e in result.get('trace', [])], ['Начало задачи'])
        code, out, err = self.invoke(tty=True, solve=interrupted, stdin='Задача\n/trace\nЕщё\n/q\n')
        self.assertEqual((code, err), (0, ''))
        self.assertEqual(out.count('Начало задачи'), 2)
        self.assertNotIn('PRIVATE', out)
        self.assertEqual(self.turns, [('Ещё', False, [], BEFORE)])
        self.assertEqual(self.file.read_text(encoding='utf-8'), BEFORE)

    def test_interrupted_or_failed_task_never_replays_previous_passing_results(self):
        def solve(workspace, task, *, emit, **options):
            emit(dict(kind='status', text='Начало: ' + task))
            if task == 'Вторая':
                raise failure('PRIVATE')
            passing = dict(passed=1, failed=0, regressions=0, stale=0,
                           items=[dict(code='original_probe()', output='', status='passed', regression=False)])
            return dict(answer='Первая завершена', calls=1, input=1, output=1, verified=True,
                        checks=passing, suite=project_tests(True))

        for failure in (KeyboardInterrupt, Failure):
            with self.subTest(failure=failure):
                code, out, err = self.invoke('--suite', tty=True, solve=solve,
                                             stdin='Первая\n/checks\nВторая\n/trace\n/checks\n/q\n')
                self.assertEqual((code, err), (0, ''))
                self.assertEqual(out.count('Начало: Вторая'), 2)
                before, after = out.split('Начало: Вторая', 1)
                self.assertIn('тестов: 7', before)
                self.assertIn('original_probe()', before)
                self.assertNotRegex(after, r'тестов: 7|original_probe|PRIVATE')
                self.assertIn('Нет данных о проверках', after)

    def test_plain_pipe_has_raw_diff_and_no_terminal_noise(self):
        code, out, err = self.invoke(stdin='Исправь\n')
        self.assertEqual((code, err), (0, ''))
        self.assertIn('Готово.', out)
        self.assertIn('\n-b = 2\n+b = 20\n', out)
        self.assertNotIn('\x1b', out)
        self.assertNotIn('Промежуточное событие', out)

    def test_json_round_trips_checks_without_raw_terminal_controls(self):
        code, out, err = self.invoke('--json', '--check', 'Объясни', tty=True, solve=self.checked)
        self.assertEqual((code, err), (0, ''))
        self.assertEqual(json.loads(out)['checks'], checks())
        self.assertNotRegex(out, r'[\x1b\x7f-\x9f]')
        self.assertEqual(len(out.splitlines()), 1)

    def test_failed_check_reaches_json_tty_and_dialog_from_real_solve(self):
        from rivet.agent import solve

        snippet = 'assert 41 == 42, "ожидалось 42"'
        diagnostic = 'AssertionError: ожидалось 42'
        call = {'type': 'function_call', 'call_id': 'check_1', 'name': 'check',
                'arguments': json.dumps({'code': snippet}), 'status': 'completed'}
        answer = {'type': 'message', 'role': 'assistant', 'status': 'completed',
                  'content': [{'type': 'output_text', 'text': 'Готово.'}]}
        for args in (('--json', 'Проверь'), ('Проверь',), ()):
            # The real check captures the exact workspace versions alongside its failure.
            with self.subTest(args=args), patch('rivet.agent.Client', autospec=True, spec_set=True) as client:
                client.return_value.respond.side_effect = [
                    {'status': 'completed', 'output': [item]} for item in (call, answer)]
                code, out, err = self.invoke('--check', *args, tty=True, solve=solve,
                                             stdin='Проверь\n/checks\n/q\n')
                self.assertEqual((code, err), (0, ''))
                if '--json' in args:
                    report = json.loads(out)
                    self.assertEqual(report['verification'], 'failed')
                    output = report['checks']['items'][0]['output']
                    self.assertEqual(output.strip().splitlines()[-1], diagnostic)
                    self.assertEqual(report['checks'], {
                        'passed': 0, 'failed': 1, 'stale': 0, 'regressions': 0,
                        'items': [{'status': 'failed', 'regression': False, 'code': snippet, 'output': output}]})
                else:
                    self.assertIn(snippet, out)
                    self.assertEqual(out.count(diagnostic), 1)

    def test_one_shot_shows_failed_diagnostics_on_tty_even_when_applying_but_not_in_pipe(self):
        self.assertEqual(self.invoke('--check', stdin='Объясни', solve=self.checked), (0, 'Готово.\n', ''))
        code, out, err = self.invoke('--check', '--apply', 'Исправь', tty=True, solve=self.checked)
        self.assertEqual((code, err), (0, ''))
        self.assertEqual(self.file.read_text(encoding='utf-8'), AFTER)
        for text in ('пройдено: 4', 'ошибок: 2', 'регрессий: 1', 'устарело: 2', 'Регрессия',
                     r'assert f() == 42  # \x1b[2J', r'AssertionError: 41\x7f\x9b2J', 'ValueError: пусто'):
            self.assertIn(text, out)
        self.assertNotRegex(out, r'\x1b\[2J|[\x7f-\x9f]|/checks|old_a\(\)|ok_a\(\)')

    def test_regression_origins_in_one_shot_and_saved_checks(self):
        def solve(*args, **kwargs):
            result = self.checked(*args, **kwargs)
            failure = dict(status='failed', regression=True, output='AssertionError')
            result['checks'] = dict(passed=0, failed=3, regressions=3, stale=0, items=[
                dict(failure, code='original()', passed_before_edits=True),
                dict(failure, code='draft()', passed_before_edits=False),
                dict(failure, code='legacy()'),
            ])
            return result

        for args in (('Проверь',), ()):
            with self.subTest(args=args):
                code, out, err = self.invoke('--check', *args, tty=True, solve=solve, stdin='Проверь\n/checks\n/q\n')
                self.assertEqual((code, err), (0, ''))
                plain = re.sub(r'\x1b\[[0-9;]*m', '', out)
                self.assertIn('Регрессия: проверка проходила до правок\n        original()', plain)
                self.assertIn('Регрессия: проверка проходила только в более раннем черновике\n        draft()', plain)
                self.assertIn('Регрессия\n        legacy()', plain)

    def test_checks_show_saved_previews_during_review_after_discard_and_after_apply(self):
        def solve(workspace, task, *, execute, history, emit):
            reply = self.checked(workspace, task, execute=execute, history=history, emit=emit)
            for item in reply['checks']['items'][2:]:
                item['output'] = 'НЕ ПОКАЗЫВАТЬ'
            return reply

        script = 'Исправь\n/checks\n/d\n/checks\nИсправь\n/a\n/checks\n/clear\n/checks\n/q\n'
        with patch('rivet.workspace.Workspace.check', side_effect=AssertionError('rerun')):
            code, out, err = self.invoke('--check', stdin=script, tty=True, solve=solve)
        self.assertEqual((code, err), (0, ''))
        self.assertEqual([turn[0] for turn in self.turns], ['Исправь', 'Исправь'])
        self.assertEqual(self.file.read_text(encoding='utf-8'), AFTER)
        self.assertIn('/checks', out)
        for text in ('Показано 6 из 8', r'assert f() == 42  # \x1b[2J', r'AssertionError: 41\x7f\x9b2J',
                     'ValueError: пусто', 'old_a()', 'ok_b()'):
            self.assertEqual(out.count(text), 3, text)
        self.assertNotRegex(out, r'\x1b\[2J|[\x7f-\x9f]|НЕ ПОКАЗЫВАТЬ')
        self.assertIn('Нет данных о проверках', out.split('Новый диалог.')[-1])

    def test_checks_follow_the_last_answer_even_without_edits_or_checks(self):
        script = 'Объясни\n/checks\nБез проверок\n/checks\n/q\n'
        code, out, err = self.invoke('--check', stdin=script, tty=True, solve=self.checked)
        self.assertEqual((code, err), (0, ''))
        self.assertEqual(out.count('ValueError: пусто'), 1)
        latest = out.split('Готово.')[-1]
        self.assertIn('Нет данных о проверках', latest)
        self.assertNotIn('/checks', latest)

    def test_terminal_colors_are_distinct_optional_and_not_supplied_by_the_model(self):
        def colored(*args, **kwargs):
            return {**self.solve(*args, **kwargs), 'answer': '\x1b[2JГотово.'}

        with patch('os.getenv', return_value=None):
            code, out, err = self.invoke('Исправь', tty=True, solve=colored)
        self.assertEqual((code, err), (0, ''))
        self.assertNotIn('\x1b[2J', out)
        shades = re.findall(r'\x1b\[([0-9;]+)m[-+]b = ', out)
        self.assertEqual(len(set(shades)), 2)
        with patch('os.getenv', return_value='1'):
            _, plain, _ = self.invoke('Исправь', tty=True, solve=colored)
        self.assertNotIn('\x1b', plain)
        self.assertIn('+b = 20', plain)

    def test_failed_turn_does_not_publish_or_apply_partial_changes(self):
        def fail(workspace, *args, **kwargs):
            workspace.write(FILE, 'незавершённая правка')
            raise Failure('PRIVATE')

        code, out, err = self.invoke('--apply', '--json', 'Задача', solve=fail)
        self.assertEqual((code, err), (1, ''))
        self.assertNotIn('PRIVATE', out)
        self.assertTrue(json.loads(out)['error'])
        self.assertEqual(json.loads(out)['changes'], [])
        self.assertEqual(self.file.read_text(encoding='utf-8'), BEFORE)

    def test_concurrent_edit_is_kept_and_failed_apply_is_not_reported_as_success(self):
        def edit(*args, **kwargs):
            result = self.solve(*args, **kwargs)
            self.file.write_text('b = 99\n', encoding='utf-8')
            return result

        code, out, err = self.invoke('--json', '--apply', 'Исправь', solve=edit)
        reply = json.loads(out)
        self.assertEqual((code, err), (1, ''))
        self.assertFalse(reply['applied'])
        self.assertTrue(reply['error'])
        self.assertEqual(self.file.read_text(encoding='utf-8'), 'b = 99\n')

    def test_dialog_multiline_review_lock_history_discard_and_undo(self):
        script = ('/multi\nЗадача:\n    pass\n\nещё строка\n/send\n'
                  'не отправляй до применения\n/apply\nПроверь\n/discard\n'
                  '/undo\n/history\n/1\n/exit\n')
        code, out, err = self.invoke('--check', stdin=script, tty=True)
        first = 'Задача:\n    pass\n\nещё строка'
        self.assertEqual(code, 0, err)
        self.assertEqual([turn[0] for turn in self.turns], [first, 'Проверь', first])
        self.assertEqual([turn[3] for turn in self.turns], [BEFORE, AFTER, BEFORE])
        self.assertTrue(self.turns[0][1])
        self.assertEqual(self.turns[1][2], [{'role': 'user', 'content': first},
                                          {'role': 'assistant', 'content': 'Готово.'}])
        self.assertEqual(self.file.read_text(encoding='utf-8'), BEFORE)
        plain = re.sub(r'\x1b\[[0-9;]*m', '', out)
        self.assertRegex(plain, r'3\s+4\s+│\s+c = 3')
        self.assertIn(FILE, plain)

    def test_interrupted_multiline_eof_never_runs_an_incomplete_task(self):
        code, _, err = self.invoke(tty=True, stdin='/multi\nпока не отправлять\n')
        self.assertEqual(code, 0, err)
        self.assertEqual(self.turns, [])

    def test_run_previews_only_python_change_without_check_or_apply(self):
        def draft(workspace, *args, **kwargs):
            result = self.solve(workspace, *args, **kwargs)
            workspace.write('number.txt', '41')
            workspace.write(FILE, 'from pathlib import Path\n'
                            'print("Ответ:", int(Path("number.txt").read_text()) + 1, "\\x1b[2J")\n')
            return result

        code, out, err = self.invoke(tty=True, solve=draft, stdin='/help\nЗадача\n/run\n/diff\n/q\n')
        self.assertEqual((code, err), (0, ''))
        self.assertEqual(self.turns, [('Задача', False, [], BEFORE)])
        self.assertIn('/run путь.py', out)
        self.assertRegex(out, r'Черновик.*пример\.py')
        self.assertIn(r'Ответ: 42 \x1b[2J', out)
        self.assertNotIn('\x1b[2J', out)
        self.assertNotIn('Проверки пройдены', out)
        self.assertEqual(out.count('+from pathlib import Path'), 2)
        self.assertEqual(self.file.read_text(encoding='utf-8'), BEFORE)
        self.assertFalse((self.root / 'number.txt').exists())

    def test_run_lists_ambiguous_choices_and_keeps_failed_new_file_for_review(self):
        path = 'Мои скрипты/Пуск & тест.py'

        def draft(workspace, *args, **kwargs):
            result = self.solve(workspace, *args, **kwargs)
            workspace.write(path, 'print("Код:", 6 * 7)\nraise SystemExit(1)\n')
            workspace.write('note.txt', 'текст')
            return result

        script = f'Задача\n/run\n/run {path}\nне отправлять\n/diff\n/d\n/q\n'
        code, out, err = self.invoke(tty=True, solve=draft, stdin=script)
        self.assertEqual((code, err), (0, ''))
        self.assertEqual(out.count('/run ' + FILE), 1)
        self.assertEqual(out.count('/run ' + path), 1)
        self.assertNotIn('/run note.txt', out)
        self.assertEqual(out.count('Код: 42'), 1)
        self.assertRegex(out, r'Черновик.*Пуск & тест\.py.*ошибка')
        self.assertEqual(len(self.turns), 1)
        self.assertEqual(out.count('+raise SystemExit(1)'), 2)
        self.assertEqual(self.file.read_text(encoding='utf-8'), BEFORE)
        self.assertFalse((self.root / path).exists())

    def test_run_preserves_leading_space_in_listed_filename(self):
        def draft(workspace, *args, **kwargs):
            result = self.solve(workspace, *args, **kwargs)
            workspace.write(FILE, 'print("Код:", 1)\n')
            workspace.write(' ' + FILE, 'print("Код:", 2)\n')
            return result

        command = '/run  ' + FILE
        code, out, err = self.invoke(tty=True, solve=draft, stdin=f'Задача\n/run\n{command}\n/q\n')
        self.assertEqual((code, err), (0, ''))
        self.assertIn(command, out)
        self.assertNotIn('Код: 1', out)
        self.assertIn('Код: 2', out)

    def test_run_rejects_non_draft_paths_and_retains_draft_on_runner_error(self):
        (self.root / 'other.py').write_text('pass', encoding='utf-8')
        attempts = []

        def draft(workspace, *args, **kwargs):
            result = self.solve(workspace, *args, **kwargs)
            workspace.write('note.txt', 'текст')
            return result

        def preview(workspace, path):
            attempts.append((path, workspace.read(FILE)))
            raise ValueError('PRIVATE')

        script = (f'/run {FILE}\nЗадача\n/run other.py\n/run note.txt\n/run ./{FILE}\n'
                  f'/run {FILE.upper()}\n/run {FILE}\n/run\n/d\n/run\n/q\n')
        with patch.dict(sys.modules, {'rivet.preview': SimpleNamespace(run_python=preview)}):
            code, out, err = self.invoke(tty=True, solve=draft, stdin=script)
        self.assertEqual((code, err), (0, ''))
        self.assertEqual(attempts, [(FILE, AFTER), (FILE, AFTER)])
        self.assertNotIn('PRIVATE', out)
        self.assertEqual(self.file.read_text(encoding='utf-8'), BEFORE)
