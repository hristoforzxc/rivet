"""Opt-in browser walkthrough of the Orbit example, always in a temporary copy."""

import argparse
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic
from unittest.mock import patch

from playwright.sync_api import expect, sync_playwright
from rivet.ide import STATIC, make_server
from rivet.provider import Failure


def check_task_view(page, output):
    """A task can start on a fresh project without going through the editor."""
    expect(page.locator('#prompt')).to_be_visible(timeout=3000)
    expect(page.locator('#editor')).to_be_hidden()
    expect(page.locator('#files')).to_be_hidden()
    expect(page.locator('#run')).to_be_hidden()
    expect(page.locator('#mode')).to_have_value('off')
    expect(page.locator('#send')).to_be_disabled()
    expect(page.locator('#model-name')).to_have_text('Hollow · gpt-6.2-sol · усилие: по умолчанию')
    expect(page.locator('#model')).to_have_attribute('aria-label', re.compile('усилие: по умолчанию · Подключение настроено'))
    expect(page.locator('#budget')).to_have_text('До 10 запросов · 4 мин')
    page.locator('#inspect').click()
    expect(page.locator('#prompt')).to_be_focused()
    expect(page.locator('#prompt')).to_have_value(re.compile('проект'))
    page.locator('#prompt').fill('')
    page.evaluate('document.fonts.ready')
    for width, height in ((320, 640), (390, 844), (800, 600), (1600, 1000)):
        page.set_viewport_size(dict(width=width, height=height))
        for selector in ('html', '.topbar', '#agent', '#composer', '.send-row', 'footer', '#model'):
            assert page.locator(selector).evaluate('el => el.scrollWidth <= el.clientWidth + 1'), (selector, width)
        for name in ('#mode', '#prompt', '#send', '#model-name'):
            expect(page.locator(name)).to_be_in_viewport(ratio=.95)
        if width in (390, 1600):
            page.screenshot(path=output / f'task-{width}.png', animations='disabled')
    page.locator('#view-code').click()
    expect(page.locator('#editor')).to_be_visible()
    expect(page.locator('#agent')).to_be_hidden()


def check_task_interruption(server, page):
    """Return to the composer during the first editor read, then cancel a reload."""
    tab = page.context.new_page()
    try:
        prompt = tab.locator('#prompt')
        with patch('rivet.ide.is_ready', return_value=False):
            tab.goto(f'{server.origin}/#{server.token}')
            expect(tab.locator('#model')).to_have_attribute('title', re.compile('Подключение не настроено'))
            prompt.fill('Проверка подключения')
            expect(tab.locator('#composer-hint')).to_have_text('Настройте подключение к Hollow')
            expect(tab.locator('#send')).to_be_disabled()
            prompt.fill('')
        tab.reload()
        expect(tab.locator('#model')).to_have_attribute('title', re.compile('Подключение настроено'))
        expect(tab.locator('#mode')).to_be_enabled()
        # Hold only the parsed local response; the context's request policy still applies.
        tab.evaluate("""() => {
            const json = Response.prototype.json
            Response.prototype.json = async function () {
                const body = await json.call(this)
                if (new URL(this.url).pathname === '/api/read') {
                    Response.prototype.json = json
                    await new Promise(resolve => { window.releaseRead = resolve })
                }
                return body
            }
        }""")
        with tab.expect_response(f'{server.origin}/api/read') as read:
            tab.locator('#view-code').click()
        assert read.value.ok and read.value.request.post_data_json['path'] == 'main.py'
        tab.wait_for_function('typeof window.releaseRead === "function"', timeout=5000)
        expect(prompt).to_be_hidden()
        tab.keyboard.press('Control+i')
        expect(prompt).to_be_focused()
        # Let the read continuation run before checking that it left the task alone.
        tab.evaluate('() => { window.releaseRead(); return new Promise(requestAnimationFrame) }')
        expect(prompt).to_be_focused()
        expect(tab.locator('#context')).to_be_hidden()
        expect(tab.locator('#run')).to_be_disabled()
        expect(tab.locator('#notice.error')).to_be_hidden()

        draft = 'Неотправленный черновик задачи'
        tab.keyboard.insert_text(draft)
        expect(prompt).to_have_value(draft)
        with tab.expect_event('dialog', timeout=5000) as event:
            tab.evaluate('() => requestAnimationFrame(() => location.reload())')
        dialog = event.value
        dialog.dismiss()
        assert dialog.type == 'beforeunload'
        expect(prompt).to_have_value(draft)
        expect(tab.locator('#send')).to_be_enabled()
        return dict(late_read_ignored=True, beforeunload_cancelled=True, draft_preserved=True)
    finally:
        tab.close()


def check_task_context(server, page, project, conflicts, capture):
    """Exercise the actual composer, editor, and session API before the repair workflow."""
    prompt, editor = page.locator('#prompt'), page.locator('#editor .cm-content')
    chip = page.locator('#context')
    text = 'Объясни выделенную строку.\nНе меняй файлы.'
    selected = (project / 'main.py').read_text(encoding='utf-8').splitlines()[0]
    page.keyboard.press('Control+i')
    expect(prompt).to_be_focused()
    prompt.fill(text)
    page.keyboard.press('Control+e')
    expect(editor).to_be_focused()
    editor.press('Control+Home')
    editor.press('Shift+End')
    page.keyboard.press('Control+i')
    expect(prompt).to_be_focused()
    expect(prompt).to_have_value(text)
    expect(chip).to_have_text('main.py:1')
    expect(chip).to_have_attribute('aria-pressed', 'true')
    chip.press('Enter')
    expect(chip).to_have_attribute('aria-pressed', 'false')
    expect(prompt).to_be_focused()
    chip.click()
    expect(prompt).to_be_focused()
    page.set_viewport_size(dict(width=320, height=640))
    expect(chip).to_be_in_viewport()
    expect(page.locator('#send')).to_be_in_viewport()
    capture('selection')
    page.set_viewport_size(dict(width=1600, height=1000))
    path = project / 'main.py'
    original = path.read_bytes()
    seen = []

    def answer(workspace, task, **kwargs):
        seen.append(task)
        return dict(answer='Разобрал строку.', calls=1, input=None, output=3 if len(seen) == 1 else None,
                    verified=False, verification='disabled')

    def reject(tab):
        with tab.expect_response(f'{server.origin}/api/ask') as result:
            tab.locator('#prompt').press('Enter')
        assert result.value.status == 409
        conflicts.append(result.value)
        expect(tab.locator('#notice.error')).to_contain_text('Обновите проект')
        expect(tab.locator('#send')).to_be_enabled()
        expect(tab.locator('#prompt')).to_be_focused()

    stale = page.context.new_page()
    try:
        stale.goto(f'{server.origin}/#{server.token}')
        expect(stale.locator('#mode')).to_be_enabled()
        stale.locator('#prompt').fill('Неотправленный запрос')
        with patch('rivet.ide.solve', answer):
            try:
                path.write_bytes(original + b'\n# external edit\n')
                reject(page)
                expect(prompt).to_have_value(text)
                assert not seen
            finally:
                path.write_bytes(original)
            with page.expect_response(f'{server.origin}/api/state') as response:
                prompt.press('Enter')
            state = response.value.json()
            assert state['history'][0]['content'] == text and len(seen) == 1
            assert json.loads(seen[0].splitlines()[-1]) == {'active': 'main.py', 'selection': selected}
            expect(page.locator('.from-user .attached')).to_have_text('main.py:1')
            expect(page.locator('.cost')).to_contain_text('Токенов: неизвестно')
            expect(page.locator('.cost')).to_have_attribute('title', 'Вход: неизвестно. Выход: 3.')
            reject(stale)
            assert len(seen) == 1
            stale.locator('#refresh').click()
            expect(stale.locator('.from-agent')).to_have_count(1)
            expect(stale.locator('.cost')).to_contain_text('Токенов: неизвестно')
            expect(stale.locator('.cost')).to_have_attribute('title', 'Вход: неизвестно. Выход: 3.')
            expect(stale.locator('#prompt')).to_have_value('Неотправленный запрос')
            chip.click()
            prompt.fill('Теперь о проекте')
            with page.expect_response(f'{server.origin}/api/state') as response:
                prompt.press('Enter')
            assert len(response.value.json()['history']) == 4
            assert seen[1:] == ['Теперь о проекте']
            expect(page.locator('.cost').last).to_contain_text('Токенов: неизвестно')
            expect(page.locator('.cost').last).to_have_attribute('title', 'Вход: неизвестно. Выход: неизвестно.')
        expect(page.locator('#clear-chat')).to_be_enabled()
        page.locator('#clear-chat').click()
        page.get_by_role('button', name='Начать заново').click()
        expect(page.locator('#intro')).to_be_visible()
        expect(prompt).to_be_focused()
        return dict(selection='main.py:1', detached=True, draft_preserved=True, stale_source=409, stale_chat=409,
                    accepted=len(seen), focused=True)
    finally:
        stale.close()


def check_folder_prompt(server, page, project):
    """Cancelling a project switch must leave both the local prompt and server session intact."""
    prompt = page.locator('#prompt')
    text = 'Этот текст нужен в исходной папке'
    prompt.fill(text)
    other = project.with_name('another-project')
    other.mkdir()
    with patch('rivet.ide._choose_folder', side_effect=[other, project]) as picker:
        page.keyboard.press('Control+o')
        expect(page.locator('#dialog')).to_be_visible()
        page.keyboard.press('Escape')
        expect(page.locator('#folder')).to_be_enabled()
        expect(prompt).to_have_value(text)
        expect(prompt).to_be_focused()
        picker.assert_not_called()
        assert server.session.root == project.resolve()
        page.keyboard.press('Control+o')
        page.get_by_role('button', name='Перейти и удалить текст').click()
        expect(page.locator('#project')).to_have_text(other.name)
        expect(prompt).to_have_value('')
        expect(page.locator('#mode')).to_have_value('off')
        expect(page.locator('#context')).to_be_hidden()
        page.keyboard.press('Control+o')
        expect(page.locator('#project')).to_have_text(project.name)
        assert picker.call_count == 2 and server.session.root == project.resolve()
    return dict(cancelled_before_switch=True, confirmed=True, previous_context_cleared=True)


def check_suite_repair(server, page, project, capture):
    """Only supply Responses items. Real unittest discovery must trigger the second edit."""
    original = (project / 'orbit.py').read_bytes()
    path = project / 'test_repair.py'
    path.write_bytes(b'import unittest\nimport orbit\nclass Contract(unittest.TestCase):\n'
                     b'    def test_minutes(self): self.assertEqual(orbit.minutes(125), 2)\n')
    source = original.decode()
    seen = []

    def respond(body, timeout):
        reports = [item['content'] for item in body['input'] if item.get('content', '').startswith('Current project test suite')]
        assert len(reports) == 1
        report = json.loads(reports[0].split('\n', 1)[1])
        seen.append(report)
        if len(seen) < 3:
            assert not report['ok'] and 'test_minutes' in report['output']
            if len(seen) == 1:
                old, new = None, source + '\n\ndef minutes(s):\n    return s / 60\n'
            else:
                assert 'AssertionError' in report['output']
                old, new = 'return s / 60', 'return s // 60'
            args = dict(edits=[dict(path='orbit.py', old=old, new=new)], check=None)
            item = dict(type='function_call', call_id=f'e{len(seen)}', name='edit', arguments=json.dumps(args))
        else:
            assert report['ok'] and len(seen) == 3
            item = dict(type='message', role='assistant', content=[dict(type='output_text', text='Проверил округление минут.')])
        return dict(output=[item], usage=dict(input_tokens=11, output_tokens=5))

    try:
        page.keyboard.press('Control+i')
        page.locator('#mode').select_option('suite')
        page.locator('#prompt').fill('Добавь функцию minutes в orbit.py. Считай только полные минуты.')
        with patch('rivet.agent.Client') as client, page.expect_response(f'{server.origin}/api/state') as response:
            client.return_value.respond.side_effect = respond
            page.locator('#send').click()
        state = response.value.json()
        record = state['runs'][-1]
        assert [r['ok'] for r in seen] == [False, False, True]
        assert record['suite']['summary']['run'] == 4 and record['verification'] == 'passed'
        assert record['decision'] == 'pending' and record['calls'] == 3
        assert (project / 'orbit.py').read_bytes() == original
        page.reload()
        expect(page.locator('#apply')).to_be_enabled()
        expect(page.locator('.activity.complete [data-kind=suite_failed]')).to_have_count(2)
        expect(page.locator('.activity.complete [data-kind=suite_passed]')).to_have_count(1)
        expect(page.locator('.model-stats')).to_contain_text('Токенов: 48')
        expect(page.locator('.suite-report')).to_contain_text('4')
        page.locator('.suite-report').click()
        expect(page.get_by_role('dialog')).to_contain_text('Ran 4 tests')
        page.keyboard.press('Escape')
        capture('suite-repair')
        page.locator('#discard').click()
        expect(page.locator('.decision')).to_contain_text('Отклонено')
        assert (project / 'orbit.py').read_bytes() == original
        page.locator('#clear-chat').click()
        page.get_by_role('button', name='Начать заново').click()
        expect(page.locator('#intro')).to_be_visible()
        return dict(suite_results=[r['ok'] for r in seen], staged_edits=2, tests=4, restored=True, disk_unchanged=True)
    finally:
        path.unlink(missing_ok=True)


def sample_checks(revision):
    """Synthetic excerpts only. Non-failure output is a sentinel the UI must ignore."""
    origin = {'first': dict(passed_before_edits=False), 'second': dict(passed_before_edits=True), 'retry': {}}[revision]
    return dict(passed=5, failed=2, stale=1, regressions=1, items=[
        dict(status='failed', regression=True, code=f'assert title({revision!r}) == "<b>Вега</b>"',
             output=f'AssertionError: <i>{revision}</i>', **origin),
        dict(status='failed', regression=False, code='assert len(line) <= 80, line',
             output='AssertionError: ' + 'Окно_наблюдения_Вега_21:02_21:07_' * 3),
        dict(status='stale', regression=False, code='assert peak == 72', output='hidden-stale'),
        dict(status='passed', regression=False, code='assert start < end', output='hidden-success'),
        dict(status='passed', regression=False, code='assert duration == 5', output=''),
        dict(status='passed', regression=False, code='assert shorten("' + 'Длинный_заголовок_' * 5 + '")', output=''),
    ])


def inspect_checks(page, parent, revision, screenshot=None):
    badge = page.locator(parent + ' button.verification.failed')
    expect(badge).to_be_visible()
    expect(badge).to_have_attribute('aria-haspopup', 'dialog')
    if parent == '.model-stats':
        badge.press('Enter')
    else:
        badge.click()
    dialog = page.get_by_role('dialog', name='Результаты проверок')
    expect(dialog).to_be_visible()
    for text in ('Пройдено: 5', 'Не пройдено: 2', 'из них регрессий: 1', 'Устарело: 1', '6 из 8',
                 f'title({revision!r}) == "<b>Вега</b>"', f'AssertionError: <i>{revision}</i>'):
        expect(dialog).to_contain_text(text)
    expect(dialog.locator('h3').first).to_have_text({
        'first': '1. Не пройдена · Регрессия: проверка проходила только в более раннем черновике',
        'second': '1. Не пройдена · Регрессия: проверка проходила до правок',
        'retry': '1. Не пройдена · Регрессия',
    }[revision])
    expect(dialog.locator('h3')).to_contain_text(['Не пройдена', 'Не пройдена', 'Устарела',
                                                 'Пройдена', 'Пройдена', 'Пройдена'])
    expect(dialog.locator('pre')).to_have_count(8)
    expect(dialog.locator('b, i')).to_have_count(0)
    expect(dialog).not_to_contain_text('hidden-')
    for selector in ('#dialog', '#dialog-content', parent):
        assert page.locator(selector).first.evaluate('el => el.scrollWidth <= el.clientWidth + 1'), selector
    if screenshot:
        screenshot()
    if page.viewport_size['width'] == 320:
        page.keyboard.press('End')
        expect(dialog.locator('pre').last).to_be_in_viewport()
    page.keyboard.press('Escape')
    expect(dialog).to_be_hidden()
    expect(badge).to_be_focused()


def check_failed_draft(server, page):
    """Script only the model, so a missing solve or state field fails the walkthrough."""
    code = 'from main import MIN_ANGLE\nassert MIN_ANGLE == 30, "expected 30 degrees"'
    baseline = dict(type='function_call', call_id='before', name='check', arguments=json.dumps(dict(code=code)))
    edit = dict(edits=[dict(path='main.py', old='MIN_ANGLE = 30', new='MIN_ANGLE = 35')], check=code)
    tool = dict(type='function_call', call_id='edit_angle', name='edit', arguments=json.dumps(edit))
    extra = dict(type='function_call', call_id='limit', name='check',
                 arguments=json.dumps(dict(code='from main import MIN_ANGLE\nassert MIN_ANGLE < 35')))
    answer = dict(type='message', role='assistant', content=[dict(type='output_text', text='Проверка не прошла.')])
    page.locator('#mode').select_option('check')
    page.locator('#prompt').fill('Измени минимальный угол и проверь прежнее значение.')
    with patch('rivet.agent.Client') as client, page.expect_response(f'{server.origin}/api/state') as response:
        # The solver may ask for a final review after the failed check.
        client.return_value.respond.side_effect = [dict(output=[item]) for item in (baseline, tool, extra, answer, answer)]
        page.locator('#send').click()
    state = response.value.json()
    assert state['draftId'] == state['chatId']
    result = server.session.jobs[state['draftId']].result
    assert result['verification'] == 'failed' and result.get('checks', {}).get('failed') == 2, 'solve diagnostics'
    assert state.get('checks') == result['checks'], 'pending draft diagnostics'
    activity = page.locator('.activity.complete').last
    expect(activity.locator('div.failed:visible span')).to_have_text([
        'Регрессия: проверка проходила до правок', 'Проверка не прошла'])
    page.reload()
    expect(page.locator('#apply')).to_be_enabled()
    for parent in ('#review-verification', '.model-stats'):
        page.locator(parent + ' button.verification.failed').last.click()
        dialog = page.get_by_role('dialog')
        expect(dialog.locator('h3')).to_have_text(['1. Не пройдена · Регрессия: проверка проходила до правок',
                                                   '2. Не пройдена'])
        expect(dialog).to_contain_text(code)
        expect(dialog).to_contain_text('AssertionError: expected 30 degrees')
        page.keyboard.press('Escape')
        expect(dialog).to_be_hidden()
    page.locator('#discard').click()
    expect(page.locator('.decision').last).to_have_text('Отклонено')


def check_recovery(server, page, stale, reject):
    """Cancel a restored job and retry its recovered prompt through failure and success."""
    task, answer = 'Повторить запрос', 'Запрос выполнен'
    draft = 'Мой неотправленный черновик'
    attempts = []

    def recover(workspace, prompt, *, emit, cancel, **kwargs):
        attempts.append(prompt.splitlines()[0])
        if len(attempts) < 3:
            workspace.write('main.py', 'print("unfinished")\n')
        if len(attempts) == 1:
            emit({'kind': 'status', 'text': 'Ожидание отмены'})
            if not cancel.wait(25):
                raise TimeoutError('Stop did not reach the restored job')
        elif len(attempts) == 2:
            raise Failure('transport', 'connection')
        # Even a late success must not publish the cancelled job's edit or answer.
        emit({'kind': 'status', 'text': 'Ответ подготовлен'})
        return dict(answer=answer, calls=1, input=7, output=4, verified=False, verification='failed',
                    checks=sample_checks('retry'))

    def state_after(tab, action):
        with tab.expect_response(f'{server.origin}/api/state') as response:
            action()
        return response.value.json()

    previous = state_after(stale, stale.locator('#refresh').click)
    expect(stale.locator('#mode')).to_be_enabled()
    stale.locator('#prompt').fill(draft)
    history = previous['history']
    messages = [entry['content'] for entry in history]

    def failed(tab, error, prompt=task):
        expect(tab.locator('#mode')).to_be_enabled()
        expect(tab.locator('#stop')).to_be_hidden()
        expect(tab.locator('#send')).to_be_enabled()
        expect(tab.locator('#prompt')).to_have_value(prompt)
        expect(tab.locator('.message-text')).to_have_text([*messages, task])
        expect(tab.locator('.task-error')).to_have_text([error])

    observer = page.context.new_page()
    observer.goto(f'{server.origin}/#{server.token}')
    expect(observer.locator('#mode')).to_be_enabled()
    expect(observer.locator('#mode')).to_have_value('off')
    observer.locator('#prompt').fill(draft)
    with patch('rivet.ide.solve', recover):
        page.locator('#prompt').fill(task)
        with page.expect_response(f'{server.origin}/api/ask') as submitted:
            page.locator('#send').click()
        job = submitted.value.json()['id']
        activity = page.locator('.activity:not(.complete) summary')
        expect(activity).to_contain_text('Ожидание отмены')
        # Refresh while another tab is running with checks enabled.
        observer.locator('#refresh').click()
        expect(observer.locator('#stop')).to_be_visible()
        page.once('dialog', lambda dialog: dialog.accept())
        restored = state_after(page, page.reload)
        assert restored['activeJob'] == dict(id=job, task=task, check=True)
        expect(activity).to_contain_text('Ожидание отмены')
        expect(page.locator('#mode')).to_have_value('check')
        expect(page.locator('#stop')).to_be_enabled()
        with page.expect_response(f'{server.origin}/api/cancel') as stopped:
            page.locator('#stop').click()
        assert stopped.value.ok and stopped.value.request.post_data_json['id'] == job
        cancelled = 'Задача остановлена.'
        failed(page, cancelled)
        failed(observer, cancelled, draft)
        expect(observer.locator('#mode')).to_have_value('off')
        observer.close()
        assert attempts == [task]

        stale.locator('#clear-chat').click()
        conflict = reject('clear', stale.get_by_role('button', name='Начать заново'))
        assert conflict.request.post_data_json['id'] == previous['chatId'] != job
        expect(stale.locator('#notice.error')).to_contain_text('В другой вкладке есть новые сообщения')
        expect(stale.locator('.message-text')).to_have_text(messages)
        expect(stale.locator('#prompt')).to_have_value(draft)

        reloaded = state_after(page, page.reload)
        assert reloaded['failedJob'] == dict(id=job, task=task, error=cancelled, check=True)
        assert reloaded['chatId'] == job and reloaded['history'] == history
        assert 'activeJob' not in reloaded and not reloaded['changes']
        failed(page, cancelled)
        stale.locator('#refresh').click()
        failed(stale, cancelled, draft)

        expect(page.locator('#mode')).to_have_value('check')
        retry = state_after(page, page.locator('#send').click)
        assert retry['failedJob']['id'] != job and retry['history'] == history and not retry['changes']
        failed(page, re.compile('Hollow.*Не удалось связаться с сервером'))
        retry_errors = page.locator('.task-error').count()
        success = state_after(page, page.locator('#send').click)
        assert attempts == [task] * 3
        assert 'failedJob' not in success and 'activeJob' not in success and not success['changes']
        assert success['history'] == history + [dict(role='user', content=task), dict(role='assistant', content=answer)]
        stale.locator('#refresh').click()
        for tab in (page, stale):
            expect(tab.locator('#mode')).to_be_enabled()
            expect(tab.locator('.message-text')).to_have_text([*messages, task, answer])
            expect(tab.locator('.task-error')).to_have_count(0)
        expect(page.locator('#prompt')).to_have_value('')
        expect(stale.locator('#prompt')).to_have_value(draft)
        return dict(restored_cancel=stopped.value.status,
                    failed_prompt_restored=reloaded['failedJob']['task'] == task,
                    stale_clear=conflict.status, draft_preserved=stale.locator('#prompt').input_value() == draft,
                    observer_mode_preserved=True,
                    retries=len(attempts) - 1, failed_retry_errors=retry_errors,
                    recovered_messages=len(success['history']) - len(history),
                    retry_errors=page.locator('.task-error').count())


def check_retry_annotations(page):
    """Keep the last success expanded across a same-tab failure and retry, without reloading."""
    task, answer = 'Уточнить ответ', 'Ответ уточнён'
    previous = page.locator('.message-text').all_text_contents()
    activities = page.locator('.activity.complete')
    expect(activities.last.locator('div').first).to_be_visible()
    page.locator('#view-code').click()
    expect(page.locator('#editor .cm-content')).to_have_attribute('aria-label', 'main.py')
    page.keyboard.press('Control+i')

    def reply(workspace, prompt, *, emit, **kwargs):
        emit({'kind': 'status', 'text': 'Уточнение подготовлено'})
        return dict(answer=answer, calls=2, input=15, output=8, verified=True, verification='passed')

    page.locator('#prompt').fill(task)
    with patch('rivet.ide.solve', side_effect=Failure('auth', 'http_403')):
        page.locator('#send').click()
        expect(page.locator('.task-error')).to_have_text([re.compile('Hollow.*403.*совместимость клиента')])
        expect(page.locator('#prompt')).to_have_value(task)
    with patch('rivet.ide.solve', reply):
        page.locator('#send').click()
        expect(page.locator('.message-text')).to_have_text([*previous, task, answer])
        expect(page.locator('#mode')).to_be_enabled()
    expect(page.locator('.task-error')).to_have_count(0)
    expect(activities).to_have_count(3)
    expect(activities.nth(1).locator('div')).to_be_visible()
    expect(page.locator('.from-user .attached')).to_have_text(['main.py'])
    expect(page.locator('.model-stats')).to_contain_text(['Запросов: 0 · Токенов: 0', 'Запросов: 1 · Токенов: 11', 'Запросов: 2 · Токенов: 23'])
    badges = page.locator('.model-stats .verification')
    expect(badges).to_have_text(['Проверки не пройдены', 'Проверки не пройдены', 'Проверки пройдены'])
    expect(page.locator('.model-stats span.verification.passed')).to_have_count(1)
    inspect_checks(page, '.from-agent:nth-last-child(4) .model-stats', 'retry')
    page.locator('#history').click()
    expect(page.locator('.task-entry')).to_have_count(3)
    page.locator('.task-entry').first.press('Enter')
    expect(page.locator('.from-user').first).to_be_focused()
    return badges.count()


def check_test_navigation(server, page, project, conflicts, capture):
    """Open the actual failure, including a distant line, a fold and a stale source."""
    path = project / ('test_' + 'наблюдения_' * 5 + 'за_ночь.py')
    text = ('# Окна наблюдения\r\n' * 80 + 'import unittest\r\nclass Night(unittest.TestCase):\r\n'
            '    def test_peak(self):\r\n        minute = 5\r\n        self.assertEqual(minute, 6)\r\n')
    line = len(text.splitlines())
    path.write_bytes(text.encode())
    try:
        page.locator('#refresh').click()
        expect(page.locator('#tree')).to_contain_text(path.name)
        page.keyboard.press('Alt+F5')
        link = page.get_by_role('button', name=f'Перейти к ошибке: {path.name}:{line}')
        expect(link).to_be_focused()
        expect(page.locator('.test-counts')).to_contain_text('Тестов: 4')
        expect(page.locator('.test-counts')).to_contain_text('Провалов: 1')
        page.set_viewport_size({'width': 320, 'height': 844})
        expect(link).to_be_in_viewport()
        assert page.locator('#output').evaluate('el => el.scrollWidth <= el.clientWidth + 1')
        capture('narrow-failure')
        page.set_viewport_size({'width': 1600, 'height': 1000})
        page.locator('#expand-panel').click()
        with page.expect_response(f'{server.origin}/api/test-source') as response:
            link.press('Enter')
        assert response.value.ok and response.value.json()['text'] == text
        assert response.value.request.post_data_json['id'] is None
        expect(page.locator('#editor .cm-content')).to_be_focused()
        expect(page.locator('#cursor')).to_contain_text(f'Стр. {line},')
        target = page.locator('#editor .cm-activeLine')
        expect(target).to_contain_text('self.assertEqual(minute, 6)')
        expect(target).to_be_in_viewport()
        capture('failure-source')
        page.locator('#editor .cm-foldGutter span').last.click()
        expect(page.locator('#editor .cm-foldPlaceholder')).to_be_visible()
        link.click()
        expect(page.locator('#editor .cm-foldPlaceholder')).to_have_count(0)
        expect(target).to_be_in_viewport()
        path.write_bytes(b'raise RuntimeError("a different version")')
        with page.expect_response(f'{server.origin}/api/test-source') as response:
            link.click()
        assert response.value.status == 409
        conflicts.append(response.value)
        expect(page.locator('#notice.error')).to_contain_text('файл изменился')
        expect(link).to_have_count(0)
        expect(target).to_contain_text('self.assertEqual(minute, 6)')
        page.get_by_role('button', name='Закрыть ' + path.name, exact=True).click()
    finally:
        path.unlink(missing_ok=True)
    page.locator('#refresh').click()
    expect(page.locator('#tree')).not_to_contain_text(path.name)
    return dict(line=line, keyboard=True, unfolded=True, stale_file=response.value.status, width=320)


def check_tabs(server, page, project, conflicts, capture):
    """Hold a local edit across reload, then supersede it in another tab."""
    ready = Event()
    tasks = []
    task = 'Проверь формат заголовка'
    original = (project / 'main.py').read_bytes()
    (project / 'notes.md').write_bytes(b'- item\n')

    def edit(workspace, prompt, *, emit, **kwargs):
        tasks.append(prompt.splitlines()[0])  # The editor appends selection context separately.
        revision = 'first' if len(tasks) == 1 else 'second'
        emit({'kind': 'status', 'text': 'Проверка восстановления'})
        if revision == 'first' and not ready.wait(25):
            raise TimeoutError('Reload did not complete')
        workspace.write('main.py', f'print({revision!r})\n')
        if revision == 'first':
            workspace.write('test_draft.py', 'import unittest\nclass Draft(unittest.TestCase):\n'
                            '    def test_new(self): self.fail("draft only: <b>Вега</b>")\n')
        return dict(answer='Локальный пример', calls=0, input=0, output=0, verified=False, verification='failed',
                    checks=sample_checks(revision))

    def reject(action, button):
        with stale.expect_response(f'{server.origin}/api/{action}') as response:
            button.click()
        assert response.value.status == 409, action
        conflicts.append(response.value)
        return response.value

    with patch('rivet.ide.solve', edit):
        page.keyboard.press('Control+i')
        page.locator('#mode').select_option('check')
        page.locator('#prompt').fill(task)
        page.locator('#send').click()
        expect(page.locator('.activity summary')).to_contain_text('Проверка восстановления')
        page.once('dialog', lambda dialog: dialog.accept())
        try:
            page.reload()
            expect(page.locator('#stop')).to_be_visible()
            expect(page.locator('#save')).to_be_disabled()
            expect(page.locator('#mode')).to_have_value('check')
            expect(page.locator('.activity summary')).to_contain_text('Проверка восстановления')
        finally:
            ready.set()
        expect(page.locator('#apply')).to_be_enabled()
        expect(page.locator('.from-user')).to_have_count(1)
        expect(page.locator('.from-agent')).to_have_count(1)
        assert tasks == [task]
        # A Markdown list continuation dispatches its own edit, unlike ordinary typing.
        page.locator('#view-code').click()
        expect(page.locator('#editor .cm-content')).to_have_attribute('aria-label', 'main.py')
        page.locator('#tree button[data-path="notes.md"]').click()
        locked = page.locator('#editor .cm-content')
        # The old tab is already read-only while /read loads the new document.
        expect(locked).to_have_attribute('aria-label', 'notes.md')
        expect(locked).to_have_attribute('aria-readonly', 'true')
        expect(locked).to_be_focused()
        before = locked.inner_text()
        locked.press('End')
        expect(page.locator('#cursor')).to_contain_text('Стр. 1, стб. 7')
        locked.press('Enter')
        locked.press('x')
        assert locked.inner_text() == before, 'Markdown command changed a locked tab'
        locked.press('Control+a')
        expect(page.locator('#cursor')).to_contain_text('(7)')
        locked.press('Delete')
        assert locked.inner_text() == before, 'Deleting the selection changed a locked tab'
        expect(page.locator('#test-project')).to_be_enabled()
        page.get_by_role('button', name='Закрыть notes.md', exact=True).click()
        page.keyboard.press('Control+i')
        page.locator('#review-link').click()
        inspect_checks(page, '#review-verification', 'first', lambda: capture('checks'))
        inspect_checks(page, '.model-stats', 'first')
        stale = page.context.new_page()
        try:
            stale.goto(f'{server.origin}/#{server.token}')
            expect(stale.locator('#apply')).to_be_enabled()
            for width in (320, 390):
                stale.set_viewport_size({'width': width, 'height': 844})
                expect(stale.locator('#agent')).to_be_hidden()
                for selector in ('html', '#review-bar', '.review-actions'):
                    assert stale.locator(selector).evaluate('el => el.scrollWidth <= el.clientWidth + 1'), (selector, width)
                proof = (lambda: capture('narrow-checks', stale)) if width == 320 else None
                inspect_checks(stale, '#review-verification', 'first', proof)
                expect(stale.get_by_role('button', name='Запустить тесты черновика')).to_be_in_viewport()
                if width == 320:
                    stale.locator('#test-project').click()
                    expect(stale.locator('#output .draft-label')).to_have_text('Черновик')
                    expect(stale.locator('#output .failed')).to_be_visible()
                    expect(stale.locator('#output pre')).to_contain_text('AssertionError: draft only: <b>Вега</b>')
                    expect(stale.locator('#output b')).to_have_count(0)
                    link = stale.get_by_role('button', name='Перейти к ошибке: test_draft.py:3')
                    expect(link).to_be_focused()
                    assert not (project / 'test_draft.py').exists()
                    for selector in ('.tabbar', '#output'):
                        assert stale.locator(selector).evaluate('el => el.scrollWidth <= el.clientWidth + 1'), selector
                    capture('draft-tests', stale)
                    with stale.expect_response(f'{server.origin}/api/test-source') as response:
                        link.press('Enter')
                    assert response.value.ok and response.value.json()['draft']
                    assert response.value.request.post_data_json['id']
                    source = stale.get_by_role('dialog', name='Ошибка в черновике')
                    expect(source.locator('.cm-content')).to_have_attribute('aria-readonly', 'true')
                    expect(source.locator('.cm-focused')).to_have_css('outline-style', 'solid')
                    field = source.locator('.cm-content')
                    before = field.inner_text()
                    field.press('Enter')
                    field.press('x')
                    expect(field).to_be_focused()
                    assert field.inner_text() == before, 'Dialog must show the tested bytes'
                    expect(source.locator('.cm-activeLine')).to_contain_text('draft only: <b>Вега</b>')
                    expect(source.locator('.cm-activeLine')).to_be_in_viewport()
                    expect(source.locator('b')).to_have_count(0)
                    assert source.evaluate('el => el.scrollWidth <= el.clientWidth + 1')
                    capture('draft-source', stale)
                    stale.keyboard.press('Escape')
                    expect(link).to_be_focused()
                    expect(stale.locator('#tabs')).not_to_contain_text('test_draft.py')
                    assert not (project / 'test_draft.py').exists()
                    stale.locator('#changes-tab').click()
                stale.locator('#toggle-agent').click()
                inspect_checks(stale, '.model-stats', 'first')
                stale.locator('#review-link').click()
            stale.set_viewport_size({'width': 1600, 'height': 1000})
            page.locator('#discard').click()
            expect(page.locator('#mode')).to_be_enabled()
            # Recreate the same history and badge text, but with different diagnostics.
            page.locator('#clear-chat').click()
            page.get_by_role('button', name='Начать заново').click()
            expect(page.locator('#mode')).to_have_value('off')
            page.locator('#mode').select_option('check')
            page.locator('#prompt').fill(task)
            page.locator('#send').click()
            expect(page.locator('#apply')).to_be_enabled()
            expect(page.locator('#diff')).to_contain_text('second')
            stale.locator('#output-tab').click()
            reject('test-source', stale.locator('#output .test-source'))
            expect(stale.locator('#notice.error')).to_contain_text('Черновик изменился')
            expect(stale.locator('#dialog')).to_be_hidden()
            stale.locator('#changes-tab').click()
            for action in ('test', 'preview', 'apply', 'discard'):
                reject(action, stale.locator('#test-project' if action == 'test' else '#' + action))
                if action in ('test', 'preview'):
                    expect(stale.locator('#output .failed')).to_be_visible()
                    if action == 'test':
                        expect(stale.locator('#output .failed')).to_have_text('Ошибка запуска')
                    stale.locator('#changes-tab').click()
                else:
                    expect(stale.locator('#notice.error')).to_be_visible()
            assert (project / 'main.py').read_bytes() == original
            stale.locator('#refresh').click()
            expect(stale.locator('#diff')).to_contain_text('second')
            expect(stale.locator('#output .draft-label')).to_have_count(0)
            inspect_checks(stale, '.model-stats', 'second')
            inspect_checks(stale, '#review-verification', 'second')
            stale.locator('#preview').click()
            expect(stale.locator('#output pre')).to_have_text('second')
            stale.keyboard.press('Alt+F5')
            expect(stale.locator('#output .passed')).to_have_text('Пройдены')
            stale.locator('#changes-tab').click()
            page.keyboard.press('Alt+F5')
            expect(page.locator('#output .passed')).to_have_text('Пройдены')
            page.locator('#changes-tab').click()
            page.locator('#apply').click()
            expect(page.locator('#undo')).to_be_enabled()
            expect(page.locator('#output .passed')).to_have_count(0)
            inspect_checks(page, '.model-stats', 'second')
            assert (project / 'main.py').read_bytes() == b"print('second')\n"
            reject('discard', stale.locator('#discard'))
            expect(stale.locator('#notice.error')).to_be_visible()
            expect(stale.locator('#output .passed')).to_have_count(0)
            page.locator('#undo').click()
            page.get_by_role('button', name='Вернуть файлы').click()
            expect(page.locator('.decision')).to_have_text('Запись отменена')
            assert tasks == [task, task] and (project / 'main.py').read_bytes() == original
            result = check_recovery(server, page, stale, reject)
            result['project_tests'] = dict(saved=3, draft_failure=True, stale_rejected=True,
                                           draft_line=3, stale_source_rejected=True, draft_read_only=True,
                                           markdown_locked=True, focus_ring=True, stale_verdict_cleared=True)
            result['check_details'] = dict(widths=[320, 390, 1600], restored=True, replaced=True, screenshot='checks.png')
            result['annotated_turns'] = check_retry_annotations(page)
            assert (project / 'main.py').read_bytes() == original
            return result
        finally:
            stale.close()


def walkthrough(server, page, project, output, live):
    errors, failed, console, conflicts = [], [], [], []
    assets = {'/'} | {'/' + path.name for path in STATIC.iterdir() if path.is_file()}
    routes = {'state', 'read', 'run', 'ask', 'job', 'preview', 'apply', 'undo'}
    if not live:
        routes.update(('discard', 'cancel', 'clear', 'test', 'test-source', 'folder'))

    def local_only(route):
        request = route.request
        path = request.url.removeprefix(server.origin)
        if ((request.method == 'GET' and path in assets) or
                (request.method == 'POST' and path.startswith('/api/') and path[5:] in routes)):
            route.continue_()
        else:
            errors.append('unexpected request')
            route.abort()

    context = page.context
    context.route('**/*', local_only)
    context.on('weberror', lambda _: errors.append('pageerror'))
    context.on('requestfailed', lambda _: errors.append('requestfailed'))
    context.on('response', lambda r: failed.append(r) if not r.ok else None)
    context.on('console', lambda m: console.append(m) if m.type == 'error' else None)
    with page.expect_response(f'{server.origin}/api/state') as response:
        page.goto(f'{server.origin}/#{server.token}')
    state = response.value.json()
    assert state['model'] == 'gpt-6.2-sol' and state['requestedEffort'] is None
    check_task_view(page, output)
    expect(page.locator('#run')).to_be_enabled()
    expect(page.locator('#tabs')).to_contain_text('main.py')
    assert 'main.py' in page.locator('body').aria_snapshot()
    page.keyboard.press('F5')
    expect(page.locator('#output')).to_contain_text('Вега · 72° в 21:05')
    page.evaluate('document.fonts.ready')

    def capture(name, tab=page):
        assert tab.evaluate('document.documentElement.scrollWidth <= innerWidth')
        tab.screenshot(path=output / f'{name}.png', animations='disabled')

    capture('desktop')
    page.set_viewport_size({'width': 390, 'height': 844})
    expect(page.locator('#agent')).to_be_hidden()
    expect(page.locator('#wrap')).to_have_attribute('aria-pressed', 'true')
    assert page.locator('#output').evaluate('(el) => el.scrollHeight <= el.clientHeight+1')
    capture('mobile')
    page.locator('#toggle-agent').click()
    expect(page.locator('#prompt')).to_be_visible()
    expect(page.locator('#context')).to_have_attribute('aria-pressed', 'true')
    page.set_viewport_size({'width': 1600, 'height': 1000})
    expect(page.locator('#agent')).to_be_visible()
    result = {'desktop': True, 'mobile': True, 'example': True, 'live': live, 'task_first': True,
              'model': state['model'], 'requested_effort': state['requestedEffort']}
    if not live:
        result['task_interruption'] = check_task_interruption(server, page)
        page.locator('#view-code').click()
        expect(page.get_by_role('button', name='Запустить тесты проекта')).to_be_enabled()
        page.keyboard.press('Alt+F5')
        expect(page.locator('#output .passed')).to_be_visible()
        expect(page.locator('#output pre')).to_contain_text('Ran 3 tests')
        expect(page.locator('.test-counts')).to_have_text('Тестов: 3')
        expect(page.locator('#output .test-source')).to_have_count(0)
        expect(page.locator('#output .draft-label')).to_have_count(0)
        expect(page.locator('#test-project')).to_be_enabled()
        capture('tests')
        result['source_navigation'] = check_test_navigation(server, page, project, conflicts, capture)
        original = (project / 'main.py').read_bytes()
        try:
            (project / 'main.py').write_bytes(original + b'\n# external change\n')
            with page.expect_response(f'{server.origin}/api/test') as response:
                page.keyboard.press('Alt+F5')
            assert response.value.status == 409
            conflicts.append(response.value)
            expect(page.locator('#output .failed')).to_have_text('Ошибка запуска')
            expect(page.locator('#output pre')).to_contain_text('Обновите проект')
        finally:
            (project / 'main.py').write_bytes(original)
    if live:
        before = {p.name: p.read_bytes() for p in project.iterdir() if p.is_file()}
        page.keyboard.press('Control+i')
        expect(page.locator('#prompt')).to_be_focused()
        page.locator('#mode').select_option('suite')
        expect(page.locator('#mode')).to_have_value('suite')
        page.locator('#prompt').fill('В main.py добавь последним столбец «Минуты». Вычисляй длительность '
                                     'окна в целых минутах по start и end. Конец окна в интервал не входит. '
                                     'Проверь результат. Остальные файлы не меняй.')
        expect(page.locator('#send')).to_be_enabled()
        start = monotonic()
        page.keyboard.press('Enter')
        page.locator('#apply:visible:enabled, .task-error, #notice.error:visible').first.wait_for(timeout=260000)
        if not page.locator('#apply').is_visible():
            raise RuntimeError(page.locator('.task-error, #notice.error:visible').first.inner_text())
        result['elapsed'] = round(monotonic() - start, 3)
        reply = next(iter(server.session.jobs.values())).result
        result.update({k: reply[k] for k in ('input', 'output', 'calls', 'verified', 'verification')})
        if reply['input'] is None or reply['output'] is None:
            expect(page.locator('.cost')).to_contain_text('Токенов: неизвестно')
        result['suite'] = reply['suite']['summary']
        assert reply['suite']['ok'] and reply['suite']['summary']['run'] == 3
        status = '.verification.' + reply['verification']
        expect(page.locator('#review-verification ' + status)).to_be_visible()
        expect(page.locator('.model-stats ' + status)).to_be_visible()
        expect(page.locator('.activity.complete')).to_be_visible()
        expect(page.locator('#diff')).to_contain_text('Минуты')
        expect(page.locator('#diff-file option')).to_have_count(1)
        expect(page.locator('#diff-file')).to_have_value('main.py')
        expect(page.locator('#preview')).to_be_enabled()
        assert before['main.py'] == (project / 'main.py').read_bytes()
        capture('review')
        page.set_viewport_size({'width': 390, 'height': 844})
        page.reload()
        expect(page.locator('#apply')).to_be_enabled()
        expect(page.locator('#review-verification ' + status)).to_be_visible()
        for width in (320, 390):
            page.set_viewport_size({'width': width, 'height': 844})
            for selector in ('#review-bar', '#diff', '.review-actions'):
                assert page.locator(selector).evaluate('(el) => el.scrollWidth <= el.clientWidth+1'), (selector, width)
            capture('mobile-review' if width == 390 else 'narrow-review')
        page.locator('#preview').click()
        expect(page.locator('#output .draft-label')).to_have_text('Черновик')
        expect(page.locator('#output .run-path')).to_have_text('main.py')
        expect(page.locator('#output .passed')).to_be_visible()
        expect(page.locator('#output pre')).to_contain_text('Минуты')
        preview = page.locator('#output pre').text_content()
        assert before == {p.name: p.read_bytes() for p in project.iterdir() if p.is_file()}
        capture('mobile-preview')
        page.locator('#changes-tab').click()
        expect(page.locator('#review-verification ' + status)).to_be_visible()
        page.set_viewport_size({'width': 1600, 'height': 1000})
        page.locator('#apply').click()
        expect(page.locator('#undo')).to_be_enabled()
        expect(page.locator('#preview')).to_be_hidden()
        assert before['main.py'] != (project / 'main.py').read_bytes()
        expect(page.locator('.decision')).to_have_text('Применено')
        page.locator('#view-code').click()
        expect(page.locator('#run')).to_be_enabled()
        page.keyboard.press('F5')
        expect(page.locator('#output .draft-label')).to_have_count(0)
        expect(page.locator('#output pre')).to_contain_text('Минуты')
        assert preview == page.locator('#output pre').text_content()
        result['preview_matches_disk_run'] = True
        output_text = page.locator('#output pre').inner_text()
        for name, duration in [('Маяк', 4), ('Вега', 5), ('Луч', 3)]:
            assert re.search(rf'{name}.*\s{duration}\s*$', output_text, re.M), name
        result['minutes'] = [4, 5, 3]
        capture('after')
        page.keyboard.press('Control+i')
        page.locator('#undo').click()
        page.get_by_role('button', name='Вернуть файлы').click()
        expect(page.locator('#undo')).to_be_disabled()
        expect(page.locator('#run')).to_be_enabled()
        assert before == {p.name: p.read_bytes() for p in project.iterdir() if p.is_file()}
        result['undo'] = True
    else:
        result['task_context'] = check_task_context(server, page, project, conflicts, capture)
        result['folder_prompt'] = check_folder_prompt(server, page, project)
        result['suite_repair'] = check_suite_repair(server, page, project, capture)
        result.update(check_tabs(server, page, project, conflicts, capture))
        check_failed_draft(server, page)
        result['check_details']['from_solver'] = True
        result.update(resumed_once=True, stale_tab_rejected=True, undo=True)
        result['expected_conflicts'] = [r.url.rsplit('/', 1)[-1] for r in conflicts]
    errors.extend(r.status for r in failed if r not in conflicts)
    for message in console:
        if (message.text.startswith('Failed to load resource: the server responded with a status of 409 ') and
                any(message.page == r.frame.page and message.location['url'] == r.url for r in conflicts)):
            continue
        errors.append('console error')
    assert not errors, errors
    result['browser_errors'] = errors
    return result


def exercise(server, page, project, output, live):
    if live:
        result = walkthrough(server, page, project, output, live)
    else:
        # Cover the very first /state and fail closed outside the scripted job fixtures.
        with (patch('rivet.ide.is_ready', return_value=True),
              patch('rivet.agent.Client', side_effect=AssertionError('Unexpected offline model call')) as unexpected):
            result = walkthrough(server, page, project, output, live)
            unexpected.assert_not_called()
    (output / 'walkthrough.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true',
                        help='Send one real edit task to Hollow gpt-6.2-sol (provider-selected default effort)')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as temp, sync_playwright() as playwright:
        project = shutil.copytree('examples/orbit', Path(temp) / 'orbit')
        browser = playwright.chromium.launch(channel='chrome', headless=True)
        with make_server(project) as server:
            worker = Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                context = browser.new_context(viewport={'width': 1600, 'height': 1000})
                page = context.new_page()
                args.output.mkdir(parents=True, exist_ok=False)
                exercise(server, page, project, args.output, args.live)
            finally:
                server.shutdown()
                worker.join()
                browser.close()


if __name__ == '__main__':
    main()
