import { $, confirmAction, el, modal, notice } from './ui.js'
import { hideDrawers, inTask, panel, restoreEditor, taskView, toggle } from './layout.js'
import { basename, isPython } from './project.js'
import { Document, Editor } from './editor.js'
import { Navigation, chooseFile, createFile } from './files.js'
import { displayOutput, invalidateOutput, setChanges } from './panel.js'
import { Agent } from './agent.js'

const token = location.hash.slice(1)
async function api(route, data = {}) {
  if (!token) throw new Error('Откройте адрес из окна запуска Rivet.')
  if (state && route !== 'state') data = { ...data, projectRoot: state.root }
  let response
  try {
    response = await fetch(`/api/${route}`, {
      method: 'POST', headers: { 'Content-Type': 'application/json', 'X-Rivet': token },
      body: JSON.stringify(data), credentials: 'omit', redirect: 'error', cache: 'no-store'
    })
  } catch {
    throw new Error('Нет связи с локальным сервером Rivet. Проверьте, запущен ли он.')
  }
  const body = await response.json().catch(() => null)
  if (!response.ok || !body) {
    const error = new Error(body?.error || `Не удалось выполнить команду (${response.status}).`)
    error.status = response.status
    throw error
  }
  return body
}

let state, busy = '', readSequence = 0, wasDirty = false
const documents = new Map()
const editor = new Editor($('editor'), updateCursor)
const navigation = new Navigation(open, close)
const agent = new Agent(api, ask)
const unsaved = () => [...documents.values()].filter(file => file.dirty)
const pending = () => Boolean(state?.changes.length)

function previewButton() {
  const path = $('diff-file').value
  const button = $('preview')
  button.hidden = !pending() || !isPython(path)
  button.disabled = button.hidden || Boolean(busy)
  button.title = button.hidden ? '' : `Запустить черновик «${path}» в копии проекта без применения правок`
  button.setAttribute('aria-label', button.title)
}

function controls() {
  const file = editor.file
  const locked = Boolean(busy || !state || state.activeJob)
  const readOnly = locked || pending()
  editor.configure(readOnly)
  for (const id of ['new-file', 'new-folder', 'add-tab', 'folder', 'blank-create', 'blank-folder']) {
    $(id).disabled = readOnly
  }
  $('refresh').disabled = Boolean(busy)
  $('find-file').disabled = $('blank-open').disabled = !state || (locked && !agent.running)
  $('save').disabled = readOnly || !file
  $('save').classList.toggle('dirty', Boolean(file?.dirty))
  const tests = $('test-project')
  tests.disabled = locked || (pending() && Boolean(unsaved().length))
  tests.classList.toggle('draft', pending())
  tests.querySelector('span').textContent = pending() ? 'Тесты черновика' : 'Тесты'
  const action = pending() ? 'Запустить тесты черновика' : 'Запустить тесты проекта'
  tests.setAttribute('aria-label', action)
  tests.title = pending() && unsaved().length ? 'Сначала закройте файлы с несохранёнными правками' :
    `${action} в копии · unittest (Alt+F5)`
  $('run').disabled = readOnly || !file || !isPython(file.path)
  $('run').title = !file || !isPython(file.path) ? 'Откройте файл Python (.py)' : 'Сохранить и запустить (F5)'
  $('apply').disabled = $('discard').disabled = locked || !pending()
  previewButton()
  $('undo').disabled = readOnly || !state?.canUndo
  $('status').dataset.state = busy ? 'busy' : !state ? 'error' : pending() ? 'review' : 'ready'
  $('status-label').textContent = busy || (!state ? 'Нет связи' : state.activeJob ? 'Обновите проект' : pending() ? 'Просмотр правок' : file?.dirty ? 'Не сохранено' : 'Готово')
  agent.buttons(locked, pending(), state?.ready)
}

function updateCursor() {
  const file = editor.file
  $('position').hidden = !file
  agent.context(file)
  if (!file) return
  const { line, column, length } = file.cursor
  $('cursor').textContent = `Стр. ${line}, стб. ${column}${length ? ` (${length})` : ''}`
  $('indent').textContent = `Пробелы: ${file.indent}`
  $('eol').textContent = file.eol === '\r\n' ? 'CRLF' : file.eol === '\r' ? 'CR' : 'LF'
  $('language').textContent = file.language
  if (file.dirty !== wasDirty) {
    wasDirty = file.dirty
    if (file.dirty) invalidateOutput()
    navigation.tabs(state, documents, file)
    navigation.files(state, documents, file)
    controls()
  }
}

function display(file, focus = false) {
  if (focus) restoreEditor()
  $('blank').hidden = Boolean(file)
  $('editor').hidden = !file
  $('blank-title').textContent = state.files.length ? 'Выберите файл' : 'Пустая папка'
  $('blank-actions').hidden = false
  document.title = `${state.project} — Rivet`
  editor.show(file)
  wasDirty = Boolean(file?.dirty)
  navigation.tabs(state, documents, file)
  navigation.files(state, documents, file, true)
  updateCursor()
  controls()
  if (focus) {
    hideDrawers()
    editor.focus()
  }
}

async function perform(label, task) {
  if (busy) return
  busy = label
  readSequence++
  $('notice').hidden = true
  controls()
  try { await task() }
  catch (error) {
    if (error.status === 409) invalidateOutput()
    notice(error.message, true)
    if (!state) $('blank-title').textContent = 'Не удалось открыть проект'
  } finally {
    busy = ''
    controls()
  }
}

async function open(path, focus = true, automatic = false) {
  if (!path || (!automatic && busy && !agent.running)) return
  const sequence = ++readSequence
  try {
    if (!documents.has(path)) {
      const read = await api('read', { path })
      if (sequence !== readSequence) return
      documents.set(path, new Document(path, read))
    }
    display(documents.get(path), focus)
  } catch (error) {
    if (sequence === readSequence) notice(error.message, true)
  }
}

async function codeView() {
  if (!state) return
  restoreEditor()
  hideDrawers()
  if (editor.file) return editor.focus()
  const path = state.files.find(path => path.toLowerCase() === 'main.py') ||
    state.files.find(path => basename(path).toLowerCase() === 'main.py') || state.files[0]
  if (path) await open(path, true, true)
  else $('blank-create').focus()
}

function focusTask() {
  // A slow editor read must not steal focus after returning to the task.
  readSequence++
  agent.focus(!inTask())
}

async function reloadFiles() {
  const disk = new Set(state.files)
  const reads = [...documents.values()].filter(file => !file.dirty)
  const changes = await Promise.allSettled(reads.map(file => disk.has(file.path) ? api('read', { path: file.path }) : null))
  changes.forEach((result, index) => {
    const old = reads[index]
    if (result.status === 'rejected') {
      notice(`${old.path}: ${result.reason.message}`, true)
    } else if (!result.value) {
      documents.delete(old.path)
    } else if (result.value.version !== old.version) {
      const next = new Document(old.path, result.value)
      const anchor = Math.min(old.state.selection.main.head, next.state.doc.length)
      next.state = next.state.update({ selection: { anchor } }).state
      next.top = old.top
      next.left = old.left
      documents.set(old.path, next)
    }
  })
}

async function confirmFolderChange() {
  const confirmed = await confirmAction('Перейти в другую папку?',
    'В поле задачи остался неотправленный текст. При переходе он будет удалён.', 'Перейти и удалить текст')
  if (!confirmed) agent.focus()
  return confirmed
}

async function sync(reload = false, attach = true, confirmedPrompt = '') {
  const next = await api('state')
  const changed = next.root !== state?.root
  const hadChanges = pending()
  const activePath = editor.file?.path
  if (changed && unsaved().length) throw new Error('Папка изменилась. Скопируйте несохранённый код перед обновлением.')
  // The server may already have switched projects in another browser tab.
  if (changed && state && $('prompt').value.trim() && $('prompt').value !== confirmedPrompt &&
      !await confirmFolderChange()) {
    throw new Error('Скопируйте текст задачи и обновите проект перед продолжением.')
  }
  if (reload || next.draftId !== state?.draftId) invalidateOutput()
  readSequence++
  state = next
  if (changed) {
    taskView()
    if (!$('panel').hidden) toggle('panel')
    documents.clear()
    navigation.reset()
    agent.reset()
    displayOutput()
  } else if (reload) await reloadFiles()
  $('project').textContent = state.project
  $('scope').textContent = `Файлов: ${state.files.length}`
  $('folder').title = `${state.root}\nОткрыть папку (Ctrl+O)`
  const effort = state.requestedEffort ?? 'по умолчанию'
  const label = `Hollow · ${state.model} · усилие: ${effort}`
  $('model-name').textContent = label
  $('model').title = `${label} · ${state.ready ? 'Подключение настроено' : 'Подключение не настроено'}`
  $('model').setAttribute('aria-label', $('model').title)
  $('model').classList.toggle('available', state.ready)
  agent.sync(state)
  setChanges(state, undo)
  display(documents.get(activePath) || [...documents.values()].at(-1))
  if (pending() && (changed || !hadChanges)) panel('changes')
  else if (inTask() && hadChanges && !pending() && !$('panel').hidden) toggle('panel')
  if (changed && !pending() && !state.activeJob && innerWidth >= 760) agent.focus()
  if (state.activeJob && attach) {
    busy = 'Агент работает…'
    controls()
    await agent.ask(state.activeJob, true)
    await sync(true, false)
  }
}

async function write(file) {
  const doc = file.state.doc
  const endings = file.endings
  const { version } = await api('save', { path: file.path, text: file.text, version: file.version })
  file.saved(doc, version, endings)
  display(editor.file)
}

async function saveDirty(reason) {
  const dirty = unsaved()
  if (!dirty.length) return true
  const confirmed = await confirmAction('Сохранить изменения?', `${reason}\n${dirty.map(f => f.path).join('\n')}`, 'Сохранить и продолжить')
  if (!confirmed) return false
  for (const file of dirty) await write(file)
  return true
}

function save(all = false) {
  if ($('save').disabled) return
  return perform('Сохраняем…', async () => {
    const edits = all ? unsaved() : [editor.file].filter(file => file.dirty)
    for (const file of edits) await write(file)
    notice(edits.length ? 'Изменения сохранены' : 'Нет несохранённых изменений')
    editor.focus()
  })
}

function close(path) {
  const file = documents.get(path)
  if (!file || (busy && !agent.running)) return
  async function remove() {
    if (file.dirty) {
      const choice = await confirmAction('Сохранить изменения?', path, 'Сохранить', 'Не сохранять')
      if (!choice) return
      if (choice === 'ok') await write(file)
    }
    const paths = [...documents.keys()], index = paths.indexOf(path)
    documents.delete(path)
    display(file === editor.file ? documents.get(paths[index + 1] || paths[index - 1]) : editor.file, true)
  }
  if (file.dirty) return perform('Закрываем файл…', remove)
  readSequence++
  return remove()
}

async function findFile() {
  if ($('find-file').disabled) return
  const path = await chooseFile(state.files)
  if (path) await open(path)
}

function create(folder) {
  if ($('new-file').disabled) return
  return perform('Создание файла…', async () => {
    const path = await createFile(folder, state.files, documents, navigation.directory)
    if (!path) return
    const { version } = await api('save', { path, text: '', version: null })
    invalidateOutput()
    documents.set(path, new Document(path, { text: '', version }))
    await sync()
    display(documents.get(path), true)
  })
}

function folder() {
  if ($('folder').disabled) return
  return perform('Выбор папки…', async () => {
    const text = $('prompt').value
    if (text.trim() && !await confirmFolderChange()) return
    if (!await saveDirty('Перед открытием другой папки нужно сохранить файлы.')) return
    const result = await api('folder', { chatId: state.chatId ?? null })
    if (result.changed) await sync(false, true, text)
  })
}

async function runPython(path, draft = false) {
  panel('output')
  if (draft) $('output-tab').focus({ preventScroll: true })
  displayOutput(path, null, draft)
  let result
  try { result = draft ? await api('preview', { path, id: state.draftId }) : await api('run', { path }) }
  catch (error) { result = { ok: false, output: error.message } }
  displayOutput(path, result, draft)
}

function run() {
  if ($('run').disabled) return
  return perform('Запускаем Python…', async () => {
    const file = editor.file
    if (file.dirty) await write(file)
    await runPython(file.path)
  })
}

function preview() {
  if ($('preview').disabled) return
  const path = $('diff-file').value
  return perform('Запускаем черновик…', () => runPython(path, true))
}

async function showDraftSource(file, line) {
  let preview
  try {
    await modal('Ошибка в черновике', ({ content }) => {
      const header = el('div', 'source-header')
      header.append(el('span', '', `${file.path}:${line}`), el('span', 'muted', 'Только чтение'))
      const pane = el('div', 'source-editor')
      content.append(header, pane)
      preview = new Editor(pane, () => {})
      preview.configure(true, true)
      preview.show(file)
      preview.reveal(line)
      return preview.view.contentDOM
    })
  } finally {
    preview?.show(null)
  }
}

function testSource(id, { path, version, line }, link) {
  return perform('Открываем строку…', async () => {
    try {
      const source = await api('test-source', { id, path, version })
      if (!link.isConnected) return
      const tab = documents.get(path)
      if (source.draft) return await showDraftSource(new Document(path, source), line)
      if (tab && (tab.dirty || tab.version !== version)) {
        invalidateOutput()
        $('output-tab').focus({ preventScroll: true })
        throw new Error('Открытый файл отличается от проверенного. Обновите проект и повторите тесты.')
      }
      const file = tab || new Document(path, source)
      documents.set(path, file)
      display(file, true)
      editor.reveal(line)
    } catch (error) {
      if (error.status === 409) $('output-tab').focus({ preventScroll: true })
      throw error
    }
  })
}

function testProject() {
  if ($('test-project').disabled) return
  const draft = pending()
  return perform('Запускаем тесты…', async () => {
    if (!draft && !await saveDirty('Тесты используют сохранённые файлы проекта.')) return
    panel('output')
    $('output-tab').focus({ preventScroll: true })
    const label = draft ? 'unittest' : 'unittest · Тесты проекта'
    displayOutput(label, null, draft, true)
    let result
    const versions = Object.fromEntries([...documents.values()].map(file => [file.path, file.version]))
    const id = state.draftId ?? null
    try { result = await api('test', { id, versions }) }
    catch (error) { result = { ok: false, launchError: true, output: error.message } }
    displayOutput(label, result, draft, true, (location, link) => testSource(id, location, link))
  })
}

function ask() {
  if ($('send').disabled) return
  return perform('Агент работает…', async () => {
    if (!await saveDirty('Агент работает с сохранёнными файлами.')) return
    await agent.ask(agent.request(state.chatId))
    await sync(false, false)
  })
}

function resolveChanges(apply) {
  if (!pending()) return
  return perform(apply ? 'Применяем правки…' : 'Отклоняем правки…', async () => {
    if (apply && unsaved().length) throw new Error('Сначала закройте файлы с несохранёнными изменениями.')
    await api(apply ? 'apply' : 'discard', { id: state.draftId })
    await sync(true)
    notice(apply ? 'Правки применены' : 'Правки отклонены')
    if (inTask()) agent.focus()
  })
}

function undo() {
  if ($('undo').disabled) return
  return perform('Отменяем правки…', async () => {
    if (!await saveDirty('Перед отменой правок сохраните открытые файлы.')) return
    if (!await confirmAction('Отменить правки агента?', 'Файлы вернутся к состоянию до последнего применения правок.', 'Вернуть файлы')) return
    await api('undo', { id: state.undoId })
    await sync(true)
    notice('Последние правки агента отменены')
  })
}

function clearChat() {
  return perform('Новый сеанс…', async () => {
    if (!await confirmAction('Начать новый сеанс?', 'История задач, их результаты и текст в поле ввода будут удалены.', 'Начать заново')) return
    await api('clear', { id: state.chatId })
    agent.reset()
    await sync()
    agent.focus()
  })
}

function setWrap(wrapped) {
  if (wrapped === editor.wrapped) return
  editor.configure(editor.locked, wrapped)
  $('wrap').setAttribute('aria-pressed', String(wrapped))
}

const shortcuts = [
  ['Ctrl+P', 'Найти файл', findFile], ['Ctrl+O', 'Открыть папку', folder],
  ['Ctrl+Alt+N', 'Новый файл', () => create(false)], ['Ctrl+S', 'Сохранить', () => save()],
  ['Ctrl+Shift+S', 'Сохранить всё', () => save(true)], ['F5', 'Запустить Python', run],
  ['Alt+F5', 'Тесты проекта с учётом черновика', testProject],
  ['Ctrl+F', 'Поиск и замена', () => editor.search()], ['Ctrl+G', 'Перейти к строке', () => editor.go()],
  ['Ctrl+E', 'Открыть код', codeView],
  ['Alt+Z', 'Перенос строк', () => $('wrap').click()], ['Ctrl+B', 'Проводник', () => toggle('files')],
  ['Ctrl+J', 'Вывод и изменения', () => toggle('panel')], ['Ctrl+I', 'Перейти к задаче', focusTask],
  ['Ctrl+.', 'Остановить агента', () => agent.stop()], ['F1', 'Горячие клавиши', help]
]

function help() {
  return modal('Горячие клавиши', ({ content }) => {
    for (const [keys, description] of shortcuts) {
      const row = el('div', 'shortcut', description)
      row.append(el('kbd', '', keys))
      content.append(row)
    }
  })
}

window.addEventListener('keydown', event => {
  if ($('dialog').open || event.isComposing || event.defaultPrevented) return
  if (event.key === 'Escape' && !$('backdrop').hidden) { hideDrawers(); editor.focus(); return }
  if (event.key === 'Escape' && inTask() && !$('panel').hidden) { $('close-panel').click(); return }
  const key = event.code === 'Period' ? '.' : event.code.replace(/^Key/, '')
  const name = [event.ctrlKey || event.metaKey ? 'Ctrl' : '', event.altKey ? 'Alt' : '', event.shiftKey ? 'Shift' : '', key].filter(Boolean).join('+')
  const command = shortcuts.find(([keys]) => keys === name)
  if (!command) return
  if (inTask() && ['Ctrl+F', 'Ctrl+G', 'Ctrl+S', 'Ctrl+Shift+S', 'Alt+Z', 'F5'].includes(name)) return
  event.preventDefault()
  if (!event.repeat) command[2]()
}, true)
window.addEventListener('beforeunload', event => {
  if (!unsaved().length && !agent.running && !$('prompt').value.trim()) return
  event.preventDefault()
  event.returnValue = true
})

$('folder').onclick = $('blank-folder').onclick = folder
$('view-code').onclick = codeView
$('toggle-agent').onclick = focusTask
$('new-file').onclick = $('add-tab').onclick = $('blank-create').onclick = () => create(false)
$('new-folder').onclick = () => create(true)
$('refresh').onclick = () => perform('Обновляем…', () => sync(true))
$('find-file').onclick = $('blank-open').onclick = findFile
$('keys').onclick = $('key-help').onclick = help
$('save').onclick = () => save()
$('run').onclick = run
$('test-project').onclick = testProject
$('diff-file').addEventListener('change', previewButton)
$('preview').onclick = preview
$('search').onclick = () => editor.search()
$('cursor').onclick = () => editor.go()
const autoWrap = new ResizeObserver(([pane]) => { if (pane.contentRect.width) setWrap(pane.contentRect.width <= 505) })
autoWrap.observe($('center'))
$('wrap').onclick = () => {
  autoWrap.disconnect()
  setWrap(!editor.wrapped)
}
$('apply').onclick = () => resolveChanges(true)
$('discard').onclick = () => resolveChanges(false)
$('undo').onclick = undo
$('clear-chat').onclick = clearChat
displayOutput()
perform('Открываем проект…', () => sync())
