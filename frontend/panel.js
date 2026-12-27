import { $, button, copy, el, icon, stats, verificationLabel } from './ui.js'
import { review } from './project.js'
import { panel } from './layout.js'

let output = '', patches = []

export function invalidateOutput() {
  // Discard verdicts and previews that belonged to an earlier workspace.
  if ($('output').classList.contains('test-report') || $('output').querySelector('.draft-label')) displayOutput()
}

function testCounts(summary) {
  const counts = el('span', 'test-counts')
  for (const [key, label] of [['run', 'Тестов'], ['failures', 'Провалов'], ['errors', 'Ошибок'],
    ['skipped', 'Пропусков'], ['expected_failures', 'Ожидаемых сбоев'], ['unexpected_successes', 'Неожиданных успехов']]) {
    if (key === 'run' || summary[key]) counts.append(el('span', '', `${label}: ${summary[key]}`))
  }
  return counts
}

export function displayOutput(path, result, draft = false, tests = false, openSource) {
  const body = $('output')
  body.classList.toggle('test-report', tests)
  body.replaceChildren()
  body.scrollTop = body.scrollLeft = 0
  output = result?.output || ''
  $('copy-output').disabled = !output
  $('clear-output').disabled = !path || !result
  if (!path) {
    const hint = el('div', 'output-hint')
    hint.append(el('span', 'terminal-caret', '›'), 'Запустите файл Python, чтобы увидеть вывод.', el('kbd', '', 'F5'))
    body.append(hint)
    return
  }
  const command = el('div', 'run-info')
  command.append(el('span', 'terminal-caret', '›'))
  if (draft) command.append(el('span', 'draft-label', 'Черновик'))
  if (draft || tests) {
    const button = $(tests ? 'test-project' : 'preview')
    button.setAttribute('aria-busy', String(!result))
    button.firstElementChild.replaceWith(result ? icon(tests ? 'FlaskConical' : 'Play') : icon('LoaderCircle', 'spin'))
  }
  command.append(el('span', 'run-path', path))
  if (result) {
    const status = result.launchError ? 'Ошибка запуска' :
      tests ? (result.ok ? 'Пройдены' : 'Не пройдены') : (result.ok ? 'Выполнено' : 'Ошибка')
    command.append(el('span', result.ok ? 'passed' : 'failed', status))
    if (tests && result.summary) command.append(testCounts(result.summary))
    body.append(command)
    if (tests && !result.ok && result.location && openSource) {
      const { path, line } = result.location
      const target = `${path}:${line}`
      const link = button(`Перейти к ошибке: ${target}`, () => openSource(result.location, link), 'test-source')
      link.append(icon('ArrowUpRight'), el('span', '', target))
      body.append(link)
      if (document.activeElement === $('output-tab')) link.focus({ preventScroll: true })
    }
    body.append(el('pre', output ? '' : 'muted', output || 'Нет вывода.'))
  } else {
    command.append(icon('LoaderCircle', 'spin'), el('span', 'muted', 'Выполняется…'))
    body.append(command)
  }
}

function diffCode(text) {
  const code = el('code', '', text)
  // Align wrapped lines past the diff sign and indentation, capped for narrow panes.
  let indent = 1
  for (let i = 1; i < text.length && indent < 9; i++) {
    if (text[i] === ' ') indent++
    else if (text[i] === '\t') indent += 4 - indent % 4
    else break
  }
  if (indent > 1) code.style.setProperty('--indent', `${indent}ch`)
  return code
}

function showDiff() {
  const diff = $('diff'), change = patches[$('diff-file').selectedIndex]
  diff.replaceChildren()
  if (!change) return
  $('diff-file').title = change.path
  stats($('diff-stats'), [change])
  const table = el('div', 'diff-table')
  let index = 0, lastLine = 0
  function append() {
    const rows = document.createDocumentFragment()
    for (const { left, right, kind, text } of change.rows.slice(index, index + 800)) {
      const row = el('div', `diff-line ${kind}`)
      lastLine = Math.max(lastLine, left, right)
      row.append(el('span', '', left), el('span', '', right), diffCode(text))
      rows.append(row)
      index++
    }
    table.style.setProperty('--digits', `${String(lastLine).length}ch`)
    table.append(rows)
    more.hidden = index >= change.rows.length
  }
  const more = button('Показать ещё строки', append, 'more')
  more.textContent = 'Показать ещё строки'
  append()
  if (!change.rows.length) table.append(el('pre', '', change.diff || 'Новый пустой файл'))
  diff.append(table, more)
  diff.scrollTop = diff.scrollLeft = 0
}

export function setChanges(state, undo) {
  const select = $('diff-file'), previous = select.value
  patches = state.changes.map(review)
  $('count').hidden = $('review-link').hidden = $('pending').hidden = $('review-bar').hidden = !patches.length
  $('count').textContent = patches.length
  select.replaceChildren()
  const verification = $('review-verification')
  if (!patches.length) {
    verification.replaceChildren()
    const empty = el('div', 'empty-review')
    empty.append(el('span', '', 'Нет правок для просмотра.'))
    if (state.canUndo) {
      const revert = button('Отменить последние правки агента', undo, 'revert')
      revert.append(icon('Undo2'), 'Отменить последние правки')
      empty.append(revert)
    }
    $('diff').replaceChildren(empty)
    return
  }
  verification.replaceChildren(verificationLabel(state.verification, state.checks))
  stats($('review-link').querySelector('.stats'), patches)
  for (const patch of patches) {
    const option = el('option', '', patch.path + (patch.before === null ? ' · новый' : ''))
    option.value = patch.path
    option.selected = previous === patch.path
    select.append(option)
  }
  showDiff()
}

$('diff-file').onchange = showDiff
$('pending').onclick = $('review-link').onclick = () => panel('changes')
$('copy-output').onclick = () => copy(output)
$('clear-output').onclick = () => displayOutput()
