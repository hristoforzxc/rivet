import {
  createElement, ArrowUp, ArrowUpRight, BookOpenText, Braces, Bug, Check, ChevronDown,
  ChevronRight, CodeXml, Copy, File, FileCode2, FileDiff, FilePlus2, FileSearch, FileText,
  FlaskConical, Folder, FolderOpen, FolderPlus, History, Keyboard, LoaderCircle, Maximize2, Minimize2,
  PanelBottom, PanelLeft, PanelRight, Play, Plus, RefreshCw, Save, Search, Settings2,
  Sparkles, Square, SquarePen, SquareTerminal, Trash2, Undo2, WrapText, X
} from 'lucide'
import { extension } from './project.js'

const icons = {
  ArrowUp, ArrowUpRight, BookOpenText, Braces, Bug, Check, ChevronDown, ChevronRight, CodeXml,
  Copy, File, FileCode2, FileDiff, FilePlus2, FileSearch, FileText, FlaskConical, Folder,
  FolderOpen, FolderPlus, History, Keyboard, LoaderCircle, Maximize2, Minimize2, PanelBottom, PanelLeft,
  PanelRight, Play, Plus, RefreshCw, Save, Search, Settings2, Sparkles, Square, SquarePen,
  SquareTerminal, Trash2, Undo2, WrapText, X
}

export const $ = id => document.getElementById(id)

export function el(tag, className = '', text = '') {
  const node = document.createElement(tag)
  if (className) node.className = className
  if (text !== '') node.textContent = text
  return node
}

export function icon(name, className = '') {
  return createElement(icons[name], {
    'aria-hidden': 'true', 'stroke-width': 1.75, class: `glyph ${className}`
  })
}

for (const node of document.querySelectorAll('[data-icon]')) {
  node.replaceWith(icon(node.dataset.icon))
}
for (const button of document.querySelectorAll('button[title]:not([aria-label])')) {
  if (!button.textContent.trim()) button.setAttribute('aria-label', button.title.split(' (')[0])
}

export function button(title, fn, className = 'icon') {
  const node = el('button', className)
  node.title = title
  node.setAttribute('aria-label', title)
  node.onclick = fn
  return node
}

const pythonShape = 'M11.8 1.5c-5.1 0-5.5 1.3-5.5 4.5h5.3v1H4.8c-4.8 0-5 10.2-.3 10.2h1V15c0-2.4 1.4-3.6 3.7-3.6h5.7c2 0 2.9-1.1 2.9-3V5c0-2.4-1.8-3.5-6-3.5zM9 3.4a1 1 0 1 1 0 2 1 1 0 0 1 0-2z'
export function fileIcon(path) {
  const ext = extension(path)
  if (['py', 'pyi', 'pyw'].includes(ext)) {
    return createElement([
      ['path', { d: pythonShape, fill: '#69afe4', 'fill-rule': 'evenodd' }],
      ['path', { d: pythonShape, fill: '#f3c460', 'fill-rule': 'evenodd', transform: 'rotate(180 12 12)' }]
    ], { 'aria-hidden': 'true', stroke: 'none', class: 'glyph file-icon' })
  }
  if (['ts', 'tsx', 'js', 'jsx', 'mjs'].includes(ext)) {
    const name = ext.startsWith('t') ? 'ts' : 'js'
    return el('span', `file-icon letters ${name}`, name.toUpperCase())
  }
  if (['html', 'htm', 'xml', 'svg'].includes(ext)) return icon('CodeXml', 'file-icon orange')
  if (['css', 'scss'].includes(ext)) return icon('Braces', 'file-icon violet')
  if (['json', 'jsonl'].includes(ext)) return icon('Braces', 'file-icon yellow')
  if (['md', 'mdx', 'markdown', 'rst'].includes(ext)) return icon('FileText', 'file-icon blue')
  if (['ini', 'toml', 'yml', 'yaml', 'cfg'].includes(ext)) return icon('Settings2', 'file-icon mint')
  if (['go', 'c', 'cpp', 'rs', 'java', 'sh', 'ps1'].includes(ext)) return icon('FileCode2', 'file-icon blue')
  return icon(ext === 'txt' ? 'FileText' : 'File', 'file-icon')
}

let timer
export function notice(message, error = false) {
  clearTimeout(timer)
  $('notice-text').textContent = message
  $('notice').hidden = false
  $('notice').classList.toggle('error', error)
  if (!error) timer = setTimeout(() => { $('notice').hidden = true }, 2600)
}
$('dismiss').onclick = () => { $('notice').hidden = true }

export async function copy(text) {
  try {
    await navigator.clipboard.writeText(text)
    notice('Скопировано')
  } catch { notice('Не удалось скопировать текст в буфер обмена.', true) }
}

const dialog = $('dialog')
$('dialog-close').onclick = () => dialog.close()
dialog.onclick = event => {
  if (event.target !== dialog) return
  const rect = dialog.getBoundingClientRect()
  if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) dialog.close()
}

export function modal(title, render) {
  if (dialog.open) return Promise.resolve(null)
  const content = $('dialog-content'), buttons = $('dialog-buttons')
  $('dialog-title').textContent = title
  content.replaceChildren()
  buttons.replaceChildren()
  let result = null
  function finish(value) {
    result = value
    dialog.close()
  }
  function action(label, fn, className = '') {
    const btn = button(label, fn, className)
    btn.textContent = label
    buttons.append(btn)
    return btn
  }
  const focus = render({ content, finish, action })
  if (focus === content) content.tabIndex = 0
  dialog.showModal()
  content.scrollTop = 0
  focus?.focus()
  return new Promise(resolve => {
    dialog.onclose = () => {
      if (focus === content) content.removeAttribute('tabindex')
      content.replaceChildren()
      buttons.replaceChildren()
      resolve(result)
    }
  })
}

export function confirmAction(title, text, ok, discard) {
  return modal(title, ({ content, finish, action }) => {
    content.append(el('p', '', text))
    const cancel = action('Отмена', () => finish(null))
    if (discard) action(discard, () => finish('discard'), 'danger')
    action(ok, () => finish('ok'), 'primary')
    return cancel
  })
}

export function stats(node, changes) {
  const added = changes.reduce((sum, change) => sum + change.added, 0)
  const removed = changes.reduce((sum, change) => sum + change.removed, 0)
  node.replaceChildren(el('span', 'added', `+${added}`), el('span', 'removed', `−${removed}`))
  node.setAttribute('aria-label', `Добавлено строк: ${added}. Удалено строк: ${removed}.`)
}

const verificationLabels = new Map([
  ['passed', 'Проверки пройдены'],
  ['failed', 'Проверки не пройдены'],
  ['stale', 'Результат проверки устарел'],
  ['not_run', 'Проверки не запускались'],
  ['disabled', 'Проверки отключены']
])

function showChecks({ passed, failed, stale, regressions, items }) {
  return modal('Результаты проверок', ({ content }) => {
    const summary = el('div', 'check-summary')
    const failures = el('span', 'failed', `Не пройдено: ${failed}`)
    failures.append(el('span', 'muted', ` (из них регрессий: ${regressions})`))
    summary.append(el('span', 'passed', `Пройдено: ${passed}`), failures, el('span', 'stale', `Устарело: ${stale}`))
    content.append(summary)
    const total = passed + failed + stale
    const previews = items.slice(0, 6)
    if (previews.length < total) content.append(el('p', 'muted', `Показано проверок: ${previews.length} из ${total}`))

    const labels = { passed: 'Пройдена', failed: 'Не пройдена', stale: 'Устарела — после правок не повторялась' }
    for (const [index, { status, regression, passed_before_edits: before, code, output }] of previews.entries()) {
      const item = el('section', 'check-item')
      let label = labels[status]
      if (status === 'failed' && regression) {
        label += ' · Регрессия'
        if (typeof before === 'boolean') {
          const when = before ? 'до правок' : 'только в более раннем черновике'
          label += `: проверка проходила ${when}`
        }
      }
      item.append(el('h3', status, `${index + 1}. ${label}`), el('pre', '', code))
      if (status === 'failed') {
        item.append(el('div', 'muted', 'Вывод'), el('pre', 'check-output', output || 'Нет вывода.'))
      }
      content.append(item)
    }
    return content
  })
}

export function verificationLabel(status, checks) {
  const label = verificationLabels.get(status) || 'Нет данных о проверках'
  const className = `verification ${verificationLabels.has(status) ? status : 'muted'}`
  if (!checks?.items?.length) return el('span', className, label)
  const details = button(`${label}. Показать код и результаты проверок`, () => showChecks(checks), className)
  details.setAttribute('aria-haspopup', 'dialog')
  details.append(label, icon('ChevronRight'))
  return details
}
