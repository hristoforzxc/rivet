import { $, icon } from './ui.js'

const panes = ['files', 'panel']
const sizes = {}
const clamp = (n, min, max) => Math.round(Math.max(min, Math.min(n, max)))
const narrow = () => innerWidth < 990
export const inTask = () => document.body.dataset.view === 'task'
let expanded = false
let filesVisible = !narrow()

function resize() {
  const task = inTask()
  const split = !$('panel').hidden
  $('agent').hidden = !task || (split && narrow())
  $('center').hidden = task && !split
  $('files').hidden = task || !filesVisible
  $('toggle-agent').setAttribute('aria-pressed', String(task && !$('agent').hidden))
  $('view-code').setAttribute('aria-pressed', String(!task))
  $('expand-panel').hidden = task
  for (const id of panes) {
    const button = $(`toggle-${id}`)
    button.setAttribute('aria-pressed', String(!$(id).hidden))
    button.setAttribute('aria-expanded', String(!$(id).hidden))
  }
  const visible = !task && narrow() && filesVisible
  $('backdrop').hidden = !visible
  $('center').inert = visible
  if (task) return
  const h = $('center').clientHeight
  const large = $('panel').dataset.mode === 'changes'
  const maxHeight = h - $('tabs').parentElement.offsetHeight
  const panelHeight = large ? sizes.changes ?? h * .49 : sizes.panel ?? Math.min(280, h * .52)
  const minHeight = Math.min(104, Math.max(0, maxHeight - 38))
  const left = clamp(sizes.files ?? innerWidth * .17, 194, Math.min(425, innerWidth * .32))
  const limits = {
    files: [left, 194, Math.min(425, innerWidth * .32)],
    panel: [expanded ? maxHeight : clamp(panelHeight, minHeight, h - 145), minHeight, maxHeight]
  }
  for (const id of panes) {
    const [value, min, max] = limits[id]
    const node = $(id)
    node.style[id === 'panel' ? 'height' : 'width'] = `${value}px`
    const separator = node.querySelector('.splitter')
    separator.setAttribute('aria-valuenow', value)
    separator.setAttribute('aria-valuemin', min)
    separator.setAttribute('aria-valuemax', Math.round(max))
  }
}

export function taskView() {
  if (expanded) maximize(false)
  if (narrow()) filesVisible = false
  if (!inTask() || narrow()) $('panel').hidden = true
  document.body.dataset.view = 'task'
  resize()
}

export function toggle(id) {
  if (id === 'files') {
    const show = $('files').hidden
    restoreEditor()
    filesVisible = show
  } else {
    if (expanded) maximize(false)
    $('panel').hidden = !$('panel').hidden
    if (narrow()) filesVisible = false
  }
  resize()
}

export function hideDrawers() {
  if (narrow() && filesVisible) {
    filesVisible = false
    resize()
  }
}

export function panel(mode) {
  hideDrawers()
  $('panel').dataset.mode = mode
  for (const key of ['output', 'changes']) {
    $(key).hidden = key !== mode
    $(`${key}-tab`).setAttribute('aria-pressed', String(key === mode))
  }
  $('panel').hidden = false
  resize()
}

function maximize(flag) {
  expanded = flag
  const button = $('expand-panel')
  button.replaceChildren(icon(flag ? 'Minimize2' : 'Maximize2'))
  button.title = flag ? 'Восстановить размер панели' : 'Увеличить панель'
  button.setAttribute('aria-label', button.title)
  button.setAttribute('aria-pressed', String(flag))
  $('center').classList.toggle('maximized', flag)
  resize()
}

export function restoreEditor() {
  document.body.dataset.view = 'code'
  if (expanded) maximize(false)
  resize()
}

for (const id of panes) {
  const separator = $(id).querySelector('.splitter')
  const horizontal = id === 'panel'
  const axis = horizontal ? 'clientY' : 'clientX'
  const sign = id === 'files' ? 1 : -1
  const size = () => $(id)[horizontal ? 'offsetHeight' : 'offsetWidth']
  function set(value) {
    sizes[horizontal && $('panel').dataset.mode === 'changes' ? 'changes' : id] = value
    if (horizontal && expanded) maximize(false)
    else resize()
  }
  separator.title = 'Изменить размер: перетащите или используйте стрелки. Двойной щелчок — сброс.'
  separator.ondblclick = () => set(null)
  separator.onpointerdown = event => {
    if (event.button !== 0) return
    event.preventDefault()
    separator.setPointerCapture(event.pointerId)
    const start = event[axis], initial = size()
    separator.onpointermove = e => set(initial + sign * (e[axis] - start))
    separator.classList.add('dragging')
  }
  separator.onlostpointercapture = () => {
    separator.onpointermove = null
    separator.classList.remove('dragging')
  }
  separator.onkeydown = event => {
    const arrows = horizontal ? ['ArrowUp', 'ArrowDown'] : ['ArrowLeft', 'ArrowRight']
    if (event.key === 'Enter') set(null)
    if (!arrows.includes(event.key)) return
    event.preventDefault()
    set(size() + (event.key === arrows[0] ? -1 : 1) * sign * 20)
  }
  $(`toggle-${id}`).onclick = () => toggle(id)
}

matchMedia('(min-width:990px)').addEventListener('change', e => { filesVisible = e.matches; resize() })
window.addEventListener('resize', resize)
$('backdrop').onclick = hideDrawers
$('expand-panel').onclick = () => maximize(!expanded)
$('close-panel').onclick = () => {
  toggle('panel')
  if (inTask()) ($('review-link').hidden ? $('prompt') : $('review-link')).focus()
  else $('toggle-panel').focus()
}
$('changes-tab').onclick = () => panel('changes')
$('output-tab').onclick = () => panel('output')
resize()
