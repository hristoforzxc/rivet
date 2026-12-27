import { $, button, el, fileIcon, icon, modal } from './ui.js'
import { basename, directoryTree, newFileError, quickFiles } from './project.js'

export function chooseFile(files) {
  return modal('Найти файл', ({ content, finish }) => {
    const input = el('input', 'file-query')
    input.placeholder = 'Введите имя или часть пути…'
    input.setAttribute('aria-label', 'Имя файла')
    input.setAttribute('autocomplete', 'off')
    const list = el('div', 'matches')
    content.append(input, list)
    let paths, index
    function highlight(next) {
      list.children[index]?.classList.remove('selected')
      index = next
      const row = list.children[next]
      row?.classList.add('selected')
      row?.scrollIntoView({ block: 'nearest' })
    }
    function search() {
      paths = quickFiles(files, input.value)
      list.replaceChildren()
      if (!paths.length) {
        list.append(el('p', 'muted', files.length ? 'Ничего не найдено' : 'В проекте нет файлов'))
        return
      }
      for (const path of paths) {
        const row = button(path, () => finish(path), 'match')
        row.append(fileIcon(path), el('span', '', path))
        list.append(row)
      }
      highlight(0)
    }
    input.oninput = search
    input.onkeydown = event => {
      if (!paths.length || event.isComposing) return
      if (event.key === 'Enter') return finish(paths[index])
      if (!['ArrowDown', 'ArrowUp'].includes(event.key)) return
      event.preventDefault()
      highlight((index + (event.key === 'ArrowUp' ? -1 : 1) + paths.length) % paths.length)
    }
    search()
    return input
  })
}

export function createFile(folder, files, documents, directory) {
  return modal(folder ? 'Новая папка' : 'Новый файл', ({ content, action, finish }) => {
    const group = el('div', 'fields'), error = el('p', 'validation')
    error.setAttribute('role', 'alert')
    function field(name, example, value) {
      const label = el('label', '', name), input = el('input')
      input.placeholder = example
      input.value = value
      input.autocomplete = 'off'
      input.spellcheck = false
      label.append(input)
      group.append(label)
      return input
    }
    const prefix = directory ? `${directory}/` : ''
    const dir = folder ? field('Путь к папке', 'src', prefix) : null
    const file = field(folder ? 'Первый файл в папке' : 'Путь от корня проекта', folder ? 'main.py' : 'src/main.py', folder ? '' : prefix)
    content.append(group, error)
    const clean = value => value.trim().replaceAll('\\', '/')
    const submit = () => {
      const path = (dir ? `${clean(dir.value).replace(/\/$/, '')}/` : '') + clean(file.value)
      error.textContent = newFileError(path, files, documents)
      if (!error.textContent) finish(path)
    }
    group.onkeydown = event => {
      if (event.key !== 'Enter' || event.isComposing) return
      if (event.target === dir) file.focus()
      else submit()
    }
    action('Отмена', () => finish(null))
    action('Создать', submit, 'primary')
    return dir || file
  })
}

export class Navigation {
  constructor(open, close) {
    this.open = open
    this.close = close
    this.reset()
    $('tree').onkeydown = event => {
      const rows = [...$('tree').querySelectorAll('button')]
      const { target, key } = event
      const index = rows.indexOf(target)
      if (index < 0) return
      if (['ArrowDown', 'ArrowUp'].includes(key)) {
        event.preventDefault()
        rows[index + (key === 'ArrowUp' ? -1 : 1)]?.focus()
      } else if (key === 'ArrowLeft') {
        if (target.getAttribute('aria-expanded') === 'true') target.click()
        else rows.slice(0, index).reverse().find(row => row.dataset.depth < +target.dataset.depth)?.focus()
      } else if (key === 'ArrowRight' && target.hasAttribute('aria-expanded')) {
        if (target.getAttribute('aria-expanded') === 'false') target.click()
        else rows[index + 1]?.focus()
      }
    }
    $('tabs').onwheel = event => {
      if (event.deltaY && !event.deltaX) $('tabs').scrollLeft += event.deltaY
    }
  }
  reset() {
    this.directory = ''
    this.expanded = new Set([''])
  }
  files(state, documents, active, reveal = false) {
    const nav = $('tree')
    const selected = document.activeElement
    const treeFocus = nav.contains(selected) ? selected.dataset.path : null
    const rows = document.createDocumentFragment()
    const pending = new Set(state.changes.map(change => change.path))
    if (reveal && active) {
      let folder = ''
      this.expanded.add(folder)
      for (const dir of active.path.split('/').slice(0, -1)) {
        folder = folder ? `${folder}/${dir}` : dir
        this.expanded.add(folder)
      }
      this.directory = folder
    }
    let focused, current
    const append = (row, path, depth) => {
      row.dataset.path = path
      row.dataset.depth = depth
      row.style.setProperty('--level', depth)
      if (path === treeFocus) focused = row
      rows.append(row)
    }
    const render = (dir, depth) => {
      const expanded = this.expanded.has(dir.path)
      const folder = button(dir.path || state.root, () => {
        if (expanded) this.expanded.delete(dir.path)
        else this.expanded.add(dir.path)
        this.directory = expanded ? dir.path.split('/').slice(0, -1).join('/') : dir.path
        this.files(state, documents, active)
      }, 'tree-row folder')
      const name = basename(dir.path) || state.project
      folder.setAttribute('aria-expanded', String(expanded))
      folder.setAttribute('aria-label', name)
      folder.append(icon(expanded ? 'ChevronDown' : 'ChevronRight'),
        icon(expanded ? 'FolderOpen' : 'Folder', 'folder-icon'), el('span', 'filename', name))
      append(folder, dir.path, depth)
      if (!expanded) return
      for (const child of dir.folders.values()) render(child, depth + 1)
      for (const path of dir.files) {
        const row = button(path, () => this.open(path), 'tree-row file')
        row.append(fileIcon(path), el('span', 'filename', basename(path)))
        if (active?.path === path) {
          current = row
          row.setAttribute('aria-current', 'true')
        }
        if (documents.get(path)?.dirty) row.append(el('span', 'unsaved'))
        if (pending.has(path)) row.append(icon('FileDiff', 'staged'))
        append(row, path, depth + 1)
      }
    }
    render(directoryTree(state.files), 0)
    if (!state.files.length && this.expanded.has('')) rows.append(el('p', 'no-files', 'В папке нет доступных файлов'))
    nav.replaceChildren(rows)
    if (reveal) current?.scrollIntoView({ block: 'nearest' })
    else focused?.focus({ preventScroll: true })
  }
  tabs(state, documents, active) {
    const tabs = $('tabs')
    tabs.replaceChildren()
    const all = [...documents.keys()]
    let selected
    for (const doc of documents.values()) {
      const { path, dirty } = doc
      const tab = el('div', 'tab')
      const select = button(path, () => this.open(path), 'tab-select')
      select.setAttribute('role', 'tab')
      select.setAttribute('aria-selected', String(doc === active))
      select.setAttribute('aria-controls', 'editor')
      const label = all.some(other => other !== path && basename(path) === basename(other)) ? path : basename(path)
      select.append(fileIcon(path), el('span', 'filename', label))
      const close = button(`Закрыть ${path}`, () => this.close(path), 'icon tab-close')
      close.append(icon('X'))
      if (dirty) {
        close.append(el('span', 'unsaved'))
        select.setAttribute('aria-label', `${path}, есть несохранённые изменения`)
      }
      tab.append(select, close)
      tab.onauxclick = event => { if (event.button === 1) this.close(path) }
      select.onkeydown = event => {
        if (event.key === 'Delete') this.close(path)
        if (['ArrowRight', 'ArrowLeft'].includes(event.key)) {
          const step = event.key === 'ArrowRight' ? 1 : -1
          this.open(all[(all.indexOf(path) + step + all.length) % all.length])
        }
      }
      tabs.append(tab)
      if (doc === active) selected = tab
    }
    selected?.scrollIntoView({ block: 'nearest', inline: 'nearest' })
    $('crumb-bar').hidden = !active
    if (!active) return
    const crumbs = $('crumbs')
    crumbs.replaceChildren(el('span', '', state.project))
    const parts = active.path.split('/')
    parts.forEach((part, index) => {
      crumbs.append(icon('ChevronRight'))
      if (index === parts.length - 1) crumbs.append(fileIcon(active.path))
      crumbs.append(el('span', '', part))
    })
    crumbs.title = active.path
  }
}
