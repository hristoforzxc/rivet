export const basename = path => path.split('/').at(-1)
export const extension = path => basename(path).split('.').at(-1).toLowerCase()
export const isPython = path => /\.py$/i.test(path)

export function newFileError(path, files, documents) {
  if (path.split('/').some(part => !part || part === '.' || part === '..' || /[<>:"|?*]/.test(part))) {
    return 'Укажите относительный путь и имя файла.'
  }
  const target = path.toLowerCase()
  const samePath = name => name.toLowerCase() === target
  if (files.some(samePath)) return 'Такой файл уже существует.'
  // A dirty tab survives refresh even if its file was deleted on disk.
  if ([...documents.keys()].some(samePath)) return 'Файл с таким именем уже открыт.'
  return ''
}

export function quickFiles(files, input) {
  const query = input.trim().toLowerCase().replaceAll('\\', '/')
  if (!query) return files.slice(0, 100)
  const matches = []
  for (const path of files) {
    const lower = path.toLowerCase()
    if (!lower.includes(query)) continue
    const file = basename(lower)
    const rank = file === query ? 0 : file.startsWith(query) ? 1 : file.includes(query) ? 2 : 3
    matches.push({ path, rank })
  }
  return matches.sort((a, b) => a.rank - b.rank).slice(0, 100).map(item => item.path)
}

export function directoryTree(files) {
  const root = { path: '', folders: new Map(), files: [] }
  for (const path of files) {
    let dir = root
    for (const name of path.split('/').slice(0, -1)) {
      if (!dir.folders.has(name)) {
        dir.folders.set(name, {
          path: dir.path ? `${dir.path}/${name}` : name, folders: new Map(), files: []
        })
      }
      dir = dir.folders.get(name)
    }
    dir.files.push(path)
  }
  return root
}

// Header-looking code lines are still edits once a hunk has started.
export function review(change) {
  let left, right, added = 0, removed = 0
  const rows = []
  for (const text of change.diff.split(/\r?\n/)) {
    const hunk = /^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@/.exec(text)
    if (hunk) {
      left = Number(hunk[1])
      right = Number(hunk[2])
      rows.push({ left: '', right: '', text, kind: 'hunk' })
    } else if (left !== undefined && text) {
      if (text.startsWith('+')) {
        added++
        rows.push({ left: '', right: right++, text, kind: 'add' })
      } else if (text.startsWith('-')) {
        removed++
        rows.push({ left: left++, right: '', text, kind: 'remove' })
      } else if (text.startsWith(' ')) {
        rows.push({ left: left++, right: right++, text, kind: 'same' })
      } else {
        rows.push({ left: '', right: '', text, kind: 'note' })
      }
    }
  }
  return { ...change, added, removed, rows }
}
