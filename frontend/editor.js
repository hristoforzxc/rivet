import { Compartment, EditorState, StateEffect, StateField, Text } from '@codemirror/state'
import {
  EditorView, keymap, lineNumbers, highlightActiveLine, highlightActiveLineGutter,
  drawSelection, rectangularSelection, dropCursor, highlightSpecialChars
} from '@codemirror/view'
import { defaultKeymap, history, historyKeymap, indentWithTab, invertedEffects } from '@codemirror/commands'
import {
  bracketMatching, foldGutter, foldKeymap, foldedRanges, unfoldEffect, indentOnInput, indentUnit, syntaxHighlighting,
  HighlightStyle, StreamLanguage
} from '@codemirror/language'
import { search, searchKeymap, openSearchPanel, gotoLine, highlightSelectionMatches } from '@codemirror/search'
import { autocompletion, closeBrackets, closeBracketsKeymap, completionKeymap } from '@codemirror/autocomplete'
import { tags as t } from '@lezer/highlight'
import { python } from '@codemirror/lang-python'
import { javascript } from '@codemirror/lang-javascript'
import { json } from '@codemirror/lang-json'
import { markdown } from '@codemirror/lang-markdown'
import { html } from '@codemirror/lang-html'
import { css } from '@codemirror/lang-css'
import { cpp } from '@codemirror/lang-cpp'
import { rust } from '@codemirror/lang-rust'
import { shell } from '@codemirror/legacy-modes/mode/shell'
import { powerShell } from '@codemirror/legacy-modes/mode/powershell'
import { toml } from '@codemirror/legacy-modes/mode/toml'
import { yaml } from '@codemirror/legacy-modes/mode/yaml'
import { go } from '@codemirror/legacy-modes/mode/go'
import { extension } from './project.js'

const languages = [
  ['py pyw pyi', 'Python', python],
  ['js cjs mjs jsx', 'JavaScript', () => javascript({ jsx: true })],
  ['ts tsx mts cts', 'TypeScript', () => javascript({ jsx: true, typescript: true })],
  ['json jsonl', 'JSON', json], ['md markdown', 'Markdown', markdown], ['html htm', 'HTML', html],
  ['css', 'CSS', css], ['c cpp cc h hpp cxx', 'C/C++', cpp], ['rs', 'Rust', rust],
  ['sh bash zsh', 'Shell', () => StreamLanguage.define(shell)],
  ['ps1 psm1', 'PowerShell', () => StreamLanguage.define(powerShell)],
  ['toml', 'TOML', () => StreamLanguage.define(toml)],
  ['yml yaml', 'YAML', () => StreamLanguage.define(yaml)],
  ['go', 'Go', () => StreamLanguage.define(go)]
]

const ru = EditorState.phrases.of({
  Find: 'Найти', Replace: 'Заменить', next: 'Далее', previous: 'Назад', all: 'Все',
  'match case': 'Регистр', regexp: 'Выражение', 'by word': 'Слово целиком',
  replace: 'Заменить', 'replace all': 'Заменить всё', close: 'Закрыть',
  'Go to line': 'Перейти к строке', go: 'Перейти', 'current match': 'Совпадение',
  'on line': 'в строке', 'Fold line': 'Свернуть строку', 'Unfold line': 'Развернуть строку',
  'Folded lines': 'Свёрнутые строки', 'Completions': 'Подсказки'
})

const colors = HighlightStyle.define([
  { tag: [t.comment, t.meta], color: '#8895a6', fontStyle: 'italic' },
  { tag: [t.keyword, t.modifier, t.operatorKeyword], color: '#d6a4f2' },
  { tag: [t.number, t.bool, t.null, t.atom, t.constant(t.name)], color: '#f5aa7f' },
  { tag: [t.string, t.special(t.string), t.regexp], color: '#a5d6a0' },
  { tag: [t.function(t.variableName), t.function(t.propertyName), t.labelName], color: '#89bffd' },
  { tag: [t.typeName, t.className, t.namespace, t.standard(t.name)], color: '#78d2c5' },
  { tag: [t.definition(t.variableName), t.definition(t.propertyName)], color: '#f2c789' },
  { tag: [t.propertyName, t.attributeName, t.self], color: '#a4caec' },
  { tag: [t.operator, t.punctuation, t.bracket], color: '#b6c4d5' },
  { tag: [t.tagName, t.escape, t.special(t.brace)], color: '#f09996' },
  { tag: [t.heading, t.strong], color: '#efc48a', fontWeight: 'bold' },
  { tag: t.emphasis, fontStyle: 'italic' }, { tag: t.link, textDecoration: 'underline' },
  { tag: t.invalid, color: '#ff8888' }
])

const lock = new Compartment(), wrap = new Compartment()
const common = [
  ru, EditorView.theme({}, { dark: true }), syntaxHighlighting(colors), history(),
  lineNumbers(), highlightActiveLineGutter(), highlightSpecialChars(), foldGutter(),
  drawSelection(), dropCursor(), rectangularSelection(), EditorState.allowMultipleSelections.of(true),
  EditorState.tabSize.of(4), indentOnInput(), bracketMatching(), closeBrackets(),
  autocompletion(), highlightActiveLine(), highlightSelectionMatches(), search({ top: true }),
  keymap.of([...closeBracketsKeymap, ...defaultKeymap, ...searchKeymap, ...historyKeymap,
    ...foldKeymap, ...completionKeymap, indentWithTab]), lock.of([]), wrap.of([])
]

// CodeMirror counts every break as one character. Only mixed files need a
// parallel string of separator indices, one per break, shared with undo history.
const separators = ['\n', '\r\n', '\r']
function mixedEndings(file, breaks) {
  const initial = breaks.map(eol => separators.indexOf(eol)).join('')
  const restore = StateEffect.define()
  return StateField.define({
    create: () => initial,
    update(value, tr) {
      if (!tr.docChanged) return value
      if (tr.newDoc.eq(file.baseline)) return file.savedEndings
      // In a grouped undo the oldest snapshot is the last inverse effect.
      const undo = tr.effects.findLast(effect => effect.is(restore))
      if (undo) return undo.value
      const doc = tr.startState.doc
      let result = '', offset = 0
      tr.changes.iterChanges((from, to, _fromB, _toB, inserted) => {
        const start = doc.lineAt(from).number - 1
        const end = doc.lineAt(to).number - 1
        const count = inserted.lines - 1, removed = end - start
        if (count === removed) return
        // Keep matching boundaries, and use the local style for new ones.
        result += value.slice(offset, Math.min(start + count, end))
        if (count > removed) result += (value[end] || value.at(-1) || initial[0]).repeat(count - removed)
        offset = end
      })
      return result + value.slice(offset)
    },
    provide: field => invertedEffects.of(tr => {
      const before = tr.startState.field(field)
      return tr.docChanged && before !== tr.state.field(field) ? [restore.of(before)] : []
    })
  })
}

export class Document {
  constructor(path, { text, version }) {
    const [, name, language] = languages.find(([ext]) => ext.split(' ').includes(extension(path))) ||
      ['', 'Текст', () => []]
    this.path = path
    this.language = name
    const breaks = text.match(/\r\n?|\n/g) || []
    this.defaultEol = breaks[0] || '\n'
    this.endingField = breaks.some(eol => eol !== this.defaultEol) ? mixedEndings(this, breaks) : null
    this.indent = ['JSON', 'HTML', 'CSS', 'JavaScript', 'TypeScript', 'YAML'].includes(name) ? 2 : 4
    this.state = EditorState.create({
      doc: Text.of(text.split(/\r\n?|\n/)),
      extensions: [common, this.endingField || [], language(), indentUnit.of(' '.repeat(this.indent)),
        // Removing tabindex before contenteditable is restored blurs a focused tab in Chrome.
        EditorView.contentAttributes.of({ 'aria-label': path, spellcheck: 'false', tabindex: '0' })]
    })
    this.saved(this.state.doc, version)
    this.top = this.left = 0
  }
  saved(doc, version, endings = this.endings) {
    this.version = version
    this.baseline = doc
    this.savedEndings = endings
  }
  get endings() { return this.endingField && this.state.field(this.endingField) }
  get eol() {
    const endings = this.endings
    if (!endings) return this.defaultEol
    const line = this.state.doc.lineAt(this.state.selection.main.head).number
    return separators[endings[line - 1] || endings.at(-1)]
  }
  slice(from, to) {
    const { doc } = this.state
    const endings = this.endings
    if (!endings) return doc.sliceString(from, to, this.defaultEol)
    let index = doc.lineAt(from).number - 1
    return doc.sliceString(from, to).replace(/\n/g, () => separators[endings[index++]])
  }
  get text() { return this.slice(0) }
  get dirty() { return !this.state.doc.eq(this.baseline) }
  lineTarget(number) {
    if (!Number.isInteger(number) || number < 1 || number > this.state.doc.lines) {
      throw new RangeError('Строка не найдена. Повторите тесты.')
    }
    const { from, to } = this.state.doc.line(number)
    const effects = []
    foldedRanges(this.state).between(from, to, (start, end) => {
      if (start < from && end >= from) effects.push(unfoldEffect.of({ from: start, to: end }))
    })
    effects.push(EditorView.scrollIntoView(from, { y: 'center' }))
    return { selection: { anchor: from }, effects }
  }
  get cursor() {
    const { doc, selection } = this.state
    const { from, to, head } = selection.main
    const line = doc.lineAt(head)
    return {
      line: line.number, column: head - line.from + 1, length: to - from,
      start: doc.lineAt(from).number, end: doc.lineAt(Math.max(from, to - 1)).number
    }
  }
  get selection() {
    const { from, to } = this.state.selection.main
    return this.slice(from, to)
  }
}

// Every tab owns its undo history, search and selection. Only the visible tab needs a view.
export class Editor {
  constructor(parent, update) {
    this.parent = parent
    this.update = update
    this.locked = this.wrapped = false
  }
  show(file) {
    if (this.file === file) return
    if (this.view) {
      this.file.top = this.view.scrollDOM.scrollTop
      this.file.left = this.view.scrollDOM.scrollLeft
    }
    this.file = file
    if (!file) {
      this.view?.destroy()
      this.view = null
      return
    }
    if (this.view) this.view.setState(file.state)
    else this.view = new EditorView({
      parent: this.parent, state: file.state,
      dispatchTransactions: (transactions, view) => {
        // Language commands and completions can dispatch edits even when the
        // view is read-only. Keep selections, folding and search available.
        if (view.state.readOnly && transactions.some(tr => tr.docChanged)) return
        view.update(transactions)
        this.file.state = view.state
        if (transactions.some(tr => tr.docChanged || tr.selection)) this.update()
      }
    })
    this.configure(this.locked, this.wrapped)
    this.restoreScroll = true
    this.view.requestMeasure({
      key: this,
      read: () => this.file,
      write: (current, view) => {
        if (this.restoreScroll && current === this.file) view.scrollDOM.scrollTo(current.left, current.top)
      }
    })
  }
  reveal(line) {
    // A pending tab restore must not scroll past the traceback target.
    this.restoreScroll = false
    this.view.dispatch(this.file.lineTarget(line))
  }
  configure(locked, wrapped = this.wrapped) {
    this.locked = locked
    this.wrapped = wrapped
    if (!this.view) return
    const changes = []
    if (this.view.state.readOnly !== locked) changes.push(lock.reconfigure(locked ? [
      EditorState.readOnly.of(true), EditorView.editable.of(false)
    ] : []))
    const hasWrap = wrap.get(this.view.state) === EditorView.lineWrapping
    if (hasWrap !== wrapped) changes.push(wrap.reconfigure(wrapped ? EditorView.lineWrapping : []))
    if (changes.length) this.view.dispatch({ effects: changes })
  }
  search() { if (this.view) openSearchPanel(this.view) }
  go() { if (this.view) gotoLine(this.view) }
  focus() { this.view?.focus() }
}
