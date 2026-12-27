import test from 'node:test'
import assert from 'node:assert/strict'
import { redo, undo } from '@codemirror/commands'
import { foldEffect, foldedRanges } from '@codemirror/language'
import { newFileError, review, quickFiles } from './project.js'
import { Document } from './editor.js'

test('review numbers both sides, skips file headers and retains header-like source', () => {
  const patch = '--- a/test\n+++ b/test\n@@ -2,2 +2,3 @@\n same\n--- old\n+++ new\n+more\n@@ -8 +9,0 @@\n-last\n'
  const { added, removed, rows } = review({ diff: patch })
  assert.deepEqual([added, removed], [2, 2])
  assert.deepEqual(rows.map(row => [row.left, row.right, row.text]), [
    ['', '', '@@ -2,2 +2,3 @@'], [2, 2, ' same'], [3, '', '--- old'],
    ['', 3, '+++ new'], ['', 4, '+more'], ['', '', '@@ -8 +9,0 @@'], [8, '', '-last']
  ])
})

test('quick open finds a Windows path and puts the exact file before partial matches', () => {
  const files = ['main.py.old', 'src/Main.py', 'lib/main.py', 'README.md']
  assert.deepEqual(quickFiles(files, 'SRC\\main'), ['src/Main.py'])
  assert.deepEqual(quickFiles(files, 'main.py'), ['src/Main.py', 'lib/main.py', 'main.py.old'])
  assert.deepEqual(files, ['main.py.old', 'src/Main.py', 'lib/main.py', 'README.md'])
})

test('new file cannot replace a dirty tab after external deletion and refresh', () => {
  const file = new Document('src/Main.py', {text: 'old', version: 'v1'})
  file.state = file.state.update({changes: {from: 3, insert: '!'}}).state
  const documents = new Map([[file.path, file]])
  const files = ['README.md']
  assert.ok(file.dirty)
  assert.ok(newFileError('src/Main.py', files, documents))
  assert.ok(newFileError('SRC/main.py', files, documents))
  assert.ok(newFileError('readme.md', files, documents))
  assert.equal(newFileError('src/other.py', files, documents), '')
  documents.clear()
  assert.equal(newFileError('src/Main.py', files, documents), '')
})

test('editing preserves Windows line endings and recognizes a reverted change', () => {
  const file = new Document('окно.py', {text: 'a\r\nb\r\n', version: 'v1'})
  file.state = file.state.update({changes: {from: 2, insert: 'x\n'}, selection: {anchor: 1, head: 5}}).state
  assert.equal(file.text, 'a\r\nx\r\nb\r\n')
  assert.equal(file.selection, '\r\nx\r\nb')
  assert.equal(file.dirty, true)
  file.state = file.state.update({changes: {from: 2, to: 4}}).state
  assert.equal(file.dirty, false)
})

test('mixed line endings survive edits, reverse selections and manual reverts', () => {
  const text = 'a\r\nbb\ncc\r\nd'
  const file = new Document('main.py', {text, version: 'v1'})
  assert.equal(file.text, text)
  assert.equal(file.eol, '\r\n')
  file.state = file.state.update({changes: {from: 2, to: 4, insert: 'x'}, selection: {anchor: 7, head: 2}}).state
  assert.equal(file.text, 'a\r\nx\ncc\r\nd')
  assert.equal(file.selection, 'x\ncc\r\n')
  assert.equal(file.eol, '\n')
  assert.ok(file.dirty)
  file.state = file.state.update({changes: {from: 2, to: 3, insert: 'bb'}}).state
  file.state = file.state.update({changes: {from: 4, to: 5}}).state
  file.state = file.state.update({changes: {from: 4, insert: '\n'}}).state
  assert.equal(file.text, text)
  assert.equal(file.dirty, false)
})

test('mixed endings follow untouched lines and survive save, undo and redo', () => {
  const text = 'a\nb\r\nc\nd'
  const file = new Document('main.py', {text, version: 'v1'})
  const dispatch = tr => { file.state = tr.state }
  dispatch(file.state.update({changes: {from: 0, insert: 'x\n'}}))
  assert.equal(file.text, 'x\na\nb\r\nc\nd')
  dispatch(file.state.update({changes: {from: 5, to: 6}}))
  assert.equal(file.text, 'x\na\nbc\nd')
  file.saved(file.state.doc, 'v2')
  assert.ok(undo({state: file.state, dispatch}))
  assert.equal(file.text, 'x\na\nb\r\nc\nd')
  assert.ok(file.dirty)
  assert.ok(undo({state: file.state, dispatch}))
  assert.equal(file.text, text)
  assert.ok(file.dirty)
  assert.ok(redo({state: file.state, dispatch}))
  assert.equal(file.text, 'x\na\nb\r\nc\nd')
  assert.ok(redo({state: file.state, dispatch}))
  assert.equal(file.text, 'x\na\nbc\nd')
  assert.equal(file.dirty, false)
})

test('a late save acknowledgment cannot mark a newer edit clean', () => {
  const file = new Document('main.py', {text: 'first', version: 'v1'})
  file.state = file.state.update({changes: {from: 5, insert: '!'}}).state
  const sent = file.state.doc
  file.state = file.state.update({changes: {from: 6, insert: '?'}}).state
  file.saved(sent, 'v2')
  assert.equal(file.version, 'v2')
  assert.equal(file.text, 'first!?')
  assert.equal(file.dirty, true)
})

test('a traceback jump reveals only the enclosing fold, preserving CRLF and other folds', () => {
  const text = 'def a():\r\n    x = 1\r\n    raise ValueError(x)\r\ndef b():\r\n    pass'
  const file = new Document('main.py', { text, version: 'v1' })
  const { doc } = file.state
  file.state = file.state.update({ effects: [
    foldEffect.of({ from: doc.line(1).to, to: doc.line(3).to }),
    foldEffect.of({ from: doc.line(4).to, to: doc.line(5).to })
  ] }).state
  assert.equal(foldedRanges(file.state).size, 2)
  file.state = file.state.update(file.lineTarget(3)).state
  assert.equal(foldedRanges(file.state).size, 1)
  assert.equal(foldedRanges(file.state).iter().from, doc.line(4).to)
  assert.equal(file.cursor.line, 3)
  assert.equal(file.dirty, false)
  assert.equal(file.text, text)
  for (const n of [0, -1, 6, 2.5, '2']) assert.throws(() => file.lineTarget(n))
})
