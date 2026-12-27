import { $, el, button, icon, fileIcon, copy, modal, notice, verificationLabel } from './ui.js'
import { basename } from './project.js'
import { taskView } from './layout.js'

// Model text (including Markdown and code fences) is always inserted as text nodes.
function formatted(node, text) {
  for (const chunk of text.split(/(```[^\n]*\n[\s\S]*?```)/g)) {
    if (chunk.startsWith('```') && chunk.endsWith('```') && chunk.includes('\n')) {
      const offset = chunk.indexOf('\n')
      const code = chunk.slice(offset + 1, -3).replace(/\n$/, '')
      const toolbar = el('div', 'code-bar', chunk.slice(3, offset).trim() || 'Код')
      const copyCode = button('Копировать код', () => copy(code))
      copyCode.append(icon('Copy'))
      toolbar.append(copyCode)
      node.append(toolbar, el('pre', '', code))
      continue
    }
    const lines = chunk.trim().split('\n')
    lines.forEach((line, index) => {
      if (index) node.append(el('br'))
      const heading = /^#{1,6} /.test(line)
      const parent = heading ? el('strong') : node
      for (const piece of line.replace(/^#{1,6} /, '').split(/(`[^`]+`|\*\*.+?\*\*)/g)) {
        if (piece.length > 2 && piece.startsWith('`') && piece.endsWith('`')) parent.append(el('code', '', piece.slice(1, -1)))
        else if (piece.length > 4 && piece.startsWith('**') && piece.endsWith('**')) parent.append(el('strong', '', piece.slice(2, -2)))
        else parent.append(piece)
      }
      if (heading) node.append(parent)
    })
  }
}

const conversation = $('conversation'), messages = $('messages'), prompt = $('prompt')
const failedEvents = new Set(['error', 'check_failed', 'suite_failed', 'regression'])
const modeLabels = {
  off: 'Чтение и правки без выполнения Python',
  check: 'Агент может выполнять Python в копии проекта',
  suite: 'Python и тесты проекта в копии до и после правок'
}
const decisions = { pending: 'Ждёт решения', applied: 'Применено', discarded: 'Отклонено', undone: 'Запись отменена', answer: 'Без правок' }
const tools = { status: 'model', edit: 'edit', files: 'files', search: 'search', read: 'read', check: 'check',
  check_passed: 'check', check_failed: 'check', suite: 'unittest', suite_failed: 'unittest', suite_passed: 'unittest',
  observe: 'observe', challenge: 'check', review: 'review', consumer: 'observe', direct_review: 'review',
  regression_review: 'review', probe_skipped: 'review',
  regression: 'check', replay: 'replay', missing_file: 'files', error: 'error' }

function progressRow({ kind, text }) {
  const style = failedEvents.has(kind) ? 'failed' : kind.endsWith('_passed') ? 'passed' : ''
  const row = el('div', style)
  row.dataset.kind = kind
  row.append(el('code', '', tools[kind] || 'agent'), el('span', '', text))
  return row
}

function complete(activity, count) {
  if (!count) return activity.remove()
  activity.classList.add('complete')
  activity.firstElementChild.replaceChildren(icon('SquareTerminal'), el('span', '', 'Ход работы'),
    el('span', 'muted', `Событий: ${count}`), icon('ChevronDown'))
}

function suiteReport(suite) {
  const { ok, summary, location, output } = suite
  const count = summary ? ` · ${summary.run}` : ''
  const label = `unittest${count} · ${ok ? 'пройдены' : 'не пройдены'}`
  const report = button(label, () => modal('Тесты проекта при выполнении задачи', ({ content }) => {
    const details = el('section', 'check-item')
    details.append(el('h3', ok ? 'passed' : 'failed', label))
    if (location) details.append(el('p', '', `${location.path}:${location.line}`))
    details.append(el('pre', '', output || 'Нет вывода.'))
    content.append(details)
    return content
  }), `suite-report ${ok ? 'passed' : 'failed'}`)
  report.setAttribute('aria-haspopup', 'dialog')
  report.append(label, icon('ChevronRight'))
  return report
}
function follow(change, force = false) {
  const nearEnd = conversation.scrollHeight - conversation.clientHeight - conversation.scrollTop < 60
  change()
  if (force || nearEnd) conversation.scrollTop = conversation.scrollHeight
}

function message(role, content, context = null) {
  $('intro').hidden = true
  messages.hidden = false
  const isUser = role === 'user'
  const block = el('article', isUser ? 'from-user' : 'from-agent')
  const heading = el('div', 'author')
  if (!isUser) {
    const mark = el('img')
    mark.src = 'rivet.svg'
    mark.alt = ''
    heading.append(mark)
  }
  heading.append(isUser ? 'Задача' : 'Rivet')
  if (context) heading.append(el('span', 'attached', context))
  const body = el('div', 'message-text')
  if (isUser) body.textContent = content
  else formatted(body, content)
  block.append(heading, body)
  messages.append(block)
  return block
}

function replyStats(reply, { calls, input, output, elapsed, checks, verified, suite, decision, verification = verified === true ? 'passed' : null }) {
  const stats = el('div', 'model-stats')
  if (calls != null) {
    const timing = Number.isFinite(elapsed) ? `${elapsed.toLocaleString('ru-RU', { maximumFractionDigits: 1 })} с · ` : ''
    const total = input == null || output == null ? 'неизвестно' : (input + output).toLocaleString('ru-RU')
    const cost = el('span', 'cost', `${timing}Запросов: ${calls} · Токенов: ${total}`)
    cost.title = `Вход: ${input ?? 'неизвестно'}. Выход: ${output ?? 'неизвестно'}.`
    stats.append(cost)
  }
  stats.append(verificationLabel(verification, checks))
  if (suite) stats.append(suiteReport(suite))
  if (decision) stats.append(el('span', 'decision', decisions[decision]))
  reply.append(stats)
}

function grow() {
  prompt.style.height = 'auto'
  prompt.style.height = `${prompt.scrollHeight}px`
}

export class Agent {
  constructor(api, submit) {
    this.api = api
    this.include = false
    this.running = false
    this.history = []
    $('history').onclick = () => this.navigate()
    $('mode').onchange = () => this.buttons()
    $('context').onclick = () => {
      this.include = !this.include
      this.context(this.file)
      prompt.focus()
    }
    prompt.oninput = () => { grow(); this.buttons() }
    prompt.onkeydown = event => {
      if (event.key !== 'Enter' || event.shiftKey || event.isComposing || event.keyCode === 229) return
      event.preventDefault()
      if (!$('send').disabled) submit()
    }
    $('send').onclick = submit
    $('stop').onclick = $('cancel-job').onclick = () => this.stop()
    for (const name of ['explain', 'inspect', 'tests']) {
      $(name).onclick = () => {
        const what = !this.file || !this.include ? 'проект' : this.file.cursor.length ? 'выделенный код' : 'текущий файл'
        const suggestions = {
          explain: `Объясни, как работает ${what}. Опиши ключевые части и их связь.`,
          inspect: `Проверь ${what}. Найди воспроизводимую ошибку, исправь её и добавь тест на этот случай.`,
          tests: `Изучи ${what} и добавь тесты для основных и граничных случаев.`
        }
        prompt.value = [prompt.value.trim(), suggestions[name]].filter(Boolean).join('\n')
        this.focus()
        this.buttons()
      }
    }
  }
  focus(attach = false) {
    taskView()
    if (attach && this.file) {
      this.include = true
      this.context(this.file)
    }
    if (this.pending) $('review-link').focus()
    else prompt.focus()
    grow()
    if (this.running) conversation.scrollTop = conversation.scrollHeight
  }
  async navigate() {
    const tasks = [...messages.querySelectorAll('.from-user')]
    const id = await modal('Задачи сеанса', ({ content, finish }) => {
      const list = el('div', 'task-list')
      tasks.forEach((task, i) => {
        const title = task.querySelector('.message-text').textContent
        const entry = button(title, () => finish(i), 'task-entry')
        entry.append(el('span', 'muted', String(i + 1).padStart(2, '0')), el('span', '', title))
        list.append(entry)
      })
      content.append(list)
      return list.firstElementChild
    })
    if (id == null || !tasks[id]?.isConnected) return
    tasks[id].tabIndex = -1
    tasks[id].focus({ preventScroll: true })
    tasks[id].scrollIntoView({ block: 'start' })
  }
  reset() {
    this.history = []
    this.include = false
    this.label = null
    prompt.value = ''
    $('mode').value = 'off'
    grow()
    this.display([])
  }
  display(history, runs = []) {
    this.history = history
    this.replyId = null
    this.failedTurn = null
    follow(() => {
      messages.replaceChildren()
      $('intro').hidden = history.length > 0
      messages.hidden = !history.length
      const byIndex = new Map(runs.map(run => [run.index + 1, run]))
      for (const [index, entry] of history.entries()) {
        const run = byIndex.get(index)
        if (run?.events.length) {
          const activity = el('details', 'activity')
          activity.open = index === history.length - 1
          activity.append(el('summary'), ...run.events.map(progressRow))
          complete(activity, run.events.length)
          messages.append(activity)
        }
        const article = message(entry.role, entry.content)
        if (run) {
          article.dataset.run = run.id
          replyStats(article, run)
        }
      }
    }, true)
  }
  showFailure({ id, task, error, suite, check }, question, activity) {
    follow(() => {
      const user = question ?? message('user', task)
      const note = el('div', 'failed task-error', error)
      if (activity) activity.replaceWith(note)
      else messages.append(note)
      this.failedTurn = { id, user, note }
    }, !activity)
    if (!prompt.value) {
      prompt.value = task
      if (!question) $('mode').value = suite ? 'suite' : check ? 'check' : 'off'
      grow()
    }
  }
  clearFailure() {
    if (!this.failedTurn) return
    // Committed turns have activity and stats that aren't in the text-only history.
    this.failedTurn.user.remove()
    this.failedTurn.note.remove()
    this.failedTurn = null
    if (!messages.childElementCount) {
      messages.hidden = true
      $('intro').hidden = false
    }
  }
  sync({ history, changes, draftId, chatId, verification, checks, failedJob, activeJob, runs = [] }) {
    const same = history.length === this.history.length && history.every(({ role, content }, i) =>
      role === this.history[i].role && content === this.history[i].content)
    // A new chat can repeat the exact exchange. Failed attempts don't replace the last reply.
    const completed = !failedJob && !activeJob
    const replies = [...messages.querySelectorAll('.from-agent')]
    if (!same || (completed && this.replyId && this.replyId !== chatId) ||
        runs.some(run => replies[run.index / 2]?.dataset.run !== run.id)) this.display(history, runs)
    else for (const run of runs) {
      const reply = replies[run.index / 2]
      const decision = reply.querySelector('.decision')
      if (decision) decision.textContent = decisions[run.decision]
      else follow(() => {
        reply.querySelector('.model-stats')?.remove()
        replyStats(reply, run)
      })
    }
    if (completed) this.replyId = chatId
    if (this.failedTurn?.id !== failedJob?.id) {
      this.clearFailure()
      if (failedJob) this.showFailure(failedJob)
    }

    // Pending verification can change independently of the conversation.
    const reply = messages.lastElementChild
    if (!changes.length || !verification || !draftId || draftId !== chatId || !reply?.classList.contains('from-agent')) return
    const current = reply.querySelector('.model-stats .verification')
    // A status-only snapshot must not erase diagnostics already returned for this job.
    if (!checks && current?.matches('button') && current.classList.contains(verification)) return
    if (!current) follow(() => replyStats(reply, { verification, checks }))
    else {
      const label = verificationLabel(verification, checks)
      // Keep keyboard focus, but refresh the data behind an unchanged button.
      if (current.isEqualNode(label)) current.onclick = label.onclick
      else follow(() => current.replaceWith(label))
    }
  }
  context(file) {
    this.file = file
    const chip = $('context')
    chip.hidden = !file
    if (!file) { this.label = null; chip.title = ''; $('explain').querySelector('span').textContent = 'Разобрать проект'; return }
    const { start, end, length } = file.cursor
    const lines = length ? `:${start}${start === end ? '' : `–${end}`}` : ''
    const name = basename(file.path) + lines
    const title = `${this.include ? 'Убрать из контекста' : 'Добавить в контекст'}: ${file.path}${lines}`
    if (chip.title === title) return
    chip.title = title
    chip.setAttribute('aria-label', title)
    chip.setAttribute('aria-pressed', String(this.include))
    chip.replaceChildren(fileIcon(file.path), el('span', '', name), icon(this.include ? 'X' : 'Plus'))
    this.label = this.include ? name : null
    $('explain').querySelector('span').textContent = !this.include ? 'Разобрать проект' : length ? 'Объяснить выделение' : 'Объяснить код'
  }
  request(chatId) {
    const current = this.include && this.file
    return { task: prompt.value.trim(), chatId: chatId ?? null, active: current ? current.path : null,
      sourceVersion: current ? current.version : undefined,
      selection: current ? current.selection : '', check: $('mode').value !== 'off', suite: $('mode').value === 'suite' }
  }
  buttons(locked = this.locked, pending = this.pending, ready = this.ready) {
    this.locked = locked
    this.pending = pending
    this.ready = ready
    const blocked = locked || pending || !ready
    $('send').hidden = this.running
    $('send').disabled = blocked || this.running || !prompt.value.trim()
    $('mode').disabled = locked || pending
    $('mode-detail').textContent = modeLabels[$('mode').value]
    const tasks = messages.querySelectorAll('.from-user').length
    $('history').hidden = !tasks
    $('history').querySelector('span').textContent = `Задачи · ${tasks}`
    $('stop').hidden = $('cancel-job').hidden = !this.running
    $('stop').disabled = $('cancel-job').disabled = this.stopping
    $('clear-chat').disabled = locked || pending || (!messages.childElementCount && !prompt.value)
    $('composer-hint').textContent = this.stopping ? 'Останавливаем…' : this.running ? 'Агент работает' :
      pending ? 'Примените или отклоните правки' : ready === false ? 'Настройте подключение к Hollow' :
      'Enter ↵  ·  Shift+Enter — новая строка'
  }
  async stop() {
    if (!this.running || this.stopping) return
    this.stopping = true
    this.buttons()
    if (this.id) await this.cancel()
  }
  async cancel() {
    try { await this.api('cancel', { id: this.id }) }
    catch (error) {
      this.stopping = false
      this.buttons()
      notice(error.message, true)
    }
  }
  async ask(request, resume = false) {
    this.running = true
    // Show the running job's mode while the selector is locked. A local draft
    // in an observing tab must keep its own execution setting afterwards.
    const localMode = resume && prompt.value ? $('mode').value : null
    if (resume) $('mode').value = request.suite ? 'suite' : request.check ? 'check' : 'off'
    this.buttons()
    const label = resume ? null : this.label
    const activity = el('details', 'activity')
    activity.open = true
    const title = el('summary')
    const status = el('span', '', 'Начинаю работу…')
    title.append(icon('LoaderCircle', 'spin'), status, icon('ChevronDown'))
    activity.append(title)
    let question
    try {
      const { id } = resume ? request : await this.api('ask', request)
      this.id = id
      if (this.stopping) await this.cancel()
      if (!resume && prompt.value.trim() === request.task) prompt.value = ''
      grow()
      follow(() => {
        this.clearFailure()
        question = message('user', request.task, label)
        messages.append(activity)
      }, true)
      let count = 0, failures = 0
      while (true) {
        let job
        try {
          job = await this.api('job', { id })
          failures = 0
        } catch (error) {
          if (++failures > 3 || error.status) throw error
          status.classList.remove('failed')
          status.textContent = 'Восстанавливаю связь…'
          await new Promise(resolve => setTimeout(resolve, 1200))
          continue
        }
        follow(() => {
          for (const event of job.events.slice(count)) {
            const failed = failedEvents.has(event.kind)
            activity.append(progressRow(event))
            status.classList.toggle('failed', failed)
            status.textContent = event.text
          }
          count = job.events.length
        })
        if (!job.done) {
          await new Promise(resolve => setTimeout(resolve, 650))
          continue
        }
        if (job.error) throw new Error(job.error)
        const { answer } = job.result
        this.replyId = id
        this.history = [...this.history, { role: 'user', content: request.task }, { role: 'assistant', content: answer }]
        follow(() => {
          complete(activity, count)
          const reply = message('assistant', answer)
          reply.dataset.run = id
          replyStats(reply, job.result)
        })
        return
      }
    } catch (error) {
      if (!question) {
        if (!resume && !$('agent').hidden) prompt.focus()
        throw error
      }
      this.showFailure({ id: this.id, task: request.task, error: error.message }, question, activity)
    } finally {
      this.id = null
      this.running = this.stopping = false
      if (localMode !== null) $('mode').value = localMode
      this.buttons()
    }
  }
}
