import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { ArrowDown } from 'lucide-react'
import { api, ApiError } from './api/client'
import type { Session } from './useRuns'
import type { Message, Page } from './api/types'
import { Problem } from './Problem'
import { Answer } from './Answer'
import styles from './App.module.css'

interface Props {
  id: string
  title?: string
  watch: (chat: string, run: string) => void
  session?: Session
  question?: string
  busy: boolean
  retry: (runId: string) => void
}

function text(message: Message, session?: Session) {
  if (message.content) return message.content
  if (message.status === 'failed') {
    if (session?.run?.stop_reason === 'INTERRUPTED') return 'Lượt xử lý bị gián đoạn.'
    if (session?.run?.stop_reason === 'TIMEOUT') return 'Đã hết thời gian xử lý.'
    if (session?.run?.stop_reason === 'QUEUE_TIMEOUT') return 'Đã hết thời gian chờ.'
    return session?.run?.error?.message ?? 'Không thể hoàn tất câu trả lời.'
  }
  if (message.status === 'cancelled') return 'Đã dừng'
  if (session?.stopping) return 'Đang dừng…'
  if (session?.run?.progress) return session.run.progress.message
  return message.status === 'queued' ? 'Đang chờ xử lý…' : 'Đang xử lý…'
}

function visibleMessages(items: Message[], session?: Session) {
  const run = session?.run
  let messages = items
  if (run && session?.question && !items.some(item => item.id === run.user_message_id)) {
    const question: Message = {
      id: run.user_message_id, conversation_id: session.chat, role: 'user',
      content: session.question, status: 'accepted', created_at: run.created_at,
      run_id: null, in_reply_to_message_id: null, sources: [], answer_status: null, supersedes_message_id: null,
    }
    messages = [...items, question]
  }
  if (run && session) {
    const previous = messages.find(m => m.id === run.assistant_message_id)
    const answer = run.result ?? session.answer ?? {
      id: run.assistant_message_id, conversation_id: session.chat, role: 'assistant' as const,
      content: null, created_at: run.created_at, run_id: run.id, status: run.status,
      in_reply_to_message_id: run.user_message_id, sources: [], answer_status: run.answer_status,
      supersedes_message_id: run.retry_of_run_id
        ? messages.find(m => m.run_id === run.retry_of_run_id)?.id ?? null : null,
    }
    if (previous) {
      if (run.result || session.answer || !previous.content) {
        messages = messages.map(m => m.id === previous.id ? { ...previous, ...answer } : m)
      }
    } else if (!session.finished || session.question || run.result) {
      messages = [...messages, answer]
    }
  }
  const replaced = new Set(messages.map(item => item.supersedes_message_id))
  return messages.filter(item => !replaced.has(item.id))
}

export function History({ id, title, session, question, busy, watch, retry }: Props) {
  const [failure, setFailure] = useState<Session>()
  const [initialTitle, setTitle] = useState('')
  const [page, setPage] = useState<Page<Message>>()
  const [error, setError] = useState<unknown>()
  const [olderError, setOlderError] = useState(false)
  const [attempt, setAttempt] = useState(0)
  const [unread, setUnread] = useState(false)
  const list = useRef<HTMLDivElement>(null)
  const request = useRef<AbortController | null>(null)
  const loadingOlder = useRef(false)
  const anchor = useRef<{ element: HTMLElement; top: number } | null>(null)
  const nearEnd = useRef(true)
  const lastMessage = useRef<string | undefined>(undefined)
  const readingAnswer = useRef<string | undefined>(undefined)
  const persisted = page?.items ?? []
  const run = session?.run
  const hasNewerRun = session?.finished && run && persisted.some(item =>
    item.role === 'assistant' && item.created_at > run.created_at && item.id !== run.assistant_message_id)
  const items = visibleMessages(persisted, hasNewerRun ? undefined : session)
  const latest = items.at(-1)

  useEffect(() => {
    const controller = new AbortController()
    request.current = controller
    const { signal } = controller
    setError(undefined)
    setOlderError(false)
    loadingOlder.current = false
    anchor.current = null

    async function load() {
      const conversation = await api.conversation(id, signal)
      const messages = await api.messages(id, undefined, signal)
      if (signal.aborted) return
      setTitle(conversation.title)
      setPage(old => {
        if (!old || !old.items.length) return messages
        const updated = new Map(messages.items.map(item => [item.id, item]))
        const ids = new Set(old.items.map(item => item.id))
        return { ...old, items: [
          ...old.items.map(item => updated.get(item.id) ?? item),
          ...messages.items.filter(item => !ids.has(item.id)),
        ] }
      })
      if (conversation.active_run_id) watch(id, conversation.active_run_id)
      const last = messages.items.at(-1)
      if (last?.status === 'failed' && last.run_id && last.run_id !== session?.id) {
        const snapshot = await api.run(last.run_id, signal).catch(() => undefined)
        if (!signal.aborted && snapshot) setFailure({ chat: id, id: snapshot.id, run: snapshot })
      }
    }
    load().catch(err => { if (!signal.aborted) setError(err) })
    return () => controller.abort()
  }, [id, attempt, watch, session?.id, session?.finished])

  async function older() {
    const signal = request.current?.signal
    if (!signal || !page?.next_cursor || !page.has_more || loadingOlder.current) return
    loadingOlder.current = true
    setOlderError(false)
    try {
      const next = await api.messages(id, page.next_cursor, signal)
      if (signal.aborted) return
      const panel = list.current!
      const first = Array.from(panel.querySelectorAll('article')).find(item =>
        item.getBoundingClientRect().bottom > panel.getBoundingClientRect().top)
      if (first) anchor.current = { element: first, top: first.getBoundingClientRect().top }
      setPage(old => {
        if (!old) return next
        const ids = new Set(old.items.map(item => item.id))
        return { ...next, items: [...next.items.filter(item => !ids.has(item.id)), ...old.items] }
      })
    } catch (err) {
      if (signal.aborted) return
      if (err instanceof ApiError && err.code === 'INVALID_CURSOR') {
        setPage(undefined)
        setAttempt(n => n + 1)
      }
      else setOlderError(true)
    } finally {
      if (!signal.aborted) loadingOlder.current = false
    }
  }

  useLayoutEffect(() => {
    const panel = list.current
    if (!panel) return
    const newest = question ?? (latest ? latest.id + ':' + latest.content + ':' + latest.status : undefined)
    const changed = lastMessage.current !== newest
    lastMessage.current = newest
    const answerId = latest?.role === 'assistant' && latest.content ? latest.id : undefined
    if (anchor.current) {
      const { element, top } = anchor.current
      panel.scrollTop += element.getBoundingClientRect().top - top
      anchor.current = null
    } else if (nearEnd.current && changed) {
      const article = panel.lastElementChild
      if (answerId && article && article.clientHeight > panel.clientHeight) {
        panel.scrollTop += article.getBoundingClientRect().top - panel.getBoundingClientRect().top
        readingAnswer.current = answerId
      } else {
        panel.scrollTop = panel.scrollHeight
        readingAnswer.current = undefined
      }
    } else if (!nearEnd.current && changed && (!answerId || readingAnswer.current !== answerId)) {
      setUnread(true)
    }
  }, [page, session, question])

  if (error) return <Problem error={error} retry={() => setAttempt(n => n + 1)} />
  if (!page && !session?.question) return <p role="status" className={styles.loading}>Đang tải cuộc trò chuyện…</p>
  return <section className={styles.history}>
    <h1>{title ?? (initialTitle || session?.question?.slice(0, 100))}</h1>
    <div className={styles.messages} ref={list} aria-label="Lịch sử tin nhắn" tabIndex={0}
      onScroll={e => {
        const panel = e.currentTarget
        nearEnd.current = panel.scrollHeight - panel.scrollTop - panel.clientHeight <= 80
        if (nearEnd.current) {
          setUnread(false)
          readingAnswer.current = undefined
        }
        if (panel.scrollTop < 100 && !olderError) void older()
      }}>
      {page?.has_more && <button onClick={older}>{olderError ? 'Thử tải lại tin cũ' : 'Tải tin cũ'}</button>}
      {!items.length && !question && <p className={styles.loading}>Chưa có tin nhắn.</p>}
      {items.map(message => <article key={message.id} data-role={message.role}>
        <strong>{message.role === 'user' ? 'Bạn' : 'TrafficRAG'}</strong>
        {message.answer_status === 'insufficient_evidence' && <span className={styles.answerLabel}>Chưa đủ căn cứ</span>}
        {message.answer_status === 'clarification_required' && <span className={styles.answerLabel}>Cần làm rõ</span>}
        <div aria-live={message === latest && message.role === 'assistant' ? 'polite' : undefined}>
          {message.role === 'assistant' && message.content && message.status === 'completed'
            ? <Answer message={message} />
            : text(message, session?.run?.assistant_message_id === message.id ? session
              : failure?.run?.assistant_message_id === message.id ? failure : undefined)}
        </div>
        {message === latest && message.run_id && ['failed', 'cancelled'].includes(message.status) &&
          <button disabled={busy} onClick={() => retry(message.run_id!)}>Thử lại</button>}
      </article>)}
      {question && <article data-role="user"><strong>Bạn</strong>{question}<div role="status">Đang gửi…</div></article>}
    </div>
    {unread && <button className={styles.jump} onClick={() => {
      const panel = list.current!
      panel.scrollTop = panel.scrollHeight
      setUnread(false)
    }}><ArrowDown size={16} />Xuống tin mới nhất</button>}
  </section>
}
