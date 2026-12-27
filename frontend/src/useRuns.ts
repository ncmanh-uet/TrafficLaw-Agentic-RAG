import { useCallback, useEffect, useRef, useState } from 'react'
import { api, ApiError } from './api/client'
import { runTransport, terminal } from './api/stream'
import type { Message, Run, RunEvent } from './api/types'

export interface Session {
  chat: string
  id: string
  run?: Run
  question?: string
  answer?: Message
  stopping?: boolean
  error?: string
  finished?: boolean
}

export function useRuns(refresh: () => void) {
  const [sessions, setSessions] = useState<Record<string, Session>>({})
  const current = useRef<Session | null>(null)
  const observer = useRef<AbortController | null>(null)
  const ended = useRef(new Set<string>())

  const publish = useCallback((session: Session) => {
    current.current = session.finished ? null : session
    setSessions(old => ({ ...old, [session.chat]: session }))
  }, [])

  const finish = useCallback((id: string, run?: Run) => {
    const session = current.current
    if (session?.id !== id) return
    ended.current.add(id)
    observer.current?.abort()
    publish({ ...session, run, finished: true, stopping: false, error: undefined })
    refresh()
  }, [publish, refresh])

  const track = useCallback(async (chat: string, id: string, created?: Run, question?: string) => {
    if (ended.current.has(id) || (!created && current.current?.id === id)) return
    if (current.current && !created) return
    if (current.current && current.current.id !== id) finish(current.current.id)
    observer.current?.abort()
    const controller = new AbortController()
    observer.current = controller
    const { signal } = controller
    publish({ chat, id, run: created, question })
    const onEvent = (event: RunEvent) => {
      const session = current.current
      if (signal.aborted || session?.id !== id || !session.run) return
      const { status, progress, message } = event.data
      if (message && message.conversation_id !== chat) return
      publish({ ...session, answer: message ?? session.answer, run: {
        ...session.run, status: status ?? session.run.status,
        progress: progress ?? session.run.progress,
      } })
    }
    try {
      const run = created ?? await api.run(id, signal)
      if (signal.aborted || current.current?.id !== id) return
      if (run.id !== id || (run.conversation_id && run.conversation_id !== chat)) {
        throw new Error('Lượt chạy không khớp với hội thoại.')
      }
      if (terminal(run)) { finish(id, run); return }
      publish({ ...current.current, run })
      const result = created
        ? await runTransport.execute(run, onEvent)
        : await runTransport.observe(run, onEvent, signal)
      if (!signal.aborted) finish(id, result)
    } catch (error) {
      if (signal.aborted || current.current?.id !== id) return
      if (error instanceof ApiError && error.status === 404) finish(id)
      else publish({ ...current.current, error: 'Kết nối bị gián đoạn. Hãy tải lại trạng thái.' })
    }
  }, [finish, publish])

  const watch = useCallback((chat: string, id: string) => {
    void track(chat, id)
  }, [track])

  function reload() {
    const session = current.current
    if (!session || session.stopping) return
    current.current = null
    void track(session.chat, session.id, undefined, session.question)
  }

  async function stop() {
    const session = current.current
    if (!session || session.stopping || session.error) return
    const { id } = session
    publish({ ...session, stopping: true })
    try {
      const result = await api.cancel(id).catch(() => api.run(id))
      if (current.current?.id !== id) return
      if (terminal(result)) finish(id, result)
      else publish({ ...current.current, run: result, stopping: false })
    } catch {
      if (current.current?.id === id) {
        publish({ ...current.current, stopping: false, error: 'Chưa xác nhận được trạng thái dừng.' })
      }
    }
  }

  function forget(chat: string) {
    if (current.current?.chat === chat) finish(current.current.id)
    setSessions(old => {
      const next = { ...old }
      delete next[chat]
      return next
    })
  }

  useEffect(() => () => { observer.current?.abort() }, [])
  return { sessions, active: Object.values(sessions).find(item => !item.finished),
    watch, track, reload, stop, forget, isActive: () => Boolean(current.current) }
}
