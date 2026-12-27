import { useRef, useState } from 'react'
import { useLocation, useMatch, useNavigate } from 'react-router-dom'
import { api, ApiError } from './api/client'
import type { useRuns } from './useRuns'

interface Draft {
  text: string
  error?: string
  key?: string
  retryId?: string
  uncertainChat?: boolean
}

export function useComposer(runs: ReturnType<typeof useRuns>, refresh: () => void) {
  const location = useLocation()
  const navigate = useNavigate()
  const id = useMatch('/chat/:id')?.params.id
  const scope = id ?? location.key
  const route = useRef(location.key)
  route.current = location.key
  const [drafts, setDrafts] = useState<Record<string, Draft>>({})
  const [pending, setPending] = useState<{ scope: string; question?: string }>()
  const sending = useRef(false)
  const draft = drafts[scope] ?? { text: '' }
  const busy = Boolean(pending || runs.active)

  function change(text: string) {
    setDrafts(old => ({ ...old, [scope]: {
      text, uncertainChat: old[scope]?.uncertainChat,
      key: old[scope]?.retryId || old[scope]?.text.trim() === text.trim() ? old[scope]?.key : undefined,
      retryId: old[scope]?.retryId,
    } }))
  }

  const recover = Boolean(draft.key && runs.active?.chat === id && runs.active?.run?.status === 'queued')
  async function send(retryId?: string) {
    const content = draft.text.trim()
    if (sending.current || draft.uncertainChat) return
    if (runs.isActive() && !(recover && retryId === draft.retryId)) return
    if (!retryId && (!content || Array.from(content).length > 4000)) return
    sending.current = true
    setPending({ scope, question: retryId ? undefined : content })
    const key = draft.retryId === retryId && draft.key ? draft.key : crypto.randomUUID()
    let chat = id
    try {
      if (!chat) chat = (await api.createConversation()).id
      const run = retryId ? await api.retry(retryId, key) : await api.createRun(chat, content, key)
      if (run.conversation_id !== chat) throw new Error('Hội thoại không khớp.')
      void runs.track(chat, run.id, run, retryId ? undefined : content)
      setDrafts(old => ({ ...old, [scope]: { text: retryId ? draft.text : '' } }))
    } catch (err) {
      const failure = err instanceof ApiError ? err : undefined
      const uncertain = !failure || failure.status === 0 || failure.status >= 500
      const other = failure?.details
      if (failure?.code === 'ACTIVE_RUN_EXISTS' && other?.conversation_id && other.active_run_id) {
        runs.watch(other.conversation_id, other.active_run_id)
      }
      const error = !chat && uncertain
        ? 'Chưa xác nhận được việc tạo chat. Hãy kiểm tra danh sách hội thoại trước khi tạo lại.'
        : failure?.message ?? 'Không thể gửi yêu cầu. Vui lòng thử lại.'
      const saved = { text: draft.text, error, uncertainChat: !chat && uncertain,
        key: chat && uncertain ? key : undefined, retryId }
      setDrafts(old => ({ ...old, [chat ?? scope]: saved }))
    } finally {
      if (chat && !id && route.current === location.key) navigate('/chat/' + chat, { replace: true })
      refresh()
      sending.current = false
      setPending(undefined)
    }
  }

  return { draft, change, busy, recover, pending: pending?.scope === scope ? pending : undefined, send,
    confirmNew: () => setDrafts(old => ({ ...old, [scope]: { text: draft.text } })) }
}
