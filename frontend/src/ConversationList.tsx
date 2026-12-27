import { useEffect, useRef, useState } from 'react'
import { NavLink, useMatch, useNavigate } from 'react-router-dom'
import { Ellipsis, Pencil, Trash2 } from 'lucide-react'
import { api, ApiError } from './api/client'
import type { Conversation, Page } from './api/types'
import styles from './App.module.css'

interface Props {
  revision: number
  refresh: () => void
  onSelect: () => void
  onActive: (chat: string, run: string) => void
  onDelete: (chat: string) => void
  onRename: (chat: Conversation) => void
}

export function ConversationList({ revision, refresh, onSelect, onRename, onActive, onDelete }: Props) {
  const [page, setPage] = useState<Page<Conversation>>()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [menu, setMenu] = useState<string>()
  const [editing, setEditing] = useState<string>()
  const [title, setTitle] = useState('')
  const [target, setTarget] = useState<Conversation>()
  const [saving, setSaving] = useState(false)
  const dialog = useRef<HTMLDialogElement>(null)
  const request = useRef<AbortController | null>(null)
  const current = useMatch('/chat/:id')?.params.id
  const navigate = useNavigate()

  async function load(cursor?: string) {
    request.current?.abort()
    const controller = new AbortController()
    request.current = controller
    setBusy(true)
    setError('')
    try {
      const next = await api.conversations(cursor, controller.signal)
      if (controller.signal.aborted) return
      const active = next.items.find(chat => chat.active_run_id)
      if (active?.active_run_id) onActive(active.id, active.active_run_id)
      setPage(old => {
        if (!cursor || !old) return next
        const ids = new Set(old.items.map(c => c.id))
        return { ...next, items: [...old.items, ...next.items.filter(c => !ids.has(c.id))] }
      })
    } catch (err) {
      if (controller.signal.aborted) return
      if (cursor && err instanceof ApiError && err.code === 'INVALID_CURSOR') {
        void load()
        return
      }
      setError('Không thể tải danh sách hội thoại.')
    } finally {
      if (!controller.signal.aborted) setBusy(false)
    }
  }

  useEffect(() => {
    void load()
    return () => request.current?.abort()
  }, [revision])

  useEffect(() => {
    if (target) dialog.current?.showModal()
  }, [target])

  async function rename(id: string) {
    const value = title.trim()
    if (saving || !value || Array.from(value).length > 100) return
    setSaving(true)
    setError('')
    try {
      const updated = await api.rename(id, value)
      setPage(old => old && { ...old, items: old.items.map(c => c.id === id ? updated : c) })
      onRename(updated)
      setEditing(undefined)
      refresh()
    } catch {
      setError('Không thể đổi tên. Vui lòng thử lại.')
    } finally {
      setSaving(false)
    }
  }

  async function confirmDelete(chat: Conversation) {
    setMenu(undefined)
    setSaving(true)
    setError('')
    try {
      setTarget(await api.conversation(chat.id))
    } catch {
      setError('Không thể kiểm tra trạng thái hội thoại. Vui lòng thử lại.')
    } finally {
      setSaving(false)
    }
  }

  async function remove() {
    if (!target || saving) return
    setSaving(true)
    setError('')
    try {
      await api.deleteConversation(target.id)
      onDelete(target.id)
      setPage(old => old && { ...old, items: old.items.filter(c => c.id !== target.id) })
      dialog.current?.close()
      if (current === target.id) {
        onSelect()
        navigate('/', { replace: true })
      }
      refresh()
    } catch {
      setError('Không thể xóa hội thoại. Vui lòng thử lại.')
    } finally {
      setSaving(false)
    }
  }

  return <div className={styles.list} onKeyDown={e => {
    if (e.key === 'Escape' && !target && (editing || menu)) {
      e.preventDefault()
      if (!saving) { setEditing(undefined); setMenu(undefined); setError('') }
    }
  }}>
    {page?.items.map(chat => <div key={chat.id} className={styles.row}>
      {editing === chat.id ? <form onSubmit={e => { e.preventDefault(); void rename(chat.id) }}>
        <input autoFocus aria-label="Tên hội thoại" value={title} onChange={e => setTitle(e.target.value)}
          readOnly={saving} maxLength={100} />
        <button disabled={saving || !title.trim()}>Lưu</button>
        <button type="button" disabled={saving} onClick={() => { setEditing(undefined); setError('') }}>Hủy</button>
      </form> : <>
        <NavLink to={'/chat/' + chat.id} title={chat.title} onClick={() => { setMenu(undefined); onSelect() }}>
          {chat.title}
        </NavLink>
        <button disabled={saving} aria-label={'Tùy chọn ' + chat.title} aria-expanded={menu === chat.id}
          onClick={() => setMenu(menu === chat.id ? undefined : chat.id)}><Ellipsis size={18} /></button>
        {menu === chat.id && <div className={styles.actions}>
          <button onClick={() => { setTitle(chat.title); setEditing(chat.id); setMenu(undefined); setError('') }}>
            <Pencil size={15} />Đổi tên
          </button>
          <button onClick={() => confirmDelete(chat)}>
            <Trash2 size={15} />Xóa
          </button>
        </div>}
      </>}
    </div>)}
    {busy && <p>Đang tải…</p>}
    {!busy && !error && page?.items.length === 0 && <p>Chưa có hội thoại.</p>}
    {!busy && page?.has_more && page.next_cursor && <button onClick={() => load(page.next_cursor!)}>
      Tải thêm
    </button>}
    {error && !target && <p role="alert">{error} {!editing && <button onClick={() => load()}>Tải lại</button>}</p>}
    <dialog ref={dialog} aria-labelledby="delete-title" onCancel={e => { if (saving) e.preventDefault() }}
      onClose={() => { setTarget(undefined); setError('') }}>
      <h3 id="delete-title">Xóa hội thoại?</h3>
      <p>Toàn bộ lịch sử của “{target?.title}” sẽ bị xóa vĩnh viễn.</p>
      {target?.active_run_id && <p>Yêu cầu đã gửi tới Claude vẫn có thể tiếp tục chạy và phát sinh phí.</p>}
      {error && <p role="alert">{error}</p>}
      <button disabled={saving} onClick={() => dialog.current?.close()}>Hủy</button>
      <button disabled={saving} onClick={remove}>Xóa vĩnh viễn</button>
    </dialog>
  </div>
}
