import { useLayoutEffect, type RefObject } from 'react'
import { Link } from 'react-router-dom'
import { ArrowUp, Square } from 'lucide-react'
import type { useComposer } from './useComposer'
import type { useRuns } from './useRuns'
import styles from './App.module.css'

interface Props {
  id?: string
  input: RefObject<HTMLTextAreaElement | null>
  composer: ReturnType<typeof useComposer>
  runs: ReturnType<typeof useRuns>
}

export function Composer({ id, input, composer, runs }: Props) {
  const { draft, busy, pending, change, send } = composer
  const count = Array.from(draft.text.trim()).length
  const active = runs.active
  const stopping = active?.chat === id ? active : undefined
  const canSend = !busy && !draft.uncertainChat && count > 0 && count <= 4000

  useLayoutEffect(() => {
    const box = input.current!
    box.style.height = 'auto'
    box.style.height = box.scrollHeight + 'px'
  }, [draft.text, input])

  return <>
    {draft.error && <div role="alert" className={styles.notice}>
      {draft.error}
      {composer.recover && <button disabled={Boolean(pending)} onClick={() => send(draft.retryId)}>
        Xác nhận gửi lại
      </button>}
      {draft.uncertainChat && <button onClick={composer.confirmNew}>Đã kiểm tra, cho phép tạo lại</button>}
    </div>}
    {active && active.chat !== id && <Link className={styles.notice} to={'/chat/' + active.chat}>
      Xem lượt đang xử lý
    </Link>}
    {stopping?.error && <div className={styles.notice} role="alert">
      {stopping.error} <button onClick={runs.reload}>Tải lại trạng thái</button>
    </div>}
    {count > 4000 && <p role="alert" className={styles.notice}>Câu hỏi vượt quá 4.000 ký tự ({count}).</p>}
    <form className={styles.composer} onSubmit={event => {
      event.preventDefault()
      if (canSend) void send()
    }}>
      <textarea ref={input} rows={1} aria-label="Câu hỏi" placeholder="Hỏi về luật giao thông…"
        value={draft.text} readOnly={Boolean(pending || composer.recover && !draft.retryId)} onChange={e => change(e.target.value)}
        onKeyDown={event => {
          if (event.key !== 'Enter' || event.shiftKey || event.nativeEvent.isComposing ||
              event.nativeEvent.keyCode === 229) return
          event.preventDefault()
          if (!event.repeat && canSend) void send()
        }} />
      {stopping ? <button type="button" aria-label={stopping.stopping ? 'Đang dừng' : 'Dừng'}
        disabled={stopping.stopping || Boolean(stopping.error)} onClick={runs.stop}>
        <Square size={17} fill="currentColor" />
      </button> : <button type="submit" disabled={!canSend} aria-label="Gửi câu hỏi"><ArrowUp size={20} /></button>}
    </form>
    <p className={styles.note}>Thông tin tham khảo. Hãy đối chiếu với văn bản pháp luật hiện hành.</p>
  </>
}
