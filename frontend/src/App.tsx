import { useCallback, useEffect, useRef, useState } from 'react'
import { Link, Route, Routes, useLocation, useParams } from 'react-router-dom'
import { BookOpen, CarFront, ChevronRight, FileBadge, Menu,
  Plus, Scale, X } from 'lucide-react'
import { ApiError } from './api/client'
import { Problem } from './Problem'
import { Composer } from './Composer'
import { useComposer } from './useComposer'
import { useRuns } from './useRuns'
import { History } from './History'
import { ConversationList } from './ConversationList'
import styles from './App.module.css'

const suggestions = [
  { icon: CarFront, text: 'Ô tô vượt đèn đỏ bị phạt bao nhiêu?' },
  { icon: FileBadge, text: 'Bao nhiêu tuổi được thi bằng lái xe máy?' },
  { icon: BookOpen, text: 'Xe máy đi vào đường cấm thì xử lý thế nào?' },
]

function Welcome({ choose }: { choose: (text: string) => void }) {
  return <section className={styles.welcome}>
    <div className={styles.emblem}><Scale size={32} strokeWidth={1.7} /></div>
    <h1>Bạn muốn hỏi gì về luật giao thông?</h1>
    <p>Đặt câu hỏi về tình huống của bạn hoặc chọn một gợi ý.</p>
    <div className={styles.suggestions}>
      {suggestions.map(({ icon: Icon, text }) =>
        <button key={text} onClick={() => choose(text)}>
          <Icon size={19} />{text}<ChevronRight size={16} />
        </button>)}
    </div>
  </section>
}

function Chat({ title, runs, composer }: {
  title?: string
  runs: ReturnType<typeof useRuns>
  composer: ReturnType<typeof useComposer>
}) {
  const { id } = useParams()
  const input = useRef<HTMLTextAreaElement>(null)
  const question = composer.pending?.question
  return <>
    {id ? <History id={id} title={title} watch={runs.watch}
      session={runs.sessions[id]} question={question} busy={composer.busy} retry={composer.send} />
      : question ? <div className={styles.content}><div>{question}<p role="status">Đang gửi…</p></div></div>
      : <div className={styles.content}>
        <Welcome choose={text => { composer.change(text); input.current?.focus() }} />
      </div>}
    <Composer id={id} input={input} composer={composer} runs={runs} />
  </>
}

export function App() {
  const location = useLocation()
  const [renamed, setRenamed] = useState<{ id: string; title: string }>()
  useEffect(() => setRenamed(undefined), [location.key])
  const [revision, setRevision] = useState(0)
  const refresh = useCallback(() => setRevision(n => n + 1), [])
  const runs = useRuns(refresh)
  const composer = useComposer(runs, refresh)
  const chatProps = { runs, composer }
  const [open, setOpen] = useState(false)
  const menu = useRef<HTMLButtonElement>(null)
  const sidebar = useRef<HTMLElement>(null)
  const close = () => { setOpen(false); menu.current?.focus() }
  useEffect(() => {
    if (!open) return
    const panel = sidebar.current!
    panel.querySelector('button')?.focus()
    const onKey = (e: KeyboardEvent) => {
      if (e.defaultPrevented || panel.querySelector('dialog[open]')) return
      if (e.key === 'Escape') close()
      if (e.key === 'Tab') {
        const items = panel.querySelectorAll<HTMLElement>('button:not(:disabled), a, input')
        const visible = Array.from(items).filter(item => item.getClientRects().length)
        const first = visible[0], last = visible[visible.length - 1]
        if (e.shiftKey ? document.activeElement === first : document.activeElement === last) {
          e.preventDefault()
          ;(e.shiftKey ? last : first).focus()
        }
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [open])
  return <div className={styles.shell}>
    {open && <div className={styles.overlay} onClick={close} />}
    <aside ref={sidebar} className={styles.sidebar} data-open={open} aria-label="Danh sách hội thoại">
      <div className={styles.brand}><Scale size={25} />TrafficRAG
        <button className={styles.mobile} aria-label="Đóng menu" onClick={close}><X /></button>
      </div>
      <Link to="/" className={styles.newChat} onClick={() => { setOpen(false); refresh() }}><Plus size={19} />Chat mới</Link>
      <h2>Hội thoại</h2>
      <ConversationList onActive={runs.watch} onDelete={runs.forget} onRename={setRenamed}
        revision={revision} refresh={refresh} onSelect={() => setOpen(false)} />
    </aside>
    <main>
      <header><button ref={menu} className={styles.mobile} aria-expanded={open}
        aria-label="Mở menu" onClick={() => setOpen(true)}><Menu /></button>Hỏi đáp pháp luật giao thông</header>
      <div className={styles.workspace}>
        <Routes>
          <Route path="/" element={<Chat key={location.key} {...chatProps} />} />
          <Route path="/chat/:id" element={<Chat key={location.key} {...chatProps}
            title={renamed && location.pathname === '/chat/' + renamed.id ? renamed.title : undefined} />} />
          <Route path="*" element={<Problem error={new ApiError(404, 'NOT_FOUND', '')} />} />
        </Routes>
      </div>
    </main>
  </div>
}
