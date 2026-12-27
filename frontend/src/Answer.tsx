import { useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { Check, Copy, ExternalLink, X } from 'lucide-react'
import Markdown, { type Components } from 'react-markdown'
import remarkGfm from 'remark-gfm'
import type { Citation, Message } from './api/types'
import { copyText, remarkCitations, safeUrl, sourceDetails } from './citations'
import styles from './Answer.module.css'

function SourcePanel({ id, source, close }: { id: string; source?: Citation; close: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null)
  const heading = useId()
  const url = safeUrl(source?.url)
  useLayoutEffect(() => {
    const panel = dialog.current!
    panel.showModal()
    return () => panel.close()
  }, [])
  return <dialog ref={dialog} className={styles.panel} aria-labelledby={heading}
    onCancel={event => { event.preventDefault(); close() }}
    onClick={event => { if (event.target === event.currentTarget) close() }}>
    <div>
      <div className={styles.panelHeader}>
        <h2 id={heading}>Nguồn {id}</h2>
        <button onClick={close} aria-label="Đóng nguồn"><X size={20} /></button>
      </div>
      {source ? <>
        {source.title && <h3>{source.title}</h3>}
        <dl>{sourceDetails(source).map(([label, value]) =>
          <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}</dl>
        {url && <a href={url} target="_blank" rel="noopener noreferrer">
          <ExternalLink size={16} />{url}
        </a>}
      </> : <p>Không tìm thấy nguồn trong câu trả lời này.</p>}
    </div>
  </dialog>
}

export function Answer({ message }: { message: Message }) {
  const body = useRef<HTMLDivElement>(null)
  const trigger = useRef<HTMLButtonElement>(null)
  const [selected, setSelected] = useState<string>()
  const [copied, setCopied] = useState<'ok' | 'failed'>()
  const sources = message.sources ?? []
  const byId = useMemo(() => new Map(sources.map(source => [source.source_id, source])), [sources])

  // Keep the citation buttons mounted when opening or closing the dialog.
  const components = useMemo<Components>(() => ({
    img: () => null,
    a: ({ href, children }) => href
      ? <a href={href} target="_blank" rel="noopener noreferrer">{children}</a>
      : <span>{children}</span>,
    table: ({ children }) => <div className={styles.table} tabIndex={0} role="region" aria-label="Bảng dữ liệu">
      <table>{children}</table>
    </div>,
    button: ({ value }) => {
      const id = String(value)
      const source = byId.get(id)
      return <button type="button" className={styles.citation} aria-haspopup="dialog"
        aria-label={'Xem nguồn ' + id} onClick={event => {
          trigger.current = event.currentTarget
          setSelected(id)
        }}>
        {source ? id : '[' + id + ']'}
        {source?.source_type === 'web' && source.domain && ' · ' + source.domain}
      </button>
    },
  }), [byId])

  useLayoutEffect(() => {
    if (!selected) trigger.current?.focus({ preventScroll: true })
  }, [selected])

  useEffect(() => {
    if (!copied) return
    const timer = setTimeout(() => setCopied(undefined), 2500)
    return () => clearTimeout(timer)
  }, [copied])

  async function copy() {
    try {
      await navigator.clipboard.writeText(copyText(body.current!.innerText, sources))
      setCopied('ok')
    } catch {
      setCopied('failed')
    }
  }

  return <div className={styles.answer}>
    <div ref={body} className={styles.body}>
      <Markdown remarkPlugins={[remarkGfm, remarkCitations]} skipHtml urlTransform={safeUrl}
        components={components}>{message.content}</Markdown>
    </div>
    <div className={styles.tools}>
      <button onClick={copy} aria-label="Sao chép câu trả lời">
        {copied === 'ok' ? <Check size={16} /> : <Copy size={16} />}
        <span role="status">{copied === 'ok' ? 'Đã sao chép' : copied === 'failed' ? 'Không thể sao chép' : 'Sao chép'}</span>
      </button>
    </div>
    {selected && <SourcePanel id={selected} source={byId.get(selected)} close={() => setSelected(undefined)} />}
  </div>
}
