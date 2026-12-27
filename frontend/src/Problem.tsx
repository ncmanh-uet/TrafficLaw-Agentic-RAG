import { useState } from 'react'
import { Link } from 'react-router-dom'
import { CircleAlert } from 'lucide-react'
import { ApiError } from './api/client'
import styles from './App.module.css'

export function Problem({ error, retry }: { error: unknown; retry?: () => void }) {
  const missing = error instanceof ApiError && error.status === 404
  const requestId = error instanceof ApiError ? error.requestId : undefined
  const [copied, setCopied] = useState(false)
  return <section role="alert" className={styles.problem}>
    <CircleAlert size={28} />
    <h1>{missing ? 'Không tìm thấy cuộc trò chuyện' : 'Không thể tải cuộc trò chuyện'}</h1>
    {!missing && <p>{error instanceof ApiError ? error.message : 'Vui lòng thử lại sau.'}</p>}
    {missing || !retry ? <Link to="/">Về trang chính</Link> : <button onClick={retry}>Tải lại</button>}
    {requestId && <button className={styles.requestId} onClick={async () => {
      try { await navigator.clipboard.writeText(requestId); setCopied(true) }
      catch { setCopied(false) }
    }}>{copied ? 'Đã sao chép' : 'Sao chép mã yêu cầu'} · {requestId}</button>}
  </section>
}
