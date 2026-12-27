import { api, ApiClient, ApiError } from './client'
import type { Run, RunEvent } from './types'

export const terminal = (run: Run) => ['completed', 'failed', 'cancelled'].includes(run.status)

export async function* readEvents(response: Response, runId: string): AsyncGenerator<RunEvent> {
  if (!response.body || !response.headers.get('content-type')?.startsWith('text/event-stream')) {
    throw new ApiError(0, 'STREAM_FORMAT', 'Không đọc được luồng sự kiện.')
  }
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader()
  let pending = ''
  let kind = '', id = ''
  let data: string[] = []
  try {
    while (true) {
      const chunk = await reader.read()
      if (chunk.done) return
      pending += chunk.value
      let end: number
      while ((end = pending.indexOf('\n')) >= 0) {
        const line = pending.slice(0, end).replace(/\r$/, '')
        pending = pending.slice(end + 1)
        if (!line) {
          if (kind === 'stream.error') throw new ApiError(0, 'STREAM_ERROR', 'Kết nối bị gián đoạn.', undefined, true)
          if (data.length) {
            const event = JSON.parse(data.join('\n')) as RunEvent
            if (event.run_id !== runId || event.schema_version !== 1 || event.event_id !== id ||
                !/^[1-9]\d*$/.test(id) || !kind) throw new ApiError(0, 'STREAM_FORMAT', 'Sự kiện không hợp lệ.')
            yield { ...event, kind }
          }
          kind = id = ''
          data = []
        } else if (line.startsWith('event:')) kind = line.slice(6).trim()
        else if (line.startsWith('id:')) id = line.slice(3).trim()
        else if (line.startsWith('data:')) data.push(line.slice(5).replace(/^ /, ''))
      }
    }
  } finally {
    await reader.cancel().catch(() => undefined)
    reader.releaseLock()
  }
}

function delay(ms: number, signal: AbortSignal) {
  return new Promise<void>((resolve, reject) => {
    const stop = () => { clearTimeout(timer); reject(signal.reason) }
    const timer = setTimeout(() => { signal.removeEventListener('abort', stop); resolve() }, ms)
    signal.addEventListener('abort', stop, { once: true })
    if (signal.aborted) stop()
  })
}

export async function followRun(client: ApiClient, run: Run, signal: AbortSignal,
                                onEvent: (event: RunEvent) => void, execute = false): Promise<Run> {
  let cursor = execute ? '0' : run.latest_event_id ?? '0'
  let start = execute && run.execution_mode === 'direct' && run.status === 'queued'
  if (terminal(run)) return run
  for (let attempt = 0; attempt <= 5; attempt++) {
    signal.throwIfAborted()
    const post = start
    start = false
    const path = post ? run.execute_url : run.events_url
    if (!path) throw new ApiError(0, 'STREAM_URL', 'Thiếu địa chỉ theo dõi lượt chạy.')
    const headers = new Headers({ Accept: 'text/event-stream' })
    if (post) headers.set('Content-Type', 'application/json')
    else headers.set('Last-Event-ID', cursor)
    try {
      const response = await client.request(path, { method: post ? 'POST' : 'GET', headers,
        body: post ? '{}' : undefined, signal })
      for await (const event of readEvents(response, run.id)) {
        if (BigInt(event.event_id) <= BigInt(cursor)) continue
        cursor = event.event_id
        if (event.data.run && event.data.run.id !== run.id) continue
        if (event.data.message && event.data.message.id !== run.assistant_message_id) continue
        onEvent(event)
        if (event.data.run && terminal(event.data.run)) return event.data.run
      }
    } catch (error) {
      if (signal.aborted) throw error
      if (error instanceof ApiError) {
        if (error.status === 410) {
          if (attempt === 5) break
          const current = await client.run(run.id, signal)
          if (terminal(current)) return current
          cursor = current.latest_event_id ?? '0'
          continue
        }
        if (!error.retryable && error.status < 500 && !(post && error.status === 409)) throw error
      } else if (!(error instanceof TypeError)) throw error
    }
    if (attempt === 5) break
    await delay(1000 * Math.min(2 ** attempt, 8), signal)
    const snapshot = await client.run(run.id, signal)
    if (terminal(snapshot)) return snapshot
  }
  throw new ApiError(0, 'RECONNECT', 'Không thể kết nối lại. Vui lòng tải lại trạng thái.', undefined, true)
}

// Owned by the application, independent of the currently visible route.
export class RunTransport {
  private active = new Map<string, Promise<Run>>()
  constructor(private client: ApiClient) {}

  execute(run: Run, onEvent: (event: RunEvent) => void) {
    const existing = this.active.get(run.id)
    if (existing) return existing
    const task = followRun(this.client, run, new AbortController().signal, onEvent, true)
      .finally(() => this.active.delete(run.id))
    this.active.set(run.id, task)
    return task
  }

  observe(run: Run, onEvent: (event: RunEvent) => void, signal: AbortSignal) {
    return followRun(this.client, run, signal, onEvent)
  }
}

export const runTransport = new RunTransport(api)
