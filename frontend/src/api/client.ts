import type { Conversation, Message, Page, Run } from './types'

export class ApiError extends Error {
  constructor(readonly status: number, readonly code: string, message: string,
              readonly requestId?: string, readonly retryable = false,
              readonly details?: { conversation_id?: string; active_run_id?: string }) {
    super(message)
  }
}

type TokenProvider = () => Promise<string | null>
const prefix = '/api/v1'
const id = encodeURIComponent

export class ApiClient {
  private readonly origin: string

  constructor(baseUrl: string, private readonly token: TokenProvider = async () => null) {
    const base = new URL(baseUrl)
    if (!['http:', 'https:'].includes(base.protocol) || base.username || base.password ||
        base.pathname !== '/' || base.search || base.hash) throw new Error('Địa chỉ API không hợp lệ')
    this.origin = base.origin
  }

  async request(path: string, init: RequestInit = {}) {
    const url = new URL(path, this.origin)
    if (url.origin !== this.origin || !url.pathname.startsWith(prefix + '/')) {
      throw new Error('Đường dẫn API không hợp lệ')
    }
    const headers = new Headers(init.headers)
    const token = await this.token()
    if (token) headers.set('Authorization', `Bearer ${token}`)
    let response: Response
    try {
      response = await fetch(url, { ...init, headers, cache: 'no-store', credentials: 'omit', redirect: 'error' })
    } catch (error) {
      if (init.signal?.aborted) throw error
      throw new ApiError(0, 'NETWORK', 'Không thể kết nối tới máy chủ.', undefined, true)
    }
    if (!response.ok) {
      const body = await response.json().catch(() => null)
      throw new ApiError(response.status, body?.error?.code ?? 'HTTP_ERROR',
        body?.error?.message ?? 'Không thể xử lý yêu cầu.',
        response.headers.get('x-request-id') ?? body?.request_id, body?.error?.retryable, body?.error?.details)
    }
    return response
  }

  private async json<T>(path: string, method = 'GET', body?: object, key?: string, signal?: AbortSignal): Promise<T> {
    const headers = new Headers({ Accept: 'application/json' })
    if (body) headers.set('Content-Type', 'application/json')
    if (key) headers.set('Idempotency-Key', key)
    const response = await this.request(prefix + path, {
      method, headers, signal, body: body ? JSON.stringify(body) : undefined,
    })
    return response.status === 204 ? undefined as T : response.json()
  }

  conversations(cursor?: string, signal?: AbortSignal) {
    return this.json<Page<Conversation>>('/conversations' + (cursor ? '?cursor=' + id(cursor) : ''),
      'GET', undefined, undefined, signal)
  }
  conversation(chat: string, signal?: AbortSignal) {
    return this.json<Conversation>('/conversations/' + id(chat), 'GET', undefined, undefined, signal)
  }
  createConversation(title?: string) {
    return this.json<Conversation>('/conversations', 'POST', { title })
  }
  rename(chat: string, title: string) {
    return this.json<Conversation>('/conversations/' + id(chat), 'PATCH', { title })
  }
  deleteConversation(chat: string) {
    return this.json<void>('/conversations/' + id(chat), 'DELETE')
  }
  messages(chat: string, cursor?: string, signal?: AbortSignal) {
    return this.json<Page<Message>>(`/conversations/${id(chat)}/messages` + (cursor ? '?cursor=' + id(cursor) : ''),
      'GET', undefined, undefined, signal)
  }
  createRun(chat: string, content: string, key: string) {
    return this.json<Run>(`/conversations/${id(chat)}/runs`, 'POST', { content }, key)
  }
  run(run: string, signal?: AbortSignal) {
    return this.json<Run>('/runs/' + id(run), 'GET', undefined, undefined, signal)
  }
  cancel(run: string) {
    return this.json<Run>(`/runs/${id(run)}/cancel`, 'POST', {})
  }
  retry(run: string, key: string) {
    return this.json<Run>(`/runs/${id(run)}/retry`, 'POST', {}, key)
  }
}

export const api = new ApiClient(import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000')
