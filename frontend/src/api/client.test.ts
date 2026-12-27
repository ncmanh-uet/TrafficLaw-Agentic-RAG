import { afterEach, expect, test, vi } from 'vitest'
import { ApiClient } from './client'
import { followRun, readEvents } from './stream'
import type { Run } from './types'

const client = new ApiClient('http://localhost:8000', async () => 'fake-token')
const run = { id: 'r', status: 'queued', execution_mode: 'direct', latest_event_id: '1',
  execute_url: '/api/v1/runs/r/execute', events_url: '/api/v1/runs/r/events' } as Run
const frame = (id: string, kind = 'run.progress') => `id: ${id}\r\nevent: ${kind}\r\ndata: ${JSON.stringify({
  run_id: 'r', schema_version: 1, event_id: id, data: kind === 'run.completed'
    ? { run: { ...run, status: 'completed' } } : { progress: { message: 'Đang tìm kiếm' } },
})}\r\n\r\n`
const response = (body: string) => new Response(body, { headers: { 'content-type': 'text/event-stream' } })
afterEach(() => { vi.unstubAllGlobals(); vi.useRealTimers() })

test('API sends token and stable key and preserves error ID', async () => {
  const fetch = vi.fn().mockResolvedValue(new Response(JSON.stringify({
    error: { code: 'ACTIVE_RUN_EXISTS', message: 'Đang xử lý' },
  }), { status: 409, headers: { 'x-request-id': 'req-1' } }))
  vi.stubGlobal('fetch', fetch)
  await expect(client.createRun('chat', 'Câu hỏi', 'key-1')).rejects.toMatchObject({
    status: 409, requestId: 'req-1', code: 'ACTIVE_RUN_EXISTS',
  })
  const headers = fetch.mock.calls[0][1].headers
  expect(headers.get('Authorization')).toBe('Bearer fake-token')
  expect(headers.get('Idempotency-Key')).toBe('key-1')
  await expect(client.request('https://other.example/api/v1/runs/r')).rejects.toThrow()
  expect(fetch).toHaveBeenCalledTimes(1)
})

test('SSE handles split UTF-8 bytes, CRLF and heartbeat', async () => {
  const bytes = new TextEncoder().encode(': heartbeat\n\n' + frame('2'))
  const stream = new ReadableStream<Uint8Array>({ start(controller) {
    for (const byte of bytes) controller.enqueue(new Uint8Array([byte]))
    controller.close()
  } })
  const events = readEvents(new Response(stream, { headers: { 'content-type': 'text/event-stream' } }), 'r')
  expect((await events.next()).value.data.progress.message).toBe('Đang tìm kiếm')
  expect((await events.next()).done).toBe(true)
})

test('reconnect reads from cursor without another POST or duplicate event', async () => {
  vi.useFakeTimers()
  const fetch = vi.fn().mockResolvedValueOnce(response(frame('1')))
    .mockResolvedValueOnce(Response.json({ ...run, status: 'running' }))
    .mockResolvedValueOnce(response(frame('1') + frame('2', 'run.completed')))
  vi.stubGlobal('fetch', fetch)
  const seen: string[] = []
  const result = followRun(client, run, new AbortController().signal, event => seen.push(event.event_id), true)
  await vi.advanceTimersByTimeAsync(1500)
  expect((await result).status).toBe('completed')
  expect(seen).toEqual(['1', '2'])
  expect(fetch.mock.calls.map(c => c[1].method)).toEqual(['POST', 'GET', 'GET'])
  expect(fetch.mock.calls[2][1].headers.get('Last-Event-ID')).toBe('1')
})

test('expired cursor fetches the snapshot and does not execute', async () => {
  const fetch = vi.fn().mockResolvedValueOnce(new Response(null, { status: 410 }))
    .mockResolvedValueOnce(Response.json({ ...run, status: 'completed' }))
  vi.stubGlobal('fetch', fetch)
  expect((await followRun(client, run, new AbortController().signal, () => {})).status).toBe('completed')
  expect(fetch.mock.calls.every(call => call[1].method === 'GET')).toBe(true)
})

test('creating a chat without a custom title lets the server name it', async () => {
  const fetch = vi.fn().mockResolvedValueOnce(Response.json({ id: 'chat' }))
  vi.stubGlobal('fetch', fetch)
  expect((await client.createConversation()).id).toBe('chat')
  expect(fetch.mock.calls[0][1]).toMatchObject({ method: 'POST', body: '{}' })
})

test('cloud tasks only listens and skips events from a different assistant message', async () => {
  const foreign = frame('2').replace('"progress":', '"message":{"id":"other"},"progress":')
  const fetch = vi.fn().mockResolvedValue(response(foreign + frame('3', 'run.completed')))
  vi.stubGlobal('fetch', fetch)
  const events: string[] = []
  await followRun(client, { ...run, execution_mode: 'cloud_tasks', assistant_message_id: 'm' },
    new AbortController().signal, event => events.push(event.event_id), true)
  expect(events).toEqual(['3'])
  expect(fetch.mock.calls[0][1].method).toBe('GET')
  expect(fetch.mock.calls[0][1].headers.get('Last-Event-ID')).toBe('0')
})

test('exhausted reconnects never repeat direct execution', async () => {
  vi.useFakeTimers()
  const fetch = vi.fn(async (url: URL) => url.pathname.endsWith('/r')
    ? Response.json({ ...run, status: 'running' }) : response(''))
  vi.stubGlobal('fetch', fetch)
  const result = followRun(client, run, new AbortController().signal, () => {}, true)
  const rejected = expect(result).rejects.toMatchObject({ code: 'RECONNECT' })
  await vi.runAllTimersAsync()
  await rejected
  expect(fetch.mock.calls.filter(call => call[0].pathname.endsWith('/execute'))).toHaveLength(1)
})
