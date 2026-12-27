import { expect, test, type Page } from '@playwright/test'

const chat = { id: 'a', title: 'Chat A', active_run_id: null }
const queued = {
  id: 'r', conversation_id: 'a', status: 'queued', user_message_id: 'q', assistant_message_id: 'm',
  execution_mode: 'direct', execute_url: '/api/v1/runs/r/execute', events_url: '/api/v1/runs/r/events',
  latest_event_id: '1',
}
const answer = { id: 'm', conversation_id: 'a', run_id: 'r', role: 'assistant',
  status: 'completed', answer_status: 'answered', content: 'Câu trả lời' }
const completed = { ...queued, status: 'completed', result: answer }
const event = (id: string, kind: string, data: object) =>
  'id: ' + id + '\nevent: ' + kind + '\ndata: ' +
  JSON.stringify({ event_id: id, run_id: 'r', schema_version: 1, data }) + '\n\n'
const stream = { contentType: 'text/event-stream',
  body: event('2', 'answer.final', { message: answer }) + event('3', 'run.completed', { run: completed }) }

async function setup(page: Page) {
  await page.route('**/api/v1/conversations**', route => {
    const path = new URL(route.request().url()).pathname
    if (path.endsWith('/messages')) return route.fulfill({ json: { items: [] } })
    if (path.endsWith('/runs')) return route.fulfill({ json: queued })
    if (path.endsWith('/conversations') && route.request().method() === 'GET') {
      return route.fulfill({ json: { items: [chat] } })
    }
    return route.fulfill({ json: chat })
  })
  await page.route('**/api/v1/runs/r/execute', route => route.fulfill(stream))
}

test('IME, multiline, Unicode limit and duplicate submit', async ({ page }) => {
  await setup(page)
  let creates = 0, sends = 0, executes = 0
  await page.route('**/api/v1/conversations', route => {
    if (route.request().method() !== 'POST') return route.fallback()
    creates++
    return route.fulfill({ json: chat })
  })
  await page.route('**/api/v1/conversations/a/runs', route => {
    sends++
    expect(route.request().postDataJSON().content).toBe('Xe máy\nVượt đèn đỏ')
    return route.fulfill({ json: queued })
  })
  await page.route('**/api/v1/runs/r/execute', route => { executes++; return route.fulfill(stream) })
  await page.goto('/')
  const input = page.getByRole('textbox')
  const button = page.getByRole('button', { name: 'Gửi câu hỏi' })
  await input.fill('😀'.repeat(4000))
  await expect(button).toBeEnabled()
  await input.fill('😀'.repeat(4001))
  await expect(button).toBeDisabled()
  await input.fill('  Xe máy')
  await input.dispatchEvent('keydown', { key: 'Enter', isComposing: true })
  await input.press('Shift+Enter')
  await input.pressSequentially('Vượt đèn đỏ')
  await expect(input).toHaveValue('  Xe máy\nVượt đèn đỏ')
  await input.evaluate(el => {
    for (let index = 0; index < 2; index++) el.dispatchEvent(
      new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }))
  })
  await expect(page.getByText('Câu trả lời')).toBeVisible()
  await expect(page).toHaveURL(/chat\/a$/)
  expect([creates, sends, executes]).toEqual([1, 1, 1])
})

test('lost response keeps the chat and reuses the same key', async ({ page }) => {
  await setup(page)
  const keys: string[] = []
  await page.route('**/api/v1/conversations/a/runs', route => {
    keys.push(route.request().headers()['idempotency-key'])
    if (keys.length === 1) return route.abort()
    return route.fulfill({ json: queued })
  })
  await page.goto('/')
  const input = page.getByRole('textbox')
  await input.fill('Xe máy')
  await input.press('Enter')
  await expect(page).toHaveURL(/chat\/a$/)
  await expect(input).toHaveValue('Xe máy')
  await expect(page.getByRole('alert')).toContainText('Không thể kết nối')
  await input.press('Enter')
  await expect(page.getByText('Câu trả lời')).toBeVisible()
  expect(keys).toHaveLength(2)
  expect(keys[0]).toBe(keys[1])
})

test('uncertain creation requires a user check', async ({ page }) => {
  await setup(page)
  let attempts = 0
  await page.route('**/api/v1/conversations', route => {
    if (route.request().method() !== 'POST') return route.fallback()
    attempts++
    return route.abort()
  })
  await page.goto('/')
  await page.getByRole('textbox').fill('Xe máy')
  await page.getByRole('textbox').press('Enter')
  await expect(page.getByRole('alert')).toContainText('kiểm tra danh sách')
  await expect(page.getByRole('button', { name: 'Gửi câu hỏi' })).toBeDisabled()
  await expect(page.getByRole('textbox')).toHaveValue('Xe máy')
  expect(attempts).toBe(1)
})

test('switch chats during execute, stop race keeps the final answer', async ({ page }) => {
  await setup(page)
  let release!: () => void
  const gate = new Promise<void>(resolve => { release = resolve })
  let executed = 0
  await page.route('**/api/v1/runs/r/execute', async route => {
    executed++
    await gate
    await route.fulfill(stream)
  })
  await page.route('**/api/v1/runs/r/cancel', route => route.fulfill({ json: completed }))
  await page.goto('/chat/a')
  await page.getByRole('textbox').fill('Xe máy')
  await page.getByRole('textbox').press('Enter')
  await expect(page.getByRole('button', { name: 'Dừng' })).toBeEnabled()
  const menu = page.getByRole('button', { name: 'Mở menu' })
  if (await menu.isVisible()) await menu.click()
  await page.getByRole('link', { name: 'Chat mới' }).click()
  await page.getByRole('textbox').fill('Câu khác')
  await expect(page.getByRole('button', { name: 'Gửi câu hỏi' })).toBeDisabled()
  await page.getByRole('link', { name: 'Xem lượt đang xử lý' }).click()
  await page.getByRole('button', { name: 'Dừng' }).click()
  await expect(page.getByText('Câu trả lời')).toBeVisible()
  release()
  await expect(page.getByText('Đã dừng')).toHaveCount(0)
  expect(executed).toBe(1)
})

test('interrupted reload retries only the last answer with the original question', async ({ page }) => {
  await setup(page)
  await page.route('**/api/v1/runs/r', route => route.fulfill({ json: {
    ...queued, status: 'failed', stop_reason: 'INTERRUPTED',
  } }))
  const failed = { ...answer, status: 'failed', content: null, answer_status: null }
  await page.route('**/api/v1/conversations/a/messages', route => route.fulfill({ json: { items: [
    { id: 'q', role: 'user', content: 'Câu hỏi gốc' }, failed,
  ] } }))
  const next = { ...queued, id: 's', assistant_message_id: 'n', retry_of_run_id: 'r',
    execute_url: '/api/v1/runs/s/execute' }
  const result = { ...answer, id: 'n', run_id: 's', supersedes_message_id: 'm',
    answer_status: 'clarification_required', content: 'Bạn đi xe gì?' }
  await page.route('**/api/v1/runs/r/retry', route => route.fulfill({ json: next }))
  await page.route('**/api/v1/runs/s/execute', route => route.fulfill({ contentType: 'text/event-stream',
    body: event('2', 'run.completed', { run: { ...next, status: 'completed', result } }).replace('"run_id":"r"', '"run_id":"s"') }))
  await page.goto('/chat/a')
  await page.reload()
  await expect(page.getByText('Lượt xử lý bị gián đoạn.')).toBeVisible()
  await page.getByRole('button', { name: 'Thử lại' }).click()
  await expect(page.getByText('Cần làm rõ')).toBeVisible()
  await expect(page.getByText('Câu hỏi gốc')).toHaveCount(1)
  await expect(page.getByText('Bạn đi xe gì?')).toBeVisible()
  await expect(page.getByRole('button', { name: 'Thử lại' })).toHaveCount(0)
})

test('a second tab receives a busy conflict without losing the draft', async ({ page, context }) => {
  await setup(page)
  const second = await context.newPage()
  await setup(second)
  await second.route('**/api/v1/conversations/a/runs', route => route.fulfill({ status: 409, json: {
    error: { code: 'ACTIVE_RUN_EXISTS', message: 'Bạn đang có một câu hỏi được xử lý.',
      details: { conversation_id: 'b', active_run_id: 'r' } },
  } }))
  await second.route('**/api/v1/runs/r', route => route.fulfill({ json: { ...queued, conversation_id: 'b' } }))
  await second.route('**/api/v1/runs/r/events', route => route.fulfill({ status: 403 }))
  await page.goto('/chat/a')
  await second.goto('/chat/a')
  await second.getByRole('textbox').fill('Bản nháp')
  await second.getByRole('textbox').press('Enter')
  await expect(second.getByRole('link', { name: 'Xem lượt đang xử lý' })).toHaveAttribute('href', '/chat/b')
  await expect(second.getByRole('textbox')).toHaveValue('Bản nháp')
})

test('insufficient evidence is a completed answer and never offers retry', async ({ page }) => {
  await setup(page)
  await page.route('**/api/v1/conversations/a/messages', route => route.fulfill({ json: {
    items: [{ ...answer, answer_status: 'insufficient_evidence', content: 'Thiếu thông tin' }],
  } }))
  await page.goto('/chat/a')
  await expect(page.getByText('Chưa đủ căn cứ')).toBeVisible()
  await expect(page.getByText('Thiếu thông tin')).toBeVisible()
  await expect(page.getByRole('button', { name: 'Thử lại' })).toHaveCount(0)
})

test('lost cancel response checks status and never assumes cancellation', async ({ page }) => {
  await setup(page)
  let release!: () => void
  const gate = new Promise<void>(resolve => { release = resolve })
  await page.route('**/api/v1/runs/r/execute', async route => { await gate; await route.fulfill(stream) })
  await page.route('**/api/v1/runs/r/cancel', route => route.abort())
  await page.route('**/api/v1/runs/r', route => route.fulfill({ json: completed }))
  await page.goto('/chat/a')
  await page.getByRole('textbox').fill('Xe máy')
  await page.getByRole('textbox').press('Enter')
  await page.getByRole('button', { name: 'Dừng' }).click()
  await expect(page.getByText('Câu trả lời')).toBeVisible()
  await expect(page.getByText('Đã dừng')).toHaveCount(0)
  release()
})

test('a queued admission with a lost response can be recovered by the original key', async ({ page }) => {
  await setup(page)
  let accepted = false
  const keys: string[] = []
  await page.route('**/api/v1/conversations/a', route => route.fulfill({ json: {
    ...chat, active_run_id: accepted ? 'r' : null,
  } }))
  await page.route('**/api/v1/runs/r', route => route.fulfill({ json: queued }))
  await page.route('**/api/v1/runs/r/events', route => route.fulfill({ status: 403 }))
  await page.route('**/api/v1/conversations/a/runs', route => {
    keys.push(route.request().headers()['idempotency-key'])
    if (accepted) return route.fulfill({ json: queued })
    accepted = true
    return route.abort()
  })
  await page.goto('/')
  await page.getByRole('textbox').fill('Câu hỏi gốc')
  await page.getByRole('textbox').press('Enter')
  await page.getByRole('button', { name: 'Xác nhận gửi lại' }).click()
  await expect(page.getByText('Câu trả lời')).toBeVisible()
  expect(keys).toEqual([keys[0], keys[0]])
})
