import { expect, test, type Page } from '@playwright/test'

const chat = (id: string, title: string) => ({ id, title, active_run_id: null })
const messages = (start: number, count: number) => Array.from({ length: count }, (_, n) => ({
  id: String(n + start), role: 'user', content: 'Tin nhắn ' + (n + start), status: 'accepted',
}))
async function sidebar(page: Page) {
  const button = page.getByRole('button', { name: 'Mở menu' })
  if (await button.isVisible()) await button.click()
}

test('pagination, rename failure, retry and deletion of the open chat', async ({ page }) => {
  let current = chat('a', 'Đường bộ')
  let deleted = false, failed = false
  await page.route('**/api/v1/conversations**', async route => {
    const { pathname, search } = new URL(route.request().url())
    if (pathname.endsWith('/messages')) return route.fulfill({ json: { items: [] } })
    if (pathname.endsWith('/conversations')) {
      return route.fulfill({ json: search ? { items: [current, chat('b', 'Biển báo')] }
        : { items: deleted ? [] : [current], has_more: !deleted, next_cursor: 'next' } })
    }
    if (route.request().method() === 'PATCH') {
      if (!failed) { failed = true; return route.fulfill({ status: 503 }) }
      current = chat('a', route.request().postDataJSON().title)
    }
    if (route.request().method() === 'DELETE') {
      deleted = true
      return route.fulfill({ status: 204 })
    }
    return route.fulfill({ json: current })
  })
  await page.goto('/chat/a')
  await expect(page.getByRole('heading', { name: 'Đường bộ' })).toBeVisible()
  await sidebar(page)
  await page.getByText('Tải thêm').click()
  await expect(page.getByRole('link', { name: 'Biển báo' })).toBeVisible()
  await expect(page.getByRole('link', { name: 'Đường bộ' })).toHaveCount(1)
  await page.getByRole('button', { name: 'Tùy chọn Đường bộ' }).click()
  await page.getByText('Đổi tên').click()
  const input = page.getByRole('textbox', { name: 'Tên hội thoại' })
  await input.fill('  Xe máy  ')
  await input.press('Enter')
  await expect(page.getByRole('alert')).toContainText('Không thể đổi tên')
  await input.press('Enter')
  await expect(page.getByRole('heading', { name: 'Xe máy' })).toBeAttached()
  await page.getByRole('button', { name: 'Tùy chọn Xe máy' }).click()
  await page.getByText('Xóa', { exact: true }).click()
  await expect(page.getByRole('dialog')).toContainText('Xe máy')
  await page.getByRole('button', { name: 'Xóa vĩnh viễn' }).click()
  await expect(page).toHaveURL(/localhost:5174\/$/)
  await expect(page.getByRole('link', { name: 'Xe máy' })).toHaveCount(0)
})

test('older messages preserve the visible position', async ({ page }) => {
  await page.route('**/api/v1/conversations**', route => {
    const url = new URL(route.request().url())
    if (url.pathname.endsWith('/messages')) return route.fulfill({ json: url.search
      ? { items: messages(1, 20) } : { items: messages(21, 20), has_more: true, next_cursor: 'older' } })
    return route.fulfill({ json: url.pathname.endsWith('/a') ? chat('a', 'A') : { items: [] } })
  })
  await page.goto('/chat/a')
  const panel = page.getByLabel('Lịch sử tin nhắn')
  await expect(page.getByText('Tin nhắn 40')).toBeInViewport()
  const first = page.getByText('Tin nhắn 21', { exact: true })
  await panel.evaluate(el => { el.scrollTop = 120 })
  const before = (await first.boundingBox())!.y
  await panel.evaluate(el => { el.scrollTop = 50 })
  await expect(page.getByText('Tin nhắn 1', { exact: true })).toBeAttached()
  expect(Math.abs((await first.boundingBox())!.y - before - 70)).toBeLessThan(3)
})

test('rapid navigation ignores a delayed response from the old chat', async ({ page }) => {
  let release!: () => void
  const gate = new Promise<void>(resolve => { release = resolve })
  await page.route('**/api/v1/conversations**', async route => {
    const path = new URL(route.request().url()).pathname
    if (path.endsWith('/a')) await gate
    const json = path.endsWith('/messages') ? { items: messages(1, 1) }
      : path.endsWith('/conversations') ? { items: [chat('a', 'A'), chat('b', 'B')] }
      : path.endsWith('/a') ? chat('a', 'A') : chat('b', 'B')
    await route.fulfill({ json }).catch(() => undefined)
  })
  await page.goto('/chat/a')
  await sidebar(page)
  await page.getByRole('link', { name: 'B', exact: true }).click()
  await expect(page.getByRole('heading', { name: 'B' })).toBeVisible()
  release()
  await expect(page.getByRole('heading', { name: 'A' })).toHaveCount(0)
})

test('recover a running chat with GET, then refresh the answer', async ({ page }) => {
  const methods: string[] = []
  let finished = false
  const run = { id: 'r', status: 'running', latest_event_id: '2', events_url: '/api/v1/runs/r/events',
    assistant_message_id: 'm', progress: { message: 'Đang tìm kiếm' } }
  await page.route('**/api/v1/**', route => {
    const path = new URL(route.request().url()).pathname
    methods.push(route.request().method())
    if (path.endsWith('/events')) {
      finished = true
      const event = { run_id: 'r', event_id: '3', schema_version: 1, data: { run: { ...run, status: 'completed' } } }
      return route.fulfill({ contentType: 'text/event-stream',
        body: 'id: 3\nevent: run.completed\ndata: ' + JSON.stringify(event) + '\n\n' })
    }
    if (path.endsWith('/r')) return route.fulfill({ json: run })
    if (path.endsWith('/messages')) return route.fulfill({ json: { items: [
      { id: 'm', role: 'assistant', content: finished ? 'Đã trả lời' : null, status: 'running' },
    ] } })
    return route.fulfill({ json: path.endsWith('/a') ? { ...chat('a', 'A'), active_run_id: finished ? null : 'r' }
      : { items: [] } })
  })
  await page.goto('/chat/a')
  await expect(page.getByText('Đã trả lời')).toBeVisible()
  await page.reload()
  await expect(page.getByText('Đã trả lời')).toBeVisible()
  expect(methods.every(method => method === 'GET')).toBe(true)
})

test('invalid cursor reloads the first page and active deletion warns before sending', async ({ page }) => {
  const active = { ...chat('a', 'Đang chạy'), active_run_id: 'r' }
  let reads = 0
  let deletes = 0
  await page.route('**/api/v1/conversations**', route => {
    const url = new URL(route.request().url())
    if (route.request().method() === 'DELETE') {
      deletes++
      return route.fulfill({ status: 204 })
    }
    if (url.pathname.endsWith('/a')) return route.fulfill({ json: active })
    if (url.search) return route.fulfill({ status: 400, json: { error: { code: 'INVALID_CURSOR' } } })
    reads++
    return route.fulfill({ json: { items: [active], has_more: reads === 1, next_cursor: 'old' } })
  })
  await page.goto('/')
  await sidebar(page)
  await page.getByText('Tải thêm').click()
  await expect(page.getByText('Tải thêm')).toHaveCount(0)
  await expect.poll(() => reads).toBe(2)
  await page.getByRole('button', { name: 'Tùy chọn Đang chạy' }).click()
  await page.getByText('Xóa', { exact: true }).click()
  await expect(page.getByRole('dialog')).toContainText('phát sinh phí')
  await page.getByRole('button', { name: 'Hủy' }).click()
  await expect(page.getByRole('dialog')).toHaveCount(0)
  expect(deletes).toBe(0)
})

test('a finished answer does not move the reader away from older messages', async ({ page }) => {
  let release!: () => void
  const gate = new Promise<void>(resolve => { release = resolve })
  let finished = false
  const run = { id: 'r', status: 'running', latest_event_id: '2', events_url: '/api/v1/runs/r/events',
    assistant_message_id: 'm', progress: { message: 'Đang tìm kiếm' } }
  await page.route('**/api/v1/**', async route => {
    const path = new URL(route.request().url()).pathname
    if (path.endsWith('/events')) {
      await gate
      finished = true
      const event = { run_id: 'r', event_id: '3', schema_version: 1, data: { run: { ...run, status: 'completed' } } }
      return route.fulfill({ contentType: 'text/event-stream',
        body: 'id: 3\nevent: run.completed\ndata: ' + JSON.stringify(event) + '\n\n' })
    }
    if (path.endsWith('/r')) return route.fulfill({ json: run })
    if (path.endsWith('/messages')) return route.fulfill({ json: { items: [
      ...messages(1, 19), { id: 'm', role: 'assistant', content: finished ? 'Kết quả mới' : null, status: 'running' },
    ] } })
    return route.fulfill({ json: path.endsWith('/a') ? { ...chat('a', 'A'), active_run_id: 'r' } : { items: [] } })
  })
  await page.goto('/chat/a')
  await expect(page.getByText('Đang tìm kiếm')).toBeInViewport()
  const panel = page.getByLabel('Lịch sử tin nhắn')
  await panel.evaluate(el => { el.scrollTop = 0 })
  await expect(page.getByText('Tin nhắn 1', { exact: true })).toBeInViewport()
  release()
  await expect(page.getByText('Kết quả mới')).toBeAttached()
  await expect(page.getByText('Tin nhắn 1', { exact: true })).toBeInViewport()
  await page.getByText('Xuống tin mới nhất').click()
  await expect(page.getByText('Kết quả mới')).toBeInViewport()
})
