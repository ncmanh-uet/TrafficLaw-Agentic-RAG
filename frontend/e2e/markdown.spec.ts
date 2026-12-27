import { expect, test, type Page } from '@playwright/test'

const internal = { source_id: 'S2', source_type: 'internal', title: 'Văn bản A',
  legal_locator: 'Điều 5', document_id: 'A-01', effective_date: '2025-01-01' }
const web = { source_id: 'S2', source_type: 'web', title: 'Bài viết B',
  domain: 'example.org', url: 'https://example.org/official' }
const answer = (id: string, content: string, sources: object[] = []) =>
  ({ id, role: 'assistant', status: 'completed', content, sources })

async function open(page: Page, items: object[]) {
  await page.route('**/api/v1/conversations**', route => {
    const path = new URL(route.request().url()).pathname
    return route.fulfill({ json: path.endsWith('/messages') ? { items }
      : path.endsWith('/a') ? { id: 'a', title: 'Hội thoại' } : { items: [] } })
  })
  await page.goto('/chat/a')
}

test('Markdown and responsive tables only apply to assistant content', async ({ page }) => {
  await open(page, [
    { role: 'user', id: 'q', content: '**Câu hỏi**' },
    answer('m', '### Tiêu đề\n\n**Đậm**\n\n- Một\n- Hai\n\n| A | B | C | D |\n|---|---|---|---|\n| 1 | 2 | 3 | 4 |'),
  ])
  await expect(page.getByText('**Câu hỏi**')).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Tiêu đề' })).toBeVisible()
  await expect(page.locator('strong').filter({ hasText: 'Đậm' })).toHaveCount(1)
  await expect(page.locator('li')).toHaveCount(2)
  await expect(page.getByRole('table')).toBeVisible()
  const panel = page.getByLabel('Lịch sử tin nhắn')
  expect(await panel.evaluate(el => el.scrollWidth <= el.clientWidth)).toBe(true)
  if (page.viewportSize()!.width < 768) {
    expect(await page.getByRole('region', { name: 'Bảng dữ liệu' }).evaluate(el => el.scrollWidth > el.clientWidth)).toBe(true)
  }
})

test('same citation ID is scoped to each message and returns keyboard focus', async ({ page }) => {
  await open(page, [
    answer('a1', 'Một [S2, S9].', [internal]),
    answer('a2', 'Hai [S2 — fake.invalid](https://fake.invalid/untrusted).', [web]),
  ])
  const buttons = page.getByRole('button', { name: 'Xem nguồn S2' })
  const panel = page.getByRole('dialog')
  await buttons.first().click()
  await expect(panel).toContainText('Văn bản A')
  await expect(panel).toContainText('Điều 5')
  await expect(panel).toContainText('01/01/2025')
  await expect(panel.getByRole('link')).toHaveCount(0)
  await page.keyboard.press('Escape')
  await expect(buttons.first()).toBeFocused()
  await buttons.last().click()
  await expect(panel).toContainText('Bài viết B')
  await expect(panel.getByRole('link')).toHaveAttribute('href', web.url)
  await expect(panel.getByRole('link')).toHaveAttribute('target', '_blank')
  await page.getByRole('button', { name: 'Đóng nguồn' }).click()
  await expect(buttons.last()).toBeFocused()
  await page.getByRole('button', { name: 'Xem nguồn S9' }).click()
  await expect(panel).toContainText('Không tìm thấy nguồn')
})

test('dangerous URLs, HTML and remote images cannot execute', async ({ page }) => {
  await open(page, [answer('m', '***\n\n<script>window.bad=true</script>\n\n' +
    '<img src="https://example.org/image" onerror="window.bad=true">\n\n' +
    '![Ảnh](https://example.org/remote) [Độc](javascript:alert%281%29) [Tệp](file:///tmp/a) ' +
    '[Tốt](https://example.org/ok) [S2](https://fake.invalid)', [{ ...web, url: 'javascript:alert(1)' }])])
  const entry = page.locator('article')
  await expect(entry.getByRole('link')).toHaveCount(1)
  await expect(entry.getByRole('link')).toHaveAttribute('href', 'https://example.org/ok')
  await expect(entry.locator('img,script')).toHaveCount(0)
  expect(await page.evaluate(() => 'bad' in window)).toBe(false)
  await page.getByRole('button', { name: 'Xem nguồn S2' }).click()
  await expect(page.getByRole('dialog').getByRole('link')).toHaveCount(0)
})

test('copy uses visible text and trusted sources and reports clipboard denial', async ({ page }) => {
  await page.addInitScript(() => {
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: {
      writeText(text: string) { document.body.dataset.copied = text },
    } })
  })
  await open(page, [answer('m', '### Tiêu đề\n\n**Kết quả** [S2 — fake.invalid](https://fake.invalid)', [web])])
  const copy = page.getByRole('button', { name: 'Sao chép câu trả lời' })
  await copy.click()
  await expect(copy).toContainText('Đã sao chép')
  const text = await page.locator('body').getAttribute('data-copied')
  expect(text).toContain('Tiêu đề')
  expect(text).toContain('Kết quả')
  expect(text).toContain('Nguồn\n[S2]')
  expect(text).toContain(web.url)
  expect(text).not.toMatch(/###|\*\*|fake.invalid/)
  await page.evaluate(() => Object.defineProperty(navigator, 'clipboard', { value: undefined }))
  await copy.click()
  await expect(copy).toContainText('Không thể sao chép')
})

test('long answer opens at its beginning', async ({ page }) => {
  await open(page, [answer('m', '### Đầu câu trả lời\n\n' + 'Nội dung dài.\n\n'.repeat(45) + 'Phần cuối')])
  await expect(page.getByRole('heading', { name: 'Đầu câu trả lời' })).toBeInViewport()
  await expect(page.getByText('Phần cuối')).not.toBeInViewport()
})
