import { expect, test } from '@playwright/test'

test('isolated Supabase chat across tabs', async ({ page, context, request }) => {
  const api = process.env.P4_TEST_API
  test.skip(!api, 'Run through the isolated Python integration fixture')
  test.setTimeout(140_000)
  const endpoint = api + '/api/v1/conversations'
  const question = 'slow'
  await page.goto('/')
  const box = page.getByRole('textbox')
  await box.fill(question)
  await box.press('Enter')
  await expect(page).toHaveURL(/chat\/[a-f0-9-]+$/, { timeout: 25_000 })
  const id = page.url().split('/').at(-1)
  const url = endpoint + '/' + id
  try {
    await expect(page.getByText('Đang chuẩn bị câu hỏi')).toBeVisible({ timeout: 25_000 })
    await page.getByRole('button', { name: 'Dừng' }).click()
    await expect(page.getByText('Đã dừng')).toBeVisible({ timeout: 20_000 })
    await page.reload()
    await page.getByRole('button', { name: 'Thử lại' }).click({ timeout: 20_000 })
    await expect(page.getByText(question + ' [S1]')).toBeVisible({ timeout: 35_000 })
    await expect(page.getByText('Đã dừng')).toHaveCount(0)
    const history = await request.get(url + '/messages')
    expect((await history.json()).items.map((message: {status: string}) => message.status))
      .toEqual(['accepted', 'cancelled', 'completed'])
    await page.getByRole('button', { name: 'Tùy chọn ' + question }).click()
    await page.getByText('Đổi tên').click()
    const input = page.getByRole('textbox', { name: 'Tên hội thoại' })
    await input.fill('Kiểm thử lịch sử')
    await input.press('Enter')
    const heading = { name: 'Kiểm thử lịch sử' }
    await expect(page.getByRole('heading', heading)).toBeVisible({ timeout: 15_000 })
    await page.reload()
    await expect(page.getByRole('heading', heading)).toBeVisible({ timeout: 15_000 })
    const second = await context.newPage()
    await second.goto('/chat/' + id)
    await expect(second.getByText(question + ' [S1]')).toBeVisible({ timeout: 15_000 })
    await expect(second.getByRole('heading', heading)).toBeVisible()
    await second.getByRole('button', { name: 'Tùy chọn Kiểm thử lịch sử' }).click()
    await second.getByText('Xóa', { exact: true }).click()
    await second.getByRole('button', { name: 'Xóa vĩnh viễn' }).click()
    await expect(second).toHaveURL(/localhost:5174\/$/, { timeout: 15_000 })
    expect((await request.get(url)).status()).toBe(404)
    await page.reload()
    await expect(page.getByRole('alert')).toContainText('Không tìm thấy cuộc trò chuyện')
  } finally {
    await request.delete(url)
  }
})
