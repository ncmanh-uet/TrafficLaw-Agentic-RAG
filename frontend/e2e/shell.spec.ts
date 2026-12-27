import { test, expect } from '@playwright/test'

test('welcome and keyboard navigation', async ({ page }, info) => {
  await page.route('**/api/v1/conversations', route => route.fulfill({ json: { items: [] } }))
  await page.goto('/')
  await expect(page.getByRole('heading', { name: 'Bạn muốn hỏi gì về luật giao thông?' })).toBeVisible()
  await page.getByRole('button', { name: /vượt đèn đỏ/ }).click()
  await expect(page.getByRole('textbox')).toHaveValue(/vượt đèn đỏ/)
  if (info.project.name === 'mobile') {
    await page.getByRole('button', { name: 'Mở menu' }).click()
    await expect(page.getByRole('link', { name: 'Chat mới' })).toBeVisible()
    await page.keyboard.press('Escape')
    await expect(page.getByRole('button', { name: 'Mở menu' })).toBeFocused()
  }
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true)
  await page.screenshot({ path: 'test-results/' + info.project.name + '.png' })
})

test('direct URL, reload and missing chat', async ({ page }) => {
  await page.route('**/api/v1/conversations', route => route.fulfill({ json: { items: [] } }))
  await page.route('**/api/v1/conversations/fixture/messages', route => route.fulfill({ json: { items: [] } }))
  await page.route('**/api/v1/conversations/*', route => route.fulfill({
    json: { id: 'fixture', title: 'Giấy phép lái xe', active_run_id: null },
  }))
  await page.goto('/chat/fixture')
  await expect(page.getByRole('heading', { name: 'Giấy phép lái xe' })).toBeVisible()
  await page.reload()
  await expect(page.getByRole('heading', { name: 'Giấy phép lái xe' })).toBeVisible()
  await page.route('**/api/v1/conversations/missing', route => route.fulfill({ status: 404, json: {} }))
  await page.goto('/chat/missing')
  await expect(page.getByRole('alert')).toContainText('Không tìm thấy cuộc trò chuyện')
  await page.getByRole('link', { name: 'Về trang chính' }).click()
  await expect(page.getByRole('textbox')).toBeVisible()
})
