import { cleanup, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, expect, test, vi } from 'vitest'
import { App } from './App'

afterEach(() => { cleanup(); vi.unstubAllGlobals() })

test('direct chat displays loading then a recoverable error', async () => {
  vi.stubGlobal('fetch', vi.fn(async (url: URL) => url.pathname.endsWith('/conversations')
    ? Response.json({ items: [] }) : new Response(null, { status: 503 })))
  render(<MemoryRouter initialEntries={['/chat/fixture']}><App /></MemoryRouter>)
  expect(screen.getByRole('status').textContent).toContain('Đang tải')
  expect((await screen.findByRole('alert')).textContent).toContain('Tải lại')
})

test('new chat resets the draft without creating a database row', async () => {
  const fetch = vi.fn(async (_url: URL, _options: RequestInit) => Response.json({ items: [] }))
  vi.stubGlobal('fetch', fetch)
  render(<MemoryRouter><App /></MemoryRouter>)
  screen.getByRole('button', { name: /vượt đèn đỏ/ }).click()
  await screen.findByDisplayValue(/vượt đèn đỏ/)
  screen.getByRole('link', { name: 'Chat mới' }).click()
  await screen.findByDisplayValue('')
  expect(fetch.mock.calls.every(call => call[1].method === 'GET')).toBe(true)
})
