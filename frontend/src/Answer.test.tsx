import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, expect, test } from 'vitest'
import { Answer } from './Answer'
import { copyText, safeUrl } from './citations'
import type { Citation, Message } from './api/types'

const source: Citation = {
  source_id: 'S1', source_type: 'internal', title: 'Văn bản', document_id: '123',
  legal_locator: 'Điều 5', effective_date: '2025-01-01', url: null, domain: null,
}
afterEach(cleanup)

test('only absolute HTTP(S) links without credentials are allowed', () => {
  for (const value of ['javascript:alert(1)', 'data:text/html,test', 'file:///a', '//example.org',
    '/path', 'https://user@example.org', 'https://', 'https://host\\bad', 'https://x.invalid/ a']) {
    expect(safeUrl(value)).toBeUndefined()
  }
  expect(safeUrl('https://example.org/x')).toBe('https://example.org/x')
  expect(safeUrl('http://example.org/x')).toBe('http://example.org/x')
})

test('source list keeps legal metadata and never copies an unsafe URL', () => {
  const copied = copyText('Kết quả S1', [{ ...source, url: 'javascript:alert(1)' }])
  expect(copied).toContain('Nguồn\n[S1] · Văn bản')
  expect(copied).toContain('Điều 5')
  expect(copied).toContain('01/01/2025')
  expect(copied).not.toContain('javascript:')
})

test('citation groups are clickable but code is literal', () => {
  const message = { content: 'Kết quả [S1, S2] và `[S1]`', sources: [source] } as Message
  render(<Answer message={message} />)
  expect(screen.getByRole('button', { name: 'Xem nguồn S1' }).textContent).toBe('S1')
  expect(screen.getByRole('button', { name: 'Xem nguồn S2' }).textContent).toBe('[S2]')
  expect(screen.getByText('[S1]').tagName).toBe('CODE')
})
