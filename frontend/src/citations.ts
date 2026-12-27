import type { PhrasingContent, Root } from 'mdast'
import { SKIP, visit } from 'unist-util-visit'
import type { Citation } from './api/types'

export function safeUrl(value?: string | null) {
  if (!value || !/^https?:\/\//i.test(value) || /[\s\x00-\x1f\\]/.test(value)) return undefined
  try {
    const url = new URL(value)
    if (!url.username && !url.password) return url.href
  } catch {
    return undefined
  }
}

function citationNodes(label: string): PhrasingContent[] {
  const ids = label.match(/S\d+/gi) ?? []
  return ids.map(id => ({
    type: 'text', value: id.toUpperCase(),
    data: { hName: 'button', hProperties: { value: id.toUpperCase() } },
  }))
}

// Work on parsed Markdown, leaving code spans and ordinary link labels intact.
export function remarkCitations() {
  return (tree: Root) => {
    visit(tree, node => node.type === 'text' || node.type === 'link', (node, index, parent) => {
      if (index === undefined || !parent) return
      const parts: PhrasingContent[] = []
      if (node.type === 'link') {
        const label = node.children.length === 1 && node.children[0].type === 'text'
          ? node.children[0].value : ''
        const match = /^\s*(S\d+(?:\s*[,;]\s*S\d+)*)(?:\s*[—–-]\s*.+)?\s*$/i.exec(label)
        if (!match) return SKIP
        parts.push(...citationNodes(match[1]))
      } else if (node.type === 'text') {
        let offset = 0
        const pattern = /\[\s*(S\d+(?:\s*[,;]\s*S\d+)*)(?:\s*[—–-]\s*[^\]\r\n]+)?\s*\]/gi
        for (const match of node.value.matchAll(pattern)) {
          if (match.index > offset) parts.push({ type: 'text', value: node.value.slice(offset, match.index) })
          parts.push(...citationNodes(match[1]))
          offset = match.index + match[0].length
        }
        if (!offset) return
        if (offset < node.value.length) parts.push({ type: 'text', value: node.value.slice(offset) })
      }
      parent.children.splice(index, 1, ...parts)
      return [SKIP, index + parts.length]
    })
  }
}

export function sourceDetails(source: Citation) {
  const date = source.effective_date?.split('-').reverse().join('/')
  return [
    ['Loại nguồn', source.source_type === 'internal' ? 'Văn bản pháp luật' : 'Trang web'],
    ['Vị trí', source.legal_locator],
    ['Mã văn bản', source.source_type === 'internal' ? source.document_id : null],
    ['Tên miền', source.domain],
    ['Ngày hiệu lực', date],
  ].filter(([, value]) => value)
}

export function copyText(body: string, sources: Citation[]) {
  const entries = sources.map(source => {
    const details = sourceDetails(source).map(([, value]) => value)
    return ['[' + source.source_id + ']', source.title, ...details, safeUrl(source.url)].filter(Boolean).join(' · ')
  })
  return entries.length ? body.trim() + '\n\nNguồn\n' + entries.join('\n') : body.trim()
}
