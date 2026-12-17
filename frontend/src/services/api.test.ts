import { afterEach, describe, expect, it, vi } from 'vitest'
import { getDeviceId, HEALTH_PATH, parseSseBlock, resolveApiBaseUrl, streamHarnessEvents } from './api'
import type { ConversationStreamEvent } from './api'

describe('API configuration', () => {
  it('uses the Vite proxy by default and removes a trailing slash', () => {
    expect(resolveApiBaseUrl()).toBe('')
    expect(resolveApiBaseUrl('https://api.example.test/')).toBe('https://api.example.test')
  })

  it('checks health through the proxied Harness API path', () => {
    expect(HEALTH_PATH).toBe('/api/harness/health')
  })

  it('persists a high-entropy anonymous device capability', () => {
    const values = new Map<string, string>()
    vi.stubGlobal('localStorage', {
      getItem: (key: string) => values.get(key) || null,
      setItem: (key: string, value: string) => values.set(key, value),
      removeItem: (key: string) => values.delete(key)
    })
    const first = getDeviceId()
    expect(first.length).toBeGreaterThanOrEqual(8)
    expect(getDeviceId()).toBe(first)
  })
})

describe('conversation SSE parser', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('parses the travel recommendation event', () => {
    const parsed = parseSseBlock<ConversationStreamEvent>('event: travel_recommendations\ndata: {"success":true,"cards":[]}\n', ['travel_recommendations'])
    expect(parsed?.event).toBe('travel_recommendations')
    expect(parsed?.data).toMatchObject({ success: true, cards: [] })
  })

  it('ignores internal or unknown events', () => {
    expect(parseSseBlock('event: tool_call\ndata: {"secret":"x"}\n', ['message'])).toBeNull()
  })

  it('parses a public Harness tool event with a durable sequence', () => {
    const parsed = parseSseBlock<{ event: string; data: { seq: number; payload: { tool: string } } }>(
      'event: tool_completed\ndata: {"run_id":"run-1","seq":7,"type":"tool_completed","timestamp":"2026-11-01T00:00:00Z","payload":{"tool":"查询天气"}}\n',
      ['tool_completed']
    )
    expect(parsed?.data.seq).toBe(7)
    expect(parsed?.data.payload.tool).toBe('查询天气')
  })

  it('returns the durable cursor so a waiting run resumes without replay', async () => {
    const body = 'event: run_started\ndata: {"run_id":"run-1","seq":8,"type":"run_started","timestamp":"2026-11-01T00:00:00Z","payload":{"status":"running"}}\n\n'
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(body, {
      status: 200,
      headers: { 'Content-Type': 'text/event-stream' }
    })))
    const events: ConversationStreamEvent[] = []
    const lastSeq = await streamHarnessEvents('run-1', event => events.push(event), 7)
    expect(lastSeq).toBe(8)
    expect(events[events.length - 1]).toMatchObject({ event: 'run_state', data: { run_id: 'run-1' } })
  })
})
