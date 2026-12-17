import { describe, expect, it } from 'vitest'
import { hotelNights, travelDateRange } from './travel'

describe('travel display helpers', () => {
  it('calculates hotel nights without counting the return day', () => {
    expect(hotelNights('2026-11-01', '2026-11-02')).toBe(1)
    expect(hotelNights('2026-11-01', '2026-11-01')).toBe(0)
  })

  it('keeps one-way and round-trip date labels compatible', () => {
    expect(travelDateRange('2026-11-01')).toBe('2026-11-01')
    expect(travelDateRange('2026-11-01', '2026-11-02')).toBe('2026-11-01 至 2026-11-02')
  })
})
