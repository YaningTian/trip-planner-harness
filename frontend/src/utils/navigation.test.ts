import { describe, expect, it } from 'vitest'
import { amapMarkerUrl, amapNavigationUrl, amapSearchUrl, safeExternalUrl } from './navigation'

describe('navigation links', () => {
  it('builds encoded Amap marker and navigation links', () => {
    const origin = { longitude: 116.397, latitude: 39.908 }
    const destination = { longitude: 116.403, latitude: 39.924 }
    expect(amapMarkerUrl(destination, '故宫').startsWith('https://uri.amap.com/marker?')).toBe(true)
    const navigation = new URL(amapNavigationUrl(destination, '故宫', origin, '天安门'))
    expect(navigation.searchParams.get('from')).toContain('天安门')
    expect(navigation.searchParams.get('to')).toContain('故宫')
    expect(new URL(amapSearchUrl('杭州东站', '杭州')).searchParams.get('keyword')).toBe('杭州东站')
  })

  it('only allows HTTPS product links', () => {
    expect(safeExternalUrl('https://www.fliggy.com/item')).toContain('https://')
    expect(safeExternalUrl('http://unsafe.example')).toBeUndefined()
    expect(safeExternalUrl('javascript:alert(1)')).toBeUndefined()
  })
})
