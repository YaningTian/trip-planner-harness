import type { Location } from '@/types'

const AMAP_SOURCE = 'trip-planner'

export function safeExternalUrl (value?: string): string | undefined {
  if (!value) return undefined
  try {
    const url = new URL(value)
    return url.protocol === 'https:' ? url.toString() : undefined
  } catch {
    return undefined
  }
}

export function amapMarkerUrl (location: Location, name: string): string {
  const params = new URLSearchParams({
    position: `${location.longitude},${location.latitude}`,
    name,
    src: AMAP_SOURCE,
    coordinate: 'gaode',
    callnative: '0'
  })
  return `https://uri.amap.com/marker?${params.toString()}`
}

export function amapNavigationUrl (
  destination: Location,
  destinationName: string,
  origin?: Location,
  originName = ''
): string {
  const params = new URLSearchParams({
    to: `${destination.longitude},${destination.latitude},${destinationName}`,
    mode: 'transit',
    policy: '1',
    src: AMAP_SOURCE,
    coordinate: 'gaode',
    callnative: '0'
  })
  if (origin) params.set('from', `${origin.longitude},${origin.latitude},${originName}`)
  return `https://uri.amap.com/navigation?${params.toString()}`
}

export function amapSearchUrl (keyword: string, city = ''): string {
  const params = new URLSearchParams({ keyword, city, src: AMAP_SOURCE, callnative: '0' })
  return `https://uri.amap.com/search?${params.toString()}`
}
