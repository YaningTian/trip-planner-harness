import { readFileSync } from 'node:fs'
import { gzipSync } from 'node:zlib'

const html = readFileSync(new URL('../dist/index.html', import.meta.url), 'utf8')
const match = html.match(/<script[^>]+src="([^"]+\.js)"/)
if (!match) throw new Error('Unable to locate the initial JavaScript entry in dist/index.html')
const entry = readFileSync(new URL(`../dist/${match[1].replace(/^\//, '')}`, import.meta.url))
const gzipBytes = gzipSync(entry).byteLength
const limit = 300 * 1024
if (gzipBytes > limit) {
  throw new Error(`Initial JavaScript gzip size ${gzipBytes} exceeds ${limit} bytes`)
}
if (/html2canvas|jspdf/i.test(html)) {
  throw new Error('Export libraries must not be eagerly referenced by index.html')
}
console.log(`Initial JavaScript gzip size: ${(gzipBytes / 1024).toFixed(1)} KiB (limit 300 KiB)`)
