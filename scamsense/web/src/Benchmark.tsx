import { useState } from 'react'
import { manifest, type Result } from './engine/classifier'

/** Open /?bench on a real phone to measure speed and download size. */
export function Benchmark({ check }: { check: (m: string) => Promise<Result> }) {
  const [out, setOut] = useState('')
  async function run() {
    setOut('Running 200 checks…')
    const msg = 'Your parcel could not be delivered. Pay the £1.45 redelivery fee today at example.test or it will be returned to the sender.'
    const ms: number[] = []
    for (let i = 0; i < 200; i++) ms.push((await check(msg)).ms)
    ms.sort((a, b) => a - b)
    const files = performance.getEntriesByType('resource') as PerformanceResourceTiming[]
    const mb = (f: (r: PerformanceResourceTiming) => number) => (files.reduce((s, r) => s + f(r), 0) / 1e6).toFixed(1)
    setOut([`model: ${manifest.name}, ${(manifest.bytes / 1e6).toFixed(2)} MB`, `median: ${ms[100].toFixed(1)} ms`, `95th percentile: ${ms[190].toFixed(1)} ms`,
      `all files, unpacked: ${mb((r) => r.decodedBodySize)} MB`, `all files, downloaded this visit: ${mb((r) => r.transferSize)} MB`, navigator.userAgent].join('\n'))
  }
  return <section className="bench"><h2>Phone benchmark</h2><button onClick={run}>Run benchmark</button><pre data-testid="bench" tabIndex={0} aria-label="Benchmark results">{out}</pre></section>
}
