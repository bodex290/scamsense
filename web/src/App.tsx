import { useEffect, useRef, useState } from 'react'
import { Benchmark } from './Benchmark'
import { Classifier, type Result, type Verdict } from './engine/classifier'
import { buildReport } from './engine/report'
import { localVoice } from './engine/speech'

const HEADLINE: Record<Verdict, string> = { scam: 'Likely a scam', unsure: 'Not sure about this one', clear: 'No scam signs found' }
const ADVICE: Record<Verdict, string> = {
  scam: 'Don’t reply, pay or tap any links. If you have already sent money, call your bank now, or dial 159.',
  unsure: 'Check before you do anything. Contact the person or company using details you already have.',
  clear: 'This tool can miss scams. If the message asks for money or a code, still check with someone first.',
}
const EXAMPLES = [
  ['Family message', 'Hi mum, I smashed my phone and I’m using a friend’s. Can you text my new number 07700 900123 as soon as you can? It’s urgent x'],
  ['Delivery message', 'Royal Mail: your package has a £2.99 shipping fee. Pay now at royalmail-fees.example/pay or it will be returned today.'],
  ['Everyday message', 'Running late, order me a pint and I’ll get the next round'],
]

export default function App() {
  const engine = useRef<Classifier | null>(null)
  const heading = useRef<HTMLHeadingElement>(null)
  const [status, setStatus] = useState<'loading' | 'ready' | 'failed'>('loading')
  const [text, setText] = useState('')
  const [error, setError] = useState('')
  const [checked, setChecked] = useState<{ text: string; result: Result } | null>(null)
  const [voice, setVoice] = useState<SpeechSynthesisVoice>()

  useEffect(() => {
    let live = true
    Classifier.load().then((c) => { if (live) { engine.current = c; setStatus('ready') } }, (e) => { console.error(e); if (live) setStatus('failed') })
    const find = () => setVoice(localVoice(speechSynthesis.getVoices()))
    if ('speechSynthesis' in window) { find(); speechSynthesis.addEventListener('voiceschanged', find) }
    return () => { live = false; if ('speechSynthesis' in window) speechSynthesis.removeEventListener('voiceschanged', find) }
  }, [])

  useEffect(() => { if (checked) heading.current?.focus() }, [checked])

  async function check() {
    if (!text.trim()) return setError('Paste a message first.')
    if (!engine.current) return setError('The checker is still loading. Try again in a moment.')
    setError('')
    setChecked({ text, result: await engine.current.check(text) })
  }

  function speak(r: Result) {
    if (!voice) return
    const u = new SpeechSynthesisUtterance([HEADLINE[r.verdict], ...r.tactics.map((t) => `${t.name}. ${t.why} ${t.act}`), ADVICE[r.verdict]].join('. '))
    u.voice = voice
    speechSynthesis.cancel()
    speechSynthesis.speak(u)
  }

  const r = checked?.result
  return (
    <>
      <header><div className="wrap bar"><img src="/icon.svg" alt="" width="28" height="28" /><span className="brand">ScamSense</span></div></header>
      <main className="wrap">
        <h1>Is this message a scam?</h1>
        <p className="lead">Paste it here. The check runs on your phone, and the message is never sent anywhere.</p>
        <label htmlFor="message">Message</label>
        <textarea id="message" rows={5} value={text} onChange={(e) => { setText(e.target.value); setError('') }} aria-describedby="error" aria-invalid={!!error} autoComplete="off" />
        <p id="error" className="error" aria-live="polite">{error}</p>
        <div className="actions">
          <button className="primary" onClick={check}>Check message</button>
          {(text || checked) && <button onClick={() => { setText(''); setChecked(null); setError('') }}>Clear</button>}
          <span className="status" aria-live="polite">{status === 'loading' ? 'Loading checker…' : status === 'failed' ? 'The checker could not be loaded safely, so it is switched off. Reload to try again.' : ''}</span>
        </div>
        {!checked && (
          <div className="examples"><p>Or try an example</p>
            {EXAMPLES.map(([name, body]) => <button key={name} onClick={() => { setText(body); setError('') }}>{name}</button>)}
          </div>
        )}
        {r && (
          <section className={`result ${r.verdict}`} aria-labelledby="verdict" data-testid="result">
            <h2 id="verdict" ref={heading} tabIndex={-1}>{HEADLINE[r.verdict]}</h2>
            <p className="advice">{ADVICE[r.verdict]}</p>
            {r.tactics.length > 0 && <><h3>How it’s trying to work on you</h3>
              <ul>{r.tactics.map((t) => <li key={t.id}><strong>{t.name}</strong><span>{t.why}</span><span className="act">{t.act}</span></li>)}</ul></>}
            {voice && <button onClick={() => speak(r)}>Read aloud</button>}
            {r.verdict !== 'clear' && <Report key={checked!.text} text={checked!.text} result={r} />}
          </section>
        )}
        {location.search.includes('bench') && status === 'ready' && <Benchmark check={(m) => engine.current!.check(m)} />}
      </main>
      <footer className="wrap">University proof of concept, not a finished safety product. It can be wrong in both directions.</footer>
    </>
  )
}

function Report({ text, result }: { text: string; result: Result }) {
  const [open, setOpen] = useState(false)
  return (
    <div className="report">
      <button aria-expanded={open} onClick={() => setOpen(!open)}>{open ? 'Hide report preview' : 'See what a report would share'}</button>
      {open && <><p>This is all your bank’s fraud team would get. Your message, your details and the sender’s number are left out. This demo doesn’t send reports.</p>
        <pre data-testid="report" tabIndex={0} aria-label="Report contents">{JSON.stringify(buildReport(text, result.tactics), null, 2)}</pre></>}
    </div>
  )
}
