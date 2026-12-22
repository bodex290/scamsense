import * as ort from 'onnxruntime-web/wasm'
import manifestJson from './manifest.json'
import { verify } from './integrity'
import { TACTICS, type Tactic } from './tactics'
import { prepare } from './textprep'
import { WordPiece } from './tokenizer'

type Manifest = { name: string; threshold: number; lureThresholds: number[]; maxLength: number; bytes: number; sha256: Record<string, string> }
export const manifest: Manifest = manifestJson // bundled with the app code, so a swapped model file cannot bring its own hash

export type Verdict = 'scam' | 'unsure' | 'clear'
export type Result = { verdict: Verdict; scamScore: number; tactics: Tactic[]; ms: number }

ort.env.wasm.numThreads = 1

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x))

/** logits: genuine, spam, scam, then seven tactics. "Unsure" is the band under the alarm threshold where scam still leads. */
export function interpret(z: number[], m: Pick<Manifest, 'threshold' | 'lureThresholds'>): Omit<Result, 'ms'> {
  const e = z.slice(0, 3).map((v) => Math.exp(v - Math.max(...z.slice(0, 3))))
  const scamScore = e[2] / (e[0] + e[1] + e[2])
  const verdict: Verdict = scamScore >= m.threshold ? 'scam' : scamScore >= Math.min(0.5, m.threshold / 2) ? 'unsure' : 'clear'
  const tactics = verdict === 'clear' ? [] : TACTICS.filter((_, i) => sigmoid(z[3 + i]) >= m.lureThresholds[i])
  return { verdict, scamScore, tactics }
}

export class Classifier {
  private session: ort.InferenceSession
  private tokenizer: WordPiece
  private constructor(session: ort.InferenceSession, tokenizer: WordPiece) { this.session = session; this.tokenizer = tokenizer }

  static async load(): Promise<Classifier> {
    const get = async (f: string) => {
      const r = await fetch(`/model/${f}`)
      if (!r.ok) throw new Error(`Could not load ${f}`)
      const b = await r.arrayBuffer()
      await verify(f, b, manifest.sha256[f])
      return b
    }
    const [model, vocab] = await Promise.all([get('model.onnx'), get('vocab.txt')])
    const c = new Classifier(await ort.InferenceSession.create(model, { executionProviders: ['wasm'] }), new WordPiece(new TextDecoder().decode(vocab), manifest.maxLength))
    await c.check('warm up')
    return c
  }

  async check(message: string): Promise<Result> {
    const start = performance.now()
    const ids = this.tokenizer.encode(prepare(message))
    const dims = [1, ids.length]
    const out = await this.session.run({
      input_ids: new ort.Tensor('int64', BigInt64Array.from(ids.map(BigInt)), dims),
      attention_mask: new ort.Tensor('int64', new BigInt64Array(ids.length).fill(1n), dims),
    })
    return { ...interpret([...(out.logits.data as Float32Array)], manifest), ms: performance.now() - start }
  }
}
