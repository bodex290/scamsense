import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import parity from '../../shared/parity.json'
import manifest from '../src/engine/manifest.json'
import { interpret } from '../src/engine/classifier'
import { sha256Hex, verify } from '../src/engine/integrity'
import { buildReport } from '../src/engine/report'
import { localVoice } from '../src/engine/speech'
import { TACTICS } from '../src/engine/tactics'
import { harden, prepare } from '../src/engine/textprep'
import { WordPiece } from '../src/engine/tokenizer'

describe('matches the Python training pipeline', () => {
  const tok = new WordPiece(readFileSync('public/model/vocab.txt', 'utf8'), manifest.maxLength)
  it.each(parity.cases)('$text', (c) => {
    expect(prepare(c.text)).toBe(c.prepared)
    expect(tok.encode(c.prepared)).toEqual(c.ids)
  })
})

describe('harden undoes disguises', () => {
  it.each([
    ['look-alike letters', 'Rоyаl Mаіl', 'Royal Mail'],
    ['hidden characters', 'pay\u200bment', 'payment'],
    ['spaced-out letters', 'your p a r c e l now', 'your parcel now'],
    ['digits for letters', 'acc0unt l0cked', 'account locked'],
  ])('%s', (_, dirty, clean) => expect(harden(dirty)).toBe(clean))
  it.each(['£50', '2pm', 'W1A 1AA', '07700 900123', 'https://a1b2c3.example/x0x'])('leaves %s alone', (s) => expect(harden(s)).toBe(s))
})

describe('opt-in report', () => {
  const msg = 'Hi Jane Doe, pay £2.99 at https://jane-doe.parcel-fee.info/u/jane@mail.com?ref=07700900123 or call 07700 900123'
  const r = buildReport(msg, [TACTICS[0]], new Date('2026-12-22'))
  it('keeps only the domain, the tactic and the week', () => expect(r).toEqual({ version: 1, week: '2026-W52', domains: ['parcel-fee.info'], tactics: ['authority'] }))
  it('contains nothing that identifies a person', () => expect(JSON.stringify(r)).not.toMatch(/jane|doe|07700|2\.99|mail\.com/i))
})

describe('model integrity', () => {
  it('the bundled hash matches the file', async () => {
    const f = readFileSync('public/model/model.onnx')
    expect(await sha256Hex(new Uint8Array(f).buffer)).toBe(manifest.sha256['model.onnx'])
  })
  it('rejects a file with one byte changed', async () => {
    const f = new Uint8Array(readFileSync('public/model/model.onnx')); f[1000] ^= 1
    await expect(verify('model.onnx', f.buffer, manifest.sha256['model.onnx'])).rejects.toThrow('Integrity check failed')
  })
})

it('never picks a voice that sends text to a server', () => {
  const v = (lang: string, localService: boolean) => ({ lang, localService }) as SpeechSynthesisVoice
  expect(localVoice([v('en-GB', false), v('en-US', true)])?.lang).toBe('en-US')
  expect(localVoice([v('en-GB', false)])).toBeUndefined()
})

it('names no tactics when the message looks clear', () => {
  const m = { threshold: 0.8, lureThresholds: Array(7).fill(0.5) }
  expect(interpret([5, 0, 0, 9, 9, 9, 9, 9, 9, 9], m)).toMatchObject({ verdict: 'clear', tactics: [] })
  expect(interpret([0, 0, 9, 9, -9, -9, -9, -9, -9, -9], m)).toMatchObject({ verdict: 'scam', tactics: [{ id: 'authority' }] })
})
