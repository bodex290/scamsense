// Mirrors ml/textprep.py. tests/textprep.test.ts checks both against shared/parity.json.
import confusables from '../../../shared/confusables.json'

const CONFUSABLES = confusables as Record<string, string>
const INVISIBLE = /[\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180b-\u180e\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufe00-\ufe0f\ufeff]/g
const SPACED = /(?<![A-Za-z0-9])(?:[A-Za-z0-9][ .\-_*]){3,}[A-Za-z0-9](?![A-Za-z0-9])/g
const LEET: Record<string, string> = { '0': 'o', '1': 'i', '3': 'e', '4': 'a', '5': 's', '7': 't', '@': 'a', $: 's' }
const LEET_WORD = /[A-Za-z0-9@$]*[A-Za-z][A-Za-z0-9@$]*/g

const URL_SRC =
  '<url>|(?:https?://|www\\.)\\S+|(?<![\\p{L}\\p{N}_])(?:[a-z0-9-]+\\.)+(?:com|net|org|info|uk|co|io|me|ly|gl|cc|xyz|top|site|online|shop|live|app|link|click|test|example)(?![\\p{L}\\p{N}_])(?:/\\S*)?'
const EMAIL_SRC = '<email_address>|(?<![\\p{L}\\p{N}_])[\\p{L}\\p{N}_.+-]+@[\\p{L}\\p{N}_-]+(?:\\.[\\p{L}\\p{N}_-]+)+(?![\\p{L}\\p{N}_])'
const PHONE = /<phone_number>|(?<![\p{L}\p{N}_£$€.])\+?\d(?:[ -]?\d){8,13}(?![\p{L}\p{N}_])/giu
export const findUrls = () => new RegExp(URL_SRC, 'giu')

function unleet(w: string): string {
  const chars = [...w]
  const letters = chars.filter((c) => /[A-Za-z]/.test(c)).length
  const odd = chars.filter((c) => c in LEET).length
  if (odd === 0 || letters < 3 || letters <= odd || !/[A-Za-z][0-9@$]+[A-Za-z]/.test(w)) return w
  return chars.map((c) => LEET[c] ?? c).join('')
}

/** Undo disguises: look-alike letters, hidden characters, spaced-out words, digits for letters. */
export function harden(text: string): string {
  let t = text.normalize('NFKC').replace(INVISIBLE, '')
  t = [...t].map((c) => CONFUSABLES[c] ?? c).join('')
  t = t.replace(SPACED, (m) => (/^\d+$/.test(m.replace(/[ -]/g, '')) ? m : m.replace(/[ .\-_*]/g, '')))
  let out = ''
  let last = 0
  for (const m of t.matchAll(new RegExp(`${URL_SRC}|${EMAIL_SRC}`, 'giu'))) {
    out += t.slice(last, m.index).replace(LEET_WORD, unleet) + m[0] // never rewrite links
    last = m.index + m[0].length
  }
  return out + t.slice(last).replace(LEET_WORD, unleet)
}

// Phones type curly quotes and emoji; the training corpora are too old to contain them. See ml/textprep.py.
const PUNCT: Record<string, string> = { '\u2018': "'", '\u2019': "'", '\u201c': '"', '\u201d': '"', '\u2013': '-', '\u2014': '-', '\u2026': '...' }
const EMOJI = /[\u2190-\u21ff\u2300-\u27bf\u2b00-\u2bff\u{1f000}-\u{1faff}]/gu

/** Replace links, emails, phone numbers and digits with neutral tokens. */
export function canonicalise(text: string): string {
  return text
    .replace(/[\u2018\u2019\u201c\u201d\u2013\u2014\u2026]/g, (c) => PUNCT[c])
    .replace(EMOJI, ' ')
    .replace(new RegExp(EMAIL_SRC, 'giu'), ' emailtoken ')
    .replace(findUrls(), ' linktoken ')
    .replace(PHONE, ' phonetoken ')
    .replace(/[0-9]/g, '0')
    .replace(/\s+/g, ' ')
    .trim()
    .toLowerCase()
}

export const prepare = (text: string) => canonicalise(harden(text))
