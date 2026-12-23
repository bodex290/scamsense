/** BERT uncased WordPiece. Written here (about 50 lines) instead of adding a large dependency to a privacy tool. */
export class WordPiece {
  private vocab = new Map<string, number>()
  private maxLength: number
  constructor(vocabText: string, maxLength: number) {
    vocabText.split('\n').forEach((w, i) => { if (w !== '') this.vocab.set(w, i) })
    this.maxLength = maxLength
  }

  private words(text: string): string[] {
    const clean = text.replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f\ufffd]|\p{Cf}|\p{Co}/gu, '')
    const plain = clean.toLowerCase().normalize('NFD').replace(/\p{Mn}/gu, '')
    return plain.replace(/[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]/g, ' $& ').replace(/[!-/:-@[-`{-~]|\p{P}/gu, ' $& ').split(/\s+/).filter(Boolean)
  }

  private pieces(word: string): string[] {
    const chars = [...word]
    if (chars.length > 100) return ['[UNK]']
    const out: string[] = []
    let start = 0
    while (start < chars.length) {
      let end = chars.length
      let hit = ''
      while (start < end) {
        const s = (start > 0 ? '##' : '') + chars.slice(start, end).join('')
        if (this.vocab.has(s)) { hit = s; break }
        end--
      }
      if (!hit) return ['[UNK]']
      out.push(hit)
      start = end
    }
    return out
  }

  encode(text: string): number[] {
    const p = this.words(text).flatMap((w) => this.pieces(w)).slice(0, this.maxLength - 2)
    return ['[CLS]', ...p, '[SEP]'].map((t) => this.vocab.get(t)!)
  }
}
