// Text handling shared by the browser (live counter) and the server (billing).

// Characters used to fool detectors: invisible ones, and look-alike letters.
const INVISIBLE = /[\u00AD\u034F\u061C\u115F\u1160\u17B4\u17B5\u180E\u200B-\u200F\u202A-\u202E\u2060-\u2064\u2066-\u206F\uFE00-\uFE0F\uFEFF]/g
const LOOKALIKES: Record<string, string> = {
  а: 'a', е: 'e', о: 'o', р: 'p', с: 'c', у: 'y', х: 'x', і: 'i', ј: 'j', ѕ: 's', һ: 'h', ԁ: 'd', ӏ: 'l',
  А: 'A', В: 'B', Е: 'E', К: 'K', М: 'M', Н: 'H', О: 'O', Р: 'P', С: 'C', Т: 'T', Х: 'X', І: 'I', Ј: 'J', Ѕ: 'S', У: 'Y',
  ο: 'o', α: 'a', ν: 'v', ρ: 'p', Α: 'A', Β: 'B', Ε: 'E', Ζ: 'Z', Η: 'H', Ι: 'I', Κ: 'K', Μ: 'M', Ν: 'N', Ο: 'O', Ρ: 'P', Τ: 'T', Υ: 'Y', Χ: 'X',
}

export interface CleanText {
  text: string
  hidden: number // invisible characters removed plus look-alike letters replaced
}

export function cleanText(raw: string): CleanText {
  let hidden = 0
  let text = raw.normalize('NFC').replace(/\r\n?/g, '\n')
  // Keep joiners and variation selectors that belong to an emoji.
  text = text.replace(/\p{Extended_Pictographic}[\u200D\uFE0F\p{Extended_Pictographic}\p{Emoji_Modifier}]*/gu, ' ')
  text = text.replace(INVISIBLE, () => (hidden++, ''))
  // Only swap letters inside words that also contain Latin letters, so real Russian
  // or Greek words are left alone.
  text = text.replace(/[\p{L}]+/gu, (word) => {
    if (!/[A-Za-z]/.test(word)) return word
    return word.replace(/[\u0370-\u03FF\u0400-\u052F]/g, (c) => {
      const latin = LOOKALIKES[c]
      if (latin) hidden++
      return latin ?? c
    })
  })
  text = text
    .replace(/[\u0000-\u0008\u000B-\u001F\u007F]/g, ' ')
    .replace(/[^\S\n]+/g, ' ')
    .replace(/ ?\n ?/g, '\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim()
  return { text, hidden }
}

// Whitespace words, with a floor based on length so text with the spaces taken out
// cannot slip under the allowance.
export function countWords(text: string): number {
  const words = text.match(/\S+/g)?.filter((w) => /[\p{L}\p{N}]/u.test(w)) ?? []
  const letters = words.reduce((n, w) => n + w.length, 0)
  return Math.max(words.length, Math.ceil(letters / 14))
}

export function looksEnglish(text: string): boolean {
  const letters = text.match(/\p{L}/gu)?.length ?? 0
  if (!letters) return false
  if ((text.match(/[A-Za-z]/g)?.length ?? 0) / letters < 0.85) return false
  const words = text.toLowerCase().match(/[a-z']+/g) ?? []
  const common = words.filter((w) => COMMON.has(w)).length
  return common / Math.max(1, words.length) >= 0.14
}
const COMMON = new Set(
  'the of and to in is that it for was as with be by on not he his but at are this have from or had an they which one you were all her she there would their we him been has when who will no more if out so what up said its about than into them can only other time new some could these two may first then do any like my now over such our even most me after also did many before must through back where much your way well down should because each just those people how too little good very make world still see own work long here get both between life being under never day same another know while last might us great old year off come since against go came right used take three i a'.split(' '),
)

export interface Sentence {
  start: number
  end: number
  words: number
}

// Offsets rather than copies, so the interface can rebuild the text exactly.
export function splitSentences(text: string): Sentence[] {
  const out: Sentence[] = []
  const segmenter = new Intl.Segmenter('en', { granularity: 'sentence' })
  for (const { segment, index } of segmenter.segment(text)) {
    const lead = segment.length - segment.trimStart().length
    const body = segment.trim()
    if (!body) continue
    // Break up text with no punctuation so one "sentence" cannot fill a window.
    const pieces = body.match(/(?:\S+\s+){0,59}\S+/g) ?? [body]
    let at = index + lead
    for (const piece of pieces) {
      const start = text.indexOf(piece, at)
      out.push({ start, end: start + piece.length, words: countWords(piece) })
      at = start + piece.length
    }
  }
  return out
}
