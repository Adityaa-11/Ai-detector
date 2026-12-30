import { describe, expect, it } from 'vitest'
import { cleanText, countWords, looksEnglish, splitSentences } from '../lib/text'
import { splitPassages } from '../lib/detector'
import { safePath } from '../lib/safe-path'
import { effectivePlan, nextReset, planFromProduct, type SubscriptionRow } from '../lib/plans'

const ESSAY = 'The river was high that spring, and nobody in town would say why. '.repeat(40)

describe('cleanText', () => {
  it('removes invisible characters and counts them', () => {
    expect(cleanText('he\u200Bllo wo\u00ADrld')).toEqual({ text: 'hello world', hidden: 2 })
  })
  it('swaps look-alike letters inside Latin words only', () => {
    expect(cleanText('p\u0430per')).toEqual({ text: 'paper', hidden: 1 })
    expect(cleanText('привет')).toEqual({ text: 'привет', hidden: 0 })
  })
  it('does not treat emoji parts as hidden characters', () => {
    expect(cleanText('nice 👩‍👩‍👧 work ❤️ ok').hidden).toBe(0)
  })
  it('normalises line endings and blank lines', () => {
    expect(cleanText('a\r\n\r\n\r\n\r\nb').text).toBe('a\n\nb')
  })
})

describe('countWords', () => {
  it('ignores stray punctuation', () => expect(countWords('one - two , three')).toBe(3))
  it('cannot be dodged by deleting spaces', () =>
    expect(countWords(ESSAY.replace(/ /g, ''))).toBeGreaterThan(100))
  it('is zero for nothing', () => expect(countWords('  \n ')).toBe(0))
})

describe('looksEnglish', () => {
  it('accepts English', () => expect(looksEnglish(ESSAY)).toBe(true))
  it('rejects other languages', () => {
    expect(looksEnglish('El río estaba muy alto aquella primavera y nadie en el pueblo quería decir por qué ocurría. '.repeat(8))).toBe(false)
    expect(looksEnglish('这是一个关于春天的故事。'.repeat(30))).toBe(false)
  })
  it('rejects gibberish', () => expect(looksEnglish('lorem ipsum dolor sit amet '.repeat(20))).toBe(false))
})

describe('splitting', () => {
  it('gives offsets that cover every word', () => {
    const text = cleanText(`${ESSAY}\n\n${ESSAY}`).text
    const passages = splitPassages(text)
    expect(passages.map((p) => text.slice(p.start, p.end)).join(' ').split(/\s+/)).toEqual(text.split(/\s+/))
    for (const p of passages) expect(p.words).toBeLessThanOrEqual(250)
  })
  it('breaks up text with no punctuation', () => {
    const text = 'word '.repeat(1000).trim()
    expect(splitSentences(text).every((s) => s.words <= 60)).toBe(true)
    expect(splitPassages(text).length).toBeGreaterThan(4)
  })
  it('handles repeated sentences', () => {
    const text = 'Same line here. Same line here. Same line here.'
    expect(new Set(splitSentences(text).map((s) => s.start)).size).toBe(3)
  })
})

describe('safePath', () => {
  it.each(['//evil.com', 'https://evil.com', '/\\evil.com', 'javascript:alert(1)', '', null])('blocks %s', (v) =>
    expect(safePath(v)).toBe('/'))
  it('keeps local paths', () => expect(safePath('/pricing?interval=year')).toBe('/pricing?interval=year'))
})

describe('plans', () => {
  const sub = (status: string) => ({ plan: 'pro', status }) as SubscriptionRow
  it.each(['active', 'trialing', 'past_due'])('%s keeps access', (s) => expect(effectivePlan(sub(s))).toBe('pro'))
  it.each(['canceled', 'unpaid', 'incomplete', 'incomplete_expired', 'paused', 'none'])('%s has no access', (s) =>
    expect(effectivePlan(sub(s))).toBe('free'))
  it('treats no row as free', () => expect(effectivePlan(null)).toBe('free'))
  it('rejects unknown products', () => expect(planFromProduct('prod_other')).toBeNull())
  it('rolls the reset into January', () =>
    expect(nextReset(new Date('2026-12-30T23:59:59Z'))).toBe('2027-01-01T00:00:00.000Z'))
})
