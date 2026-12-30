'use client'
import Link from 'next/link'
import type { Detection, Verdict } from '@/lib/detector'
import type { PlanId } from '@/lib/plans'

export interface ScanResult extends Detection {
  text: string
  words: number
  hidden: number
  plan: PlanId
  used: number
  limit: number
}

const HEADLINE: Record<Verdict, string> = {
  human: 'Reads like a person wrote it',
  unclear: 'Not clear either way',
  ai: 'Reads like AI',
}
const MEANING: Record<Verdict, string> = {
  human: 'Most passages match human writing. Lightly edited or paraphrased AI text can still land here.',
  unclear: 'The checker sees some patterns common in AI text, but not enough to say. Plenty of human essays land here.',
  ai: 'Most passages match patterns common in AI text. People do get flagged by mistake, more often when English is their second language.',
}
const MARK: Record<Verdict, string> = { human: '', unclear: 'mark-soft', ai: 'mark' }
const pct = (x: number) => Math.round(x * 100)

export function Report({ result, onBack, onNew }: { result: ScanResult; onBack: () => void; onNew: () => void }) {
  const { text, passages, score, verdict } = result
  const flagged = passages.filter((p) => p.verdict === 'ai')
  const flaggedWords = flagged.reduce((sum, p) => sum + p.words, 0)
  const paid = result.plan === 'premium' || result.plan === 'pro'

  return (
    <article className="overflow-hidden rounded-xl border border-line bg-sheet">
      <div className="grid gap-6 p-5 sm:p-7 md:grid-cols-[1fr_auto]">
        <div>
          <h2 className="text-3xl">{HEADLINE[verdict]}</h2>
          <p className="mt-2 max-w-prose text-soft">{MEANING[verdict]}</p>
        </div>
        <p className="md:text-right">
          <span className="block text-5xl font-bold tabular-nums tracking-tight">{pct(score)}%</span>
          <span className="text-sm text-soft">AI likelihood</span>
        </p>
        <div className="md:col-span-2">
          <div className="relative h-3 rounded-full bg-[linear-gradient(to_right,#e3e8ee_0_50%,var(--color-mark-soft)_50%_78%,var(--color-mark)_78%)]" aria-hidden>
            <span className="absolute -top-1.5 h-6 w-1 -translate-x-1/2 rounded-full bg-ink" style={{ left: `${pct(score)}%` }} />
          </div>
          <div className="relative mt-2 h-5 text-sm text-soft" aria-hidden>
            <span>Human</span>
            <span className="absolute left-[64%] -translate-x-1/2">Unclear</span>
            <span className="absolute right-0">AI</span>
          </div>
        </div>
      </div>

      {result.hidden > 0 && (
        <p className="border-t border-line bg-mark-soft px-5 py-3 sm:px-7">
          Found {result.hidden} hidden or look-alike {result.hidden === 1 ? 'character' : 'characters'}. They were removed before scoring. They can come from copying off a website, and other checkers may treat them as cheating.
        </p>
      )}

      <div className="border-t border-line p-5 sm:p-7">
        <h3 className="text-lg">
          {flagged.length
            ? `${flaggedWords.toLocaleString('en-US')} of ${result.words.toLocaleString('en-US')} words are in passages that read like AI`
            : 'No passage reads clearly like AI'}
        </h3>
        <p className="mt-1 text-sm text-soft">
          <span className="mark text-ink">Bright yellow</span> reads like AI. <span className="mark-soft text-ink">Pale yellow</span> is unclear. Each number is that passage&apos;s own likelihood.
        </p>
        <div className="mt-5 max-w-[68ch] font-essay text-lg leading-[1.75] break-words whitespace-pre-wrap">
          {passages.map((p, i) => (
            <span key={p.start}>
              {text.slice(i ? passages[i - 1].end : 0, p.start)}
              <span className={MARK[p.verdict]}>{text.slice(p.start, p.end)}</span>
              {p.verdict !== 'human' && (
                <span className="ml-1.5 align-middle font-sans text-xs font-semibold text-soft">{pct(p.score)}%</span>
              )}
            </span>
          ))}
        </div>
      </div>

      <div className="no-print flex flex-wrap items-center gap-3 border-t border-line p-3 sm:px-5">
        <button type="button" className="btn" onClick={onBack}>Edit and recheck</button>
        <button type="button" className="btn-quiet" onClick={onNew}>Check something else</button>
        {paid ? (
          <button type="button" className="btn-quiet" onClick={() => window.print()}>Save report as PDF</button>
        ) : (
          <p className="text-sm text-soft"><Link href="/pricing">Premium</Link> saves reports as PDF.</p>
        )}
      </div>
    </article>
  )
}
