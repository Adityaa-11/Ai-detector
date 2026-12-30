'use client'
import Link from 'next/link'
import { useEffect, useMemo, useRef, useState } from 'react'
import { MIN_WORDS, PLANS } from '@/lib/plans'
import { ACCEPT, readDocument } from '@/lib/read-file'
import { cleanText, countWords } from '@/lib/text'
import { ApiError, post, useAccount } from './account-context'
import { Report, type ScanResult } from './report'

const DRAFT = 'cv-draft'
const PAYWALL = new Set(['quota', 'scan_limit', 'network'])
const n = (x: number) => x.toLocaleString('en-US')

export function Checker() {
  const { account, setUsed, refresh } = useAccount()
  const [text, setText] = useState('')
  const [busy, setBusy] = useState(false)
  const [opening, setOpening] = useState(false)
  const [dragging, setDragging] = useState(false)
  const [error, setError] = useState<{ code: string; message: string } | null>(null)
  const [result, setResult] = useState<ScanResult | null>(null)
  const picker = useRef<HTMLInputElement>(null)
  const report = useRef<HTMLDivElement>(null)

  // Keep the draft through sign-in and checkout. It stays in this tab only.
  useEffect(() => {
    const saved = sessionStorage.getItem(DRAFT)
    if (saved) setText((current) => current || saved)
  }, [])
  useEffect(() => {
    try {
      sessionStorage.setItem(DRAFT, text)
    } catch {
      // Storage can be full or blocked. The draft is only a convenience.
    }
  }, [text])

  const { words, chars } = useMemo(() => {
    const clean = cleanText(text).text
    return { words: countWords(clean), chars: clean.length }
  }, [text])
  const plan = PLANS[account?.plan ?? 'anon']
  const left = account ? Math.max(0, account.limit - account.used) : null
  const tooLong = chars > plan.chars

  async function scan(event: React.FormEvent) {
    event.preventDefault()
    if (busy) return
    setBusy(true)
    setError(null)
    try {
      const scanned = await post<ScanResult>('/api/detect', { text })
      setResult(scanned)
      setUsed(scanned.used)
      requestAnimationFrame(() => report.current?.focus())
    } catch (e) {
      const known = e instanceof ApiError ? e : new ApiError('failed', 'The scan failed. Try again.')
      setError({ code: known.code, message: known.message })
      void refresh()
    } finally {
      setBusy(false)
    }
  }

  async function open(file?: File) {
    if (!file || busy) return
    setOpening(true)
    setError(null)
    try {
      setText(await readDocument(file))
      setResult(null)
    } catch (e) {
      setError({ code: 'file', message: (e as Error).message })
    } finally {
      setOpening(false)
      if (picker.current) picker.current.value = ''
    }
  }

  if (result)
    return (
      <div ref={report} tabIndex={-1} className="outline-none">
        <Report
          result={result}
          onBack={() => setResult(null)}
          onNew={() => {
            setText('')
            setResult(null)
          }}
        />
      </div>
    )

  return (
    <form
      onSubmit={scan}
      onDragOver={(e) => {
        e.preventDefault()
        setDragging(true)
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault()
        setDragging(false)
        void open(e.dataTransfer.files[0])
      }}
      className={`rounded-xl border bg-sheet shadow-[0_1px_2px_rgb(21_24_30/.06),0_12px_32px_-16px_rgb(21_24_30/.2)] ${dragging ? 'border-pen' : 'border-line'}`}
    >
      <label htmlFor="essay" className="sr-only">Text to check</label>
      <textarea
        id="essay"
        value={text}
        onChange={(e) => setText(e.target.value)}
        readOnly={busy}
        spellCheck={false}
        placeholder="Paste your essay here, or drop in a .docx or .pdf"
        aria-describedby="count"
        className="block h-72 w-full resize-y rounded-t-xl bg-transparent p-5 font-essay text-lg leading-relaxed placeholder:text-soft focus-visible:outline-offset-[-3px] sm:h-80 sm:p-7"
      />
      <div className="flex flex-wrap items-center gap-3 border-t border-line p-3 sm:px-5">
        <p id="count" className="mr-auto text-sm text-soft">
          <span className={tooLong ? 'font-semibold text-red' : ''}>{n(words)} words, {n(chars)} of {n(plan.chars)} characters</span>
          {left !== null && <span className="block">{n(left)} words left this month</span>}
        </p>
        <input ref={picker} type="file" accept={ACCEPT} className="sr-only" tabIndex={-1} aria-hidden onChange={(e) => void open(e.target.files?.[0])} />
        <button type="button" className="btn-quiet" disabled={busy || opening} onClick={() => picker.current?.click()}>
          {opening ? 'Opening file' : 'Open a file'}
        </button>
        <button className="btn" disabled={busy || opening || words < MIN_WORDS}>
          {busy ? 'Checking' : 'Check my text'}
        </button>
      </div>
      <div aria-live="polite">
        {busy && (
          <p className="border-t border-line px-5 py-3 text-sm text-soft">
            Reading your text.{words > 3000 && ' Long documents can take a minute.'}
          </p>
        )}
        {!busy && words > 0 && words < MIN_WORDS && (
          <p className="border-t border-line px-5 py-3 text-sm text-soft">
            Add {MIN_WORDS - words} more {MIN_WORDS - words === 1 ? 'word' : 'words'}. Shorter text can&apos;t be judged fairly.
          </p>
        )}
        {error && !busy && (
          <div role="alert" className={`flex flex-wrap items-center gap-3 rounded-b-xl border-t border-line px-5 py-4 ${PAYWALL.has(error.code) ? 'bg-mark-soft' : 'text-red'}`}>
            <p className="mr-auto max-w-prose">{error.message}</p>
            {PAYWALL.has(error.code) &&
              (account?.email ? (
                account.plan !== 'pro' && <Link href="/pricing" className="btn">See plans</Link>
              ) : (
                <Link href="/login?mode=signup" className="btn">Get {n(PLANS.free.words)} free words</Link>
              ))}
          </div>
        )}
      </div>
    </form>
  )
}
