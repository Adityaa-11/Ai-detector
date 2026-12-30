'use client'
import Link from 'next/link'
import { useRouter, useSearchParams } from 'next/navigation'
import { useEffect, useRef, useState } from 'react'
import type { Verdict } from '@/lib/detector'
import { PLANS } from '@/lib/plans'
import { supabaseBrowser } from '@/lib/supabase-browser'
import { post, useAccount } from './account-context'

export interface Scan {
  id: string
  created_at: string
  title: string
  words: number
  score: number
  verdict: Verdict
}
const LABEL: Record<Verdict, string> = { human: 'Human', unclear: 'Unclear', ai: 'AI' }
const day = (iso: string, utc = false) =>
  new Date(iso).toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric', ...(utc && { timeZone: 'UTC' }) })
const n = (x: number) => x.toLocaleString('en-US')

export function AccountPanel({ scans: initial }: { scans: Scan[] }) {
  const { account, failed, refresh } = useAccount()
  const query = useSearchParams()
  const router = useRouter()
  const [scans, setScans] = useState(initial)
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const [confirm, setConfirm] = useState('')
  const synced = useRef(false)
  const fromCheckout = query.get('checkout') === 'done'
  const fromStripe = fromCheckout || query.get('portal') === 'done'

  // Coming back from Stripe: ask for the current plan rather than wait on the webhook.
  useEffect(() => {
    if (!fromStripe || synced.current) return
    synced.current = true
    post('/api/billing/sync').catch(() => {}).then(refresh)
  }, [fromStripe, refresh])

  async function act(name: string, run: () => Promise<void>) {
    setBusy(name)
    setError('')
    try {
      await run()
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy('')
    }
  }

  const signOut = () =>
    act('out', async () => {
      await supabaseBrowser().auth.signOut({ scope: 'local' })
      sessionStorage.removeItem('cv-draft')
      await refresh()
      router.push('/')
      router.refresh()
    })
  const billing = () =>
    act('billing', async () => window.location.assign((await post<{ url: string }>('/api/billing/portal')).url))
  const removeScans = (id?: string) =>
    act('history', async () => {
      const base = supabaseBrowser().from('scans').delete()
      const { error } = await (id ? base.eq('id', id) : base.not('id', 'is', null))
      if (error) throw new Error("We couldn't delete that. Try again.")
      setScans((list) => (id ? list.filter((s) => s.id !== id) : []))
    })
  const removeAccount = (event: React.FormEvent) => {
    event.preventDefault()
    void act('delete', async () => {
      await post('/api/account/delete', { confirm })
      sessionStorage.removeItem('cv-draft')
      window.location.assign('/')
    })
  }

  if (!account)
    return <p className="wrap pt-12" role="status">{failed ? "We couldn't load your account. Refresh to try again." : 'Loading your account'}</p>

  const paid = account.plan === 'premium' || account.plan === 'pro'
  const sub = account.subscription
  const share = Math.min(100, (account.used / account.limit) * 100)

  return (
    <div className="wrap space-y-12 pt-10 sm:pt-14">
      <div className="flex flex-wrap items-center gap-3">
        <div className="mr-auto min-w-0">
          <h1 className="text-4xl">Account</h1>
          <p className="mt-1 break-all text-soft">{account.email}</p>
        </div>
        <button className="btn-quiet" onClick={signOut} disabled={!!busy}>Sign out</button>
      </div>

      <div role="status" className="space-y-2 empty:hidden">
        {fromCheckout && (paid ? <p className="font-semibold text-ok">You&apos;re on {PLANS[account.plan].name}. Your new word limit is live.</p> : <p>Your payment is still processing. This page updates once it clears.</p>)}
        {query.get('password') === 'done' && <p className="font-semibold text-ok">Password changed.</p>}
      </div>
      {error && <p role="alert" className="text-red">{error}</p>}
      {sub?.status === 'past_due' && (
        <p role="alert" className="rounded-lg bg-mark-soft p-4">Your last payment didn&apos;t go through. Update your card to keep {PLANS[account.plan].name}.</p>
      )}

      <section className="rounded-xl border border-line bg-sheet p-6">
        <div className="flex flex-wrap items-start gap-3">
          <div className="mr-auto">
            <h2 className="text-xl">{PLANS[account.plan].name} plan</h2>
            {paid && sub?.periodEnd && (
              <p className="text-soft">{sub.cancelAtPeriodEnd ? 'Ends' : 'Renews'} {day(sub.periodEnd)}</p>
            )}
          </div>
          {sub && sub.status !== 'canceled' && <button className="btn-quiet" onClick={billing} disabled={!!busy}>{busy === 'billing' ? 'Opening' : 'Manage billing'}</button>}
          {!paid && <Link href="/pricing" className="btn">Upgrade</Link>}
        </div>
        <div className="mt-6 h-3 overflow-hidden rounded-full bg-line" role="progressbar" aria-label="Words used this month" aria-valuemin={0} aria-valuemax={account.limit} aria-valuenow={Math.min(account.used, account.limit)}>
          <div className="h-full bg-pen" style={{ width: `${share}%` }} />
        </div>
        <p className="mt-2">{n(account.used)} of {n(account.limit)} words used. Resets {day(account.resetsAt, true)}.</p>
      </section>

      <section>
        <div className="flex items-center gap-3">
          <h2 className="mr-auto text-xl">Past checks</h2>
          {scans.length > 0 && <button className="text-pen underline underline-offset-3" disabled={!!busy} onClick={() => removeScans()}>Delete all</button>}
        </div>
        {scans.length === 0 ? (
          <p className="mt-3 text-soft">Nothing here yet. <Link href="/">Check some text</Link></p>
        ) : (
          <ul className="mt-3 divide-y divide-line rounded-xl border border-line bg-sheet">
            {scans.map((s) => (
              <li key={s.id} className="flex items-center gap-4 px-4 py-3">
                <div className="mr-auto min-w-0">
                  <p className="truncate font-essay">{s.title}</p>
                  <p className="text-sm text-soft" suppressHydrationWarning>{day(s.created_at)}, {n(s.words)} words</p>
                </div>
                <p className="text-right tabular-nums"><strong>{Math.round(s.score * 100)}%</strong><span className="block text-sm text-soft">{LABEL[s.verdict]}</span></p>
                <button className="min-h-11 px-2 text-sm text-pen underline underline-offset-3" disabled={!!busy} onClick={() => removeScans(s.id)} aria-label={`Delete check: ${s.title}`}>Delete</button>
              </li>
            ))}
          </ul>
        )}
      </section>

      <details className="border-t border-line pt-6">
        <summary className="cursor-pointer font-semibold">Delete account</summary>
        <form onSubmit={removeAccount} className="mt-4 max-w-md space-y-3">
          <p>This cancels any paid plan right away, with no refund for unused time, and erases your history. It can&apos;t be undone.</p>
          <label className="block font-semibold">Type DELETE to confirm
            <input className="field mt-1 font-normal" value={confirm} onChange={(e) => setConfirm(e.target.value)} autoComplete="off" />
          </label>
          <button className="btn bg-red hover:bg-red" disabled={confirm !== 'DELETE' || !!busy}>{busy === 'delete' ? 'Deleting' : 'Delete my account'}</button>
        </form>
      </details>
    </div>
  )
}
