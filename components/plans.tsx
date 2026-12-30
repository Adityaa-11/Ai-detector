'use client'
import { useRouter, useSearchParams } from 'next/navigation'
import { useState } from 'react'
import { PLANS, PRICES, type Interval, type PaidPlan } from '@/lib/plans'
import { post, useAccount } from './account-context'
import { NotifyMe } from './notify-me'

const usd = (cents: number) => (cents / 100).toLocaleString('en-US', { style: 'currency', currency: 'USD', minimumFractionDigits: cents % 100 ? 2 : 0 })
const n = (x: number) => x.toLocaleString('en-US')

export function Plans() {
  const { account } = useAccount()
  const router = useRouter()
  const query = useSearchParams()
  const [interval, setInterval] = useState<Interval>(query.get('interval') === 'month' ? 'month' : 'year')
  const [busy, setBusy] = useState<string | null>(null)
  const [error, setError] = useState('')
  const saving = Math.round((1 - PRICES.premium.year / 12 / PRICES.premium.month) * 100)

  async function choose(plan: PaidPlan) {
    if (!account?.email) return router.push(`/login?mode=signup&next=${encodeURIComponent(`/pricing?interval=${interval}`)}`)
    setBusy(plan)
    setError('')
    try {
      window.location.assign((await post<{ url: string }>('/api/billing/checkout', { plan, interval })).url)
    } catch (e) {
      setError((e as Error).message)
      setBusy(null)
    }
  }

  const button = (plan: PaidPlan) => {
    if (account && !account.paymentsOn) return <NotifyMe plan={plan} email={account.email} />
    if (account?.plan === plan) return <button className="btn-quiet w-full" onClick={() => router.push('/account')}>Your plan</button>
    return (
      <button className="btn w-full" disabled={!account || !!busy} onClick={() => choose(plan)}>
        {busy === plan ? 'Opening checkout' : account?.subscription && account.plan !== 'free' ? `Switch to ${PLANS[plan].name}` : `Get ${PLANS[plan].name}`}
      </button>
    )
  }

  return (
    <>
      <fieldset className="mt-8 inline-flex rounded-lg border border-line bg-sheet p-1">
        <legend className="sr-only">Billing period</legend>
        {(['month', 'year'] as const).map((value) => (
          <label key={value} className="flex min-h-10 cursor-pointer items-center rounded-md px-4 font-semibold has-checked:bg-ink has-checked:text-white has-focus-visible:outline-3 has-focus-visible:outline-pen">
            <input type="radio" name="interval" className="sr-only" checked={interval === value} onChange={() => setInterval(value)} />
            {value === 'month' ? 'Monthly' : `Yearly, save ${saving}%`}
          </label>
        ))}
      </fieldset>
      {query.get('checkout') === 'canceled' && <p className="mt-4">Checkout closed. You weren&apos;t charged.</p>}
      {error && <p role="alert" className="mt-4 text-red">{error}</p>}
      <div className="mt-6 grid gap-4 md:grid-cols-3">
        {(['free', 'premium', 'pro'] as const).map((id) => {
          const plan = PLANS[id]
          const cents = id === 'free' ? 0 : interval === 'year' ? PRICES[id].year / 12 : PRICES[id].month
          return (
            <section key={id} className={`flex flex-col rounded-xl border bg-sheet p-6 ${id === 'premium' ? 'border-ink' : 'border-line'}`}>
              <h2 className="text-xl">{plan.name}</h2>
              <p className="mt-3"><span className="text-4xl font-bold tracking-tight">{usd(cents)}</span><span className="text-soft"> a month</span></p>
              <p className="min-h-6 text-sm text-soft">{id !== 'free' && interval === 'year' && `${usd(PRICES[id].year)} billed once a year`}</p>
              <ul className="mt-5 mb-6 space-y-2">
                <li><strong>{n(plan.words)}</strong> words a month</li>
                <li>{n(plan.chars)} characters per check</li>
                <li>Passage-by-passage highlights</li>
                <li>Word and PDF files</li>
                {id !== 'free' && <li>Save reports as PDF</li>}
              </ul>
              <div className="mt-auto">
                {id !== 'free' ? button(id) : account?.email ? (
                  <button className="btn-quiet w-full" onClick={() => router.push('/')}>Check some text</button>
                ) : (
                  <button className="btn-quiet w-full" onClick={() => router.push('/login?mode=signup')}>Create a free account</button>
                )}
              </div>
            </section>
          )
        })}
      </div>
    </>
  )
}
