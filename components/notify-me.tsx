'use client'
import { useState } from 'react'
import { PLANS, type PaidPlan } from '@/lib/plans'
import { post } from './account-context'

export function NotifyMe({ plan, email }: { plan: PaidPlan; email: string | null }) {
  const [step, setStep] = useState<'closed' | 'open' | 'busy' | 'done'>('closed')
  const [error, setError] = useState('')

  if (step === 'done')
    return <p role="status" className="font-semibold text-ok">Got it. We&apos;ll email you once when {PLANS[plan].name} opens.</p>
  if (step === 'closed')
    return <button className="btn w-full" onClick={() => setStep('open')}>Tell me when paid plans open</button>

  async function submit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const value = String(new FormData(event.currentTarget).get('email'))
    setStep('busy')
    setError('')
    try {
      await post('/api/waitlist', { email: value, plan })
      setStep('done')
    } catch (e) {
      setError((e as Error).message)
      setStep('open')
    }
  }

  return (
    <form onSubmit={submit} className="space-y-3">
      <label className="block font-semibold">Email
        <input name="email" type="email" autoComplete="email" required maxLength={254} autoFocus defaultValue={email ?? ''} className="field mt-1 font-normal" />
      </label>
      {error && <p role="alert" className="text-red">{error}</p>}
      <button className="btn w-full" disabled={step === 'busy'}>{step === 'busy' ? 'Saving' : 'Notify me'}</button>
      <p className="text-sm text-soft">One email when it opens. Nothing else.</p>
    </form>
  )
}
