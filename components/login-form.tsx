'use client'
import Link from 'next/link'
import { useRouter, useSearchParams } from 'next/navigation'
import { useState } from 'react'
import { PLANS } from '@/lib/plans'
import { safePath } from '@/lib/safe-path'
import { supabaseBrowser } from '@/lib/supabase-browser'
import { useAccount } from './account-context'

export function authMessage(code: string | undefined, fallback: string): string {
  switch (code) {
    case 'invalid_credentials': return 'That email and password don\u2019t match.'
    case 'email_not_confirmed': return 'Confirm your email first. The link is in your inbox.'
    case 'weak_password': return 'Pick a stronger password: at least 8 characters, and not a common one.'
    case 'user_already_exists':
    case 'email_exists': return 'You already have an account. Sign in instead.'
    case 'email_address_invalid': return 'That email address doesn\u2019t look right.'
    case 'email_address_not_authorized': return 'We can\u2019t send email to that address yet. Try again later.'
    case 'over_email_send_rate_limit': return 'Too many emails went out just now. Try again in an hour.'
    case 'over_request_rate_limit': return 'Too many tries. Wait a few minutes.'
    case 'same_password': return 'That\u2019s already your password. Pick a new one.'
    default: return fallback
  }
}

export function LoginForm() {
  const query = useSearchParams()
  const router = useRouter()
  const { refresh } = useAccount()
  const [signup, setSignup] = useState(query.get('mode') === 'signup')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(
    query.get('notice') === 'link'
      ? 'That link has expired, was already used, or was opened in a different browser. If you were confirming your email, try signing in. It may have worked.'
      : '',
  )
  const [sentTo, setSentTo] = useState('')
  const next = safePath(query.get('next'))

  async function submit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const form = new FormData(event.currentTarget)
    const email = String(form.get('email')).trim()
    const password = String(form.get('password'))
    setBusy(true)
    setError('')
    const auth = supabaseBrowser().auth
    try {
      if (signup) {
        const { data, error } = await auth.signUp({
          email,
          password,
          options: { emailRedirectTo: `${location.origin}/auth/confirm?next=${encodeURIComponent(next)}` },
        })
        if (error) return setError(authMessage(error.code, 'We couldn\u2019t create the account. Try again.'))
        if (!data.session) return setSentTo(email)
      } else {
        const { error } = await auth.signInWithPassword({ email, password })
        if (error) return setError(authMessage(error.code, 'We couldn\u2019t sign you in. Try again.'))
      }
      await refresh()
      router.push(next)
      router.refresh()
    } catch {
      setError('We couldn\u2019t reach the server. Check your connection and try again.')
    } finally {
      setBusy(false)
    }
  }

  if (sentTo)
    return (
      <div role="status">
        <h1 className="text-3xl">Check your email</h1>
        <p className="mt-3">We sent a link to <strong>{sentTo}</strong>. Open it in this browser to finish. If you already have an account, no email will come, so sign in instead.</p>
        <button className="btn-quiet mt-6" onClick={() => { setSentTo(''); setSignup(false) }}>Back to sign in</button>
      </div>
    )

  return (
    <>
      <h1 className="text-3xl">{signup ? 'Create a free account' : 'Sign in'}</h1>
      {signup && <p className="mt-2 text-soft">{PLANS.free.words.toLocaleString('en-US')} words a month. No card needed.</p>}
      <form onSubmit={submit} className="mt-6 space-y-4">
        <label className="block font-semibold">Email
          <input name="email" type="email" autoComplete="email" required className="field mt-1 font-normal" />
        </label>
        <label className="block font-semibold">Password
          <input name="password" type="password" autoComplete={signup ? 'new-password' : 'current-password'} required minLength={signup ? 8 : undefined} className="field mt-1 font-normal" />
          {signup && <span className="text-sm font-normal text-soft">At least 8 characters</span>}
        </label>
        {error && <p role="alert" className="text-red">{error}</p>}
        <button className="btn w-full" disabled={busy}>{busy ? 'One moment' : signup ? 'Create account' : 'Sign in'}</button>
        {signup && <p className="text-sm text-soft">By creating an account you agree to the <Link href="/terms">terms</Link> and <Link href="/privacy">privacy policy</Link>.</p>}
      </form>
      <p className="mt-6 flex flex-wrap justify-between gap-3">
        <button className="text-pen underline underline-offset-3" onClick={() => { setSignup(!signup); setError('') }}>
          {signup ? 'I already have an account' : 'Create an account'}
        </button>
        {!signup && <Link href="/reset">Forgot password</Link>}
      </p>
    </>
  )
}
