'use client'
import { useRouter } from 'next/navigation'
import { useState } from 'react'
import { supabaseBrowser } from '@/lib/supabase-browser'
import { authMessage } from './login-form'

function useSubmit(run: (value: string) => Promise<{ error: { code?: string } | null }>, done: () => void) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  return {
    busy,
    error,
    submit: async (event: React.FormEvent<HTMLFormElement>) => {
      event.preventDefault()
      const value = String(new FormData(event.currentTarget).get('value'))
      setBusy(true)
      setError('')
      try {
        const result = await run(value)
        if (result.error) setError(authMessage(result.error.code, 'That didn\u2019t work. Try again.'))
        else done()
      } catch {
        setError('We couldn\u2019t reach the server. Check your connection and try again.')
      } finally {
        setBusy(false)
      }
    },
  }
}

export function ResetForm() {
  const [sent, setSent] = useState(false)
  const { busy, error, submit } = useSubmit(
    (email) => supabaseBrowser().auth.resetPasswordForEmail(email.trim(), { redirectTo: `${location.origin}/auth/confirm?next=/account/password` }),
    () => setSent(true),
  )
  if (sent)
    return (
      <div role="status">
        <h1 className="text-3xl">Check your email</h1>
        <p className="mt-3">If that address has an account, a reset link is on its way. Open it in this browser.</p>
      </div>
    )
  return (
    <>
      <h1 className="text-3xl">Reset your password</h1>
      <form onSubmit={submit} className="mt-6 space-y-4">
        <label className="block font-semibold">Email
          <input name="value" type="email" autoComplete="email" required className="field mt-1 font-normal" />
        </label>
        {error && <p role="alert" className="text-red">{error}</p>}
        <button className="btn w-full" disabled={busy}>{busy ? 'Sending' : 'Send reset link'}</button>
      </form>
    </>
  )
}

export function NewPasswordForm() {
  const router = useRouter()
  const { busy, error, submit } = useSubmit(
    (password) => supabaseBrowser().auth.updateUser({ password }),
    () => router.push('/account?password=done'),
  )
  return (
    <>
      <h1 className="text-3xl">Pick a new password</h1>
      <form onSubmit={submit} className="mt-6 space-y-4">
        <label className="block font-semibold">New password
          <input name="value" type="password" autoComplete="new-password" minLength={8} required className="field mt-1 font-normal" />
          <span className="text-sm font-normal text-soft">At least 8 characters</span>
        </label>
        {error && <p role="alert" className="text-red">{error}</p>}
        <button className="btn w-full" disabled={busy}>{busy ? 'Saving' : 'Save password'}</button>
      </form>
    </>
  )
}
