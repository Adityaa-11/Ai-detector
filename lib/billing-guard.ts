import 'server-only'
import { loadAccount } from './db'
import { fail, sameOrigin } from './http'
import { paymentsOn } from './stripe'
import { currentUser } from './supabase-server'
import { userSubject } from './visitor'

// Checks shared by every billing route.
export async function billingUser(request: Request) {
  if (!sameOrigin(request)) return { error: fail(403, 'forbidden', 'This request came from another site.') }
  if (!paymentsOn()) return { error: fail(503, 'payments_off', 'Paid plans are not open yet.') }
  const user = await currentUser()
  if (!user) return { error: fail(401, 'signed_out', 'Sign in first.') }
  const { subscription } = await loadAccount(userSubject(user.id), user.id)
  return { user, customer: subscription?.stripe_customer_id ?? null }
}

export async function guarded(run: () => Promise<Response>) {
  try {
    return await run()
  } catch (error) {
    console.error('billing failed', error)
    return fail(502, 'billing', "We couldn't reach the payment provider. You weren't charged. Try again.")
  }
}
