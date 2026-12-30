import { cookies } from 'next/headers'
import { loadAccount } from '@/lib/db'
import { fail } from '@/lib/http'
import { effectivePlan, nextReset, PLANS, type PlanId } from '@/lib/plans'
import { paymentsOn } from '@/lib/stripe'
import { currentUser } from '@/lib/supabase-server'
import { GUEST_COOKIE, guestSubject, userSubject } from '@/lib/visitor'

export const dynamic = 'force-dynamic'

export async function GET() {
  try {
    const user = await currentUser()
    const guest = (await cookies()).get(GUEST_COOKIE)?.value
    let plan: PlanId = 'anon'
    let used = 0
    let subscription = null
    if (user) {
      const account = await loadAccount(userSubject(user.id), user.id)
      const s = account.subscription
      used = account.used
      plan = effectivePlan(s)
      if (s?.stripe_subscription_id)
        subscription = {
          status: s.status,
          interval: s.billing_interval,
          periodEnd: s.current_period_end,
          cancelAtPeriodEnd: s.cancel_at_period_end,
        }
    } else if (guest) used = (await loadAccount(guestSubject(guest), null)).used
    return Response.json(
      {
        email: user?.email ?? null,
        plan,
        used,
        limit: PLANS[plan].words,
        resetsAt: nextReset(),
        subscription,
        paymentsOn: paymentsOn(),
      },
      { headers: { 'Cache-Control': 'private, no-store' } },
    )
  } catch (error) {
    console.error('account failed', error)
    return fail(503, 'unavailable', "We couldn't load your account.")
  }
}
