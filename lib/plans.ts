export type PlanId = 'anon' | 'free' | 'premium' | 'pro'
export type PaidPlan = 'premium' | 'pro'
export type Interval = 'month' | 'year'

export interface Plan {
  name: string
  words: number // per calendar month (UTC)
  chars: number // per scan
  perMinute: number
}

// The one place to change limits. Shaped like GPTZero's plans.
export const PLANS: Record<PlanId, Plan> = {
  anon: { name: 'Guest', words: 2_000, chars: 5_000, perMinute: 5 },
  free: { name: 'Free', words: 10_000, chars: 10_000, perMinute: 10 },
  premium: { name: 'Premium', words: 300_000, chars: 50_000, perMinute: 20 },
  pro: { name: 'Professional', words: 500_000, chars: 150_000, perMinute: 30 },
}

// US cents. After changing a price, run `npm run stripe:setup` again.
export const PRICES: Record<PaidPlan, Record<Interval, number>> = {
  premium: { month: 999, year: 7188 },
  pro: { month: 1999, year: 14388 },
}

export const MIN_WORDS = 50
// A whole dorm can share one address, so this is much looser than the guest limit.
export const GUEST_NETWORK_WORDS = 40_000

export const lookupKey = (plan: PaidPlan, interval: Interval) => `contentverify_${plan}_${interval}`

export const productId = (plan: PaidPlan) => `contentverify_${plan}`

// Products have fixed ids, so people on an old price still map to the right plan.
export function planFromProduct(id: string): PaidPlan | null {
  return id === productId('premium') ? 'premium' : id === productId('pro') ? 'pro' : null
}

// past_due keeps access while Stripe retries the card. When retries run out Stripe
// moves the subscription to canceled or unpaid, which ends it.
const PAID_STATUSES = new Set(['active', 'trialing', 'past_due'])

export interface SubscriptionRow {
  stripe_customer_id: string | null
  stripe_subscription_id: string | null
  plan: 'free' | PaidPlan
  status: string
  billing_interval: Interval | null
  current_period_end: string | null
  cancel_at_period_end: boolean
}

export const hasPaidAccess = (s: SubscriptionRow | null) =>
  !!s && s.plan !== 'free' && PAID_STATUSES.has(s.status)

export const effectivePlan = (s: SubscriptionRow | null): 'free' | PaidPlan =>
  s && hasPaidAccess(s) ? s.plan : 'free'

export function nextReset(now = new Date()): string {
  return new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth() + 1, 1)).toISOString()
}
