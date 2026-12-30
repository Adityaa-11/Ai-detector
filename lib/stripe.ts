import 'server-only'
import Stripe from 'stripe'
import { setSubscription } from './db'
import { lookupKey, planFromProduct, type Interval, type PaidPlan } from './plans'

export const paymentsOn = () =>
  !!process.env.STRIPE_SECRET_KEY && !!process.env.STRIPE_WEBHOOK_SECRET

let client: Stripe | undefined
export function stripe(): Stripe {
  if (!process.env.STRIPE_SECRET_KEY) throw new Error('Stripe is not configured')
  // Only the billing tests set this. It points at the fake Stripe in tests/fake-stripe.mjs.
  const mock = process.env.STRIPE_MOCK_PORT
  client ??= new Stripe(
    process.env.STRIPE_SECRET_KEY,
    mock ? { host: '127.0.0.1', port: Number(mock), protocol: 'http' } : {},
  )
  return client
}

const ENDED = new Set(['canceled', 'incomplete_expired'])
const PAYING = new Set(['active', 'trialing', 'past_due'])

function describe(sub: Stripe.Subscription) {
  const item = sub.items.data[0]
  return {
    id: sub.id,
    plan: item ? planFromProduct(typeof item.price.product === 'string' ? item.price.product : item.price.product.id) : null,
    status: sub.status as string,
    interval: (item?.price.recurring?.interval ?? null) as Interval | null,
    periodEnd: item ? new Date(item.current_period_end * 1000).toISOString() : null,
    cancel: sub.cancel_at_period_end || sub.cancel_at !== null,
    created: sub.created,
  }
}

// Reads the customer's current state from Stripe and stores it. Webhooks can arrive
// twice, late or out of order, so their contents are never trusted, only their hint
// that something changed.
export async function syncCustomer(customer: string): Promise<boolean> {
  const { data } = await stripe().subscriptions.list({ customer, status: 'all', limit: 100 })
  const known = data.map(describe).filter((s) => s.plan)
  const rank = (s: (typeof known)[number]) => (PAYING.has(s.status) ? (s.plan === 'pro' ? 2 : 1) : 0)
  const best = known.sort((a, b) => rank(b) - rank(a) || b.created - a.created)[0]
  return setSubscription(
    customer,
    best
      ? { ...best, plan: best.plan! }
      : { id: null, plan: 'free', status: 'none', interval: null, periodEnd: null, cancel: false },
  )
}

export async function openSubscription(customer: string): Promise<boolean> {
  const { data } = await stripe().subscriptions.list({ customer, status: 'all', limit: 100 })
  return data.some((s) => !ENDED.has(s.status) && s.status !== 'incomplete')
}

export async function cancelEverything(customer: string) {
  const { data: sessions } = await stripe().checkout.sessions.list({ customer, status: 'open', limit: 100 })
  for (const s of sessions) await stripe().checkout.sessions.expire(s.id)
  const { data } = await stripe().subscriptions.list({ customer, status: 'all', limit: 100 })
  for (const s of data) if (!ENDED.has(s.status)) await stripe().subscriptions.cancel(s.id)
}

export async function checkoutUrl(customer: string, userId: string, plan: PaidPlan, interval: Interval, site: string) {
  const { data: prices } = await stripe().prices.list({ lookup_keys: [lookupKey(plan, interval)], active: true })
  if (!prices[0]) throw new Error('Price not found. Run npm run stripe:setup.')
  // Close checkouts left open in other tabs, so nobody can pay twice.
  const { data: open } = await stripe().checkout.sessions.list({ customer, status: 'open', limit: 100 })
  for (const s of open) await stripe().checkout.sessions.expire(s.id)
  const session = await stripe().checkout.sessions.create({
    mode: 'subscription',
    customer,
    client_reference_id: userId,
    line_items: [{ price: prices[0].id, quantity: 1 }],
    allow_promotion_codes: true,
    subscription_data: { metadata: { user_id: userId } },
    success_url: `${site}/account?checkout=done`,
    cancel_url: `${site}/pricing?checkout=canceled`,
  })
  return session.url!
}

export async function portalUrl(customer: string, site: string) {
  const { data } = await stripe().billingPortal.configurations.list({ active: true, limit: 100 })
  const ours = data.find((c) => c.metadata?.app === 'contentverify')
  const session = await stripe().billingPortal.sessions.create({
    customer,
    return_url: `${site}/account?portal=done`,
    ...(ours ? { configuration: ours.id } : {}),
  })
  return session.url
}
