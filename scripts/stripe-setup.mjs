// Creates the products, prices, billing page and webhook in Stripe. Safe to run again.
// Put STRIPE_SECRET_KEY in .env.local, then: npm run stripe:setup -- https://your-site.com
import Stripe from 'stripe'
import { lookupKey, PLANS, PRICES, productId } from '../lib/plans.ts'

const site = process.argv[2]?.replace(/\/+$/, '')
if (!process.env.STRIPE_SECRET_KEY || !site?.startsWith('https://')) {
  console.error('Put STRIPE_SECRET_KEY in .env.local, then run: npm run stripe:setup -- https://your-site.com')
  process.exit(1)
}
const mock = process.env.STRIPE_MOCK_PORT
const stripe = new Stripe(process.env.STRIPE_SECRET_KEY, mock ? { host: '127.0.0.1', port: Number(mock), protocol: 'http' } : {})

const products = []
for (const plan of ['premium', 'pro']) {
  const id = productId(plan)
  const product = await stripe.products.retrieve(id).catch((error) => {
    if (error.code !== 'resource_missing') throw error
    return stripe.products.create({
      id,
      name: `ContentVerify ${PLANS[plan].name}`,
      description: `${PLANS[plan].words.toLocaleString('en-US')} words a month`,
    })
  })
  const prices = []
  for (const interval of ['month', 'year']) {
    const key = lookupKey(plan, interval)
    const amount = PRICES[plan][interval]
    const { data } = await stripe.prices.list({ lookup_keys: [key], active: true })
    let price = data[0]
    if (price?.unit_amount !== amount) {
      price = await stripe.prices.create({
        product: product.id,
        currency: 'usd',
        unit_amount: amount,
        recurring: { interval },
        lookup_key: key,
        transfer_lookup_key: true,
      })
      console.log(`Created ${key}: $${(amount / 100).toFixed(2)}`)
    }
    prices.push(price.id)
  }
  products.push({ product: product.id, prices })
}

const portal = {
  business_profile: { privacy_policy_url: `${site}/privacy`, terms_of_service_url: `${site}/terms` },
  metadata: { app: 'contentverify' },
  features: {
    invoice_history: { enabled: true },
    payment_method_update: { enabled: true },
    customer_update: { enabled: true, allowed_updates: ['email', 'address'] },
    subscription_cancel: { enabled: true, mode: 'at_period_end' },
    subscription_update: {
      enabled: true,
      default_allowed_updates: ['price'],
      proration_behavior: 'always_invoice',
      products,
    },
  },
}
const { data: configs } = await stripe.billingPortal.configurations.list({ active: true, limit: 100 })
const existing = configs.find((c) => c.metadata?.app === 'contentverify')
if (existing) await stripe.billingPortal.configurations.update(existing.id, portal)
else await stripe.billingPortal.configurations.create(portal)
console.log('Billing page ready')

const url = `${site}/api/billing/webhook`
const { data: hooks } = await stripe.webhookEndpoints.list({ limit: 100 })
if (hooks.some((h) => h.url === url)) console.log('Webhook already exists. Its secret is in the Stripe dashboard.')
else {
  const hook = await stripe.webhookEndpoints.create({
    url,
    enabled_events: [
      'checkout.session.completed',
      'customer.subscription.created',
      'customer.subscription.updated',
      'customer.subscription.deleted',
      'customer.subscription.paused',
      'customer.subscription.resumed',
    ],
  })
  console.log(`\nWebhook created. Save this as STRIPE_WEBHOOK_SECRET in Vercel:\n${hook.secret}`)
}
