import type Stripe from 'stripe'
import { paymentsOn, stripe, syncCustomer } from '@/lib/stripe'

export async function POST(request: Request) {
  if (!paymentsOn()) return new Response('Payments are off', { status: 503 })
  let event: Stripe.Event
  try {
    event = await stripe().webhooks.constructEventAsync(
      await request.text(),
      request.headers.get('stripe-signature') ?? '',
      process.env.STRIPE_WEBHOOK_SECRET!,
    )
  } catch {
    return new Response('Bad signature', { status: 400 })
  }
  if (event.type === 'checkout.session.completed' || event.type.startsWith('customer.subscription.')) {
    const { customer } = event.data.object as { customer: string | { id: string } | null }
    const id = typeof customer === 'string' ? customer : customer?.id
    try {
      if (id && !(await syncCustomer(id))) console.warn('webhook for unknown customer', id)
    } catch (error) {
      console.error('webhook failed', error)
      return new Response('Try again', { status: 500 }) // Stripe retries for days
    }
  }
  return Response.json({ received: true })
}
