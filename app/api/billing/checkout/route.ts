import { billingUser, guarded } from '@/lib/billing-guard'
import { setCustomer } from '@/lib/db'
import { fail, siteUrl } from '@/lib/http'
import { checkoutUrl, openSubscription, portalUrl, stripe, syncCustomer } from '@/lib/stripe'

export const POST = (request: Request) =>
  guarded(async () => {
    const auth = await billingUser(request)
    if (auth.error) return auth.error
    const { plan, interval } = (await request.json().catch(() => null)) ?? {}
    if (!['premium', 'pro'].includes(plan) || !['month', 'year'].includes(interval))
      return fail(400, 'bad_plan', 'Pick a plan first.')

    let customer = auth.customer
    if (!customer) {
      const created = await stripe().customers.create(
        { email: auth.user.email, metadata: { user_id: auth.user.id } },
        { idempotencyKey: `customer-${auth.user.id}` },
      )
      customer = await setCustomer(auth.user.id, created.id)
    } else if (await openSubscription(customer)) {
      // Already subscribed, so a change goes through the billing page. A second
      // checkout would charge them twice.
      await syncCustomer(customer)
      return Response.json({ url: await portalUrl(customer, siteUrl(request)) })
    }
    return Response.json({ url: await checkoutUrl(customer, auth.user.id, plan, interval, siteUrl(request)) })
  })
