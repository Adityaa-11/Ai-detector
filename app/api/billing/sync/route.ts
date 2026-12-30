import { billingUser, guarded } from '@/lib/billing-guard'
import { syncCustomer } from '@/lib/stripe'

// Called when someone returns from Stripe, so the plan is right even if the webhook
// has not landed yet.
export const POST = (request: Request) =>
  guarded(async () => {
    const auth = await billingUser(request)
    if (auth.error) return auth.error
    if (auth.customer) await syncCustomer(auth.customer)
    return Response.json({ ok: true })
  })
