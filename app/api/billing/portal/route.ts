import { billingUser, guarded } from '@/lib/billing-guard'
import { fail, siteUrl } from '@/lib/http'
import { portalUrl } from '@/lib/stripe'

export const POST = (request: Request) =>
  guarded(async () => {
    const auth = await billingUser(request)
    if (auth.error) return auth.error
    if (!auth.customer) return fail(404, 'no_billing', "You don't have a paid plan yet.")
    return Response.json({ url: await portalUrl(auth.customer, siteUrl(request)) })
  })
