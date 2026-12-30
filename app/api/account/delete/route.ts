import { deleteUser, loadAccount } from '@/lib/db'
import { fail, sameOrigin } from '@/lib/http'
import { cancelEverything } from '@/lib/stripe'
import { currentUser, supabaseServer } from '@/lib/supabase-server'
import { userSubject } from '@/lib/visitor'

export async function POST(request: Request) {
  if (!sameOrigin(request)) return fail(403, 'forbidden', 'This request came from another site.')
  const user = await currentUser()
  if (!user) return fail(401, 'signed_out', 'Sign in first.')
  const body = await request.json().catch(() => null)
  if (body?.confirm !== 'DELETE') return fail(400, 'confirm', 'Type DELETE to confirm.')
  try {
    // Billing stops first. If that fails, keep the account so nobody pays for one
    // they can no longer open.
    const { subscription } = await loadAccount(userSubject(user.id), user.id)
    if (subscription?.stripe_customer_id) await cancelEverything(subscription.stripe_customer_id)
    await deleteUser(user.id)
  } catch (error) {
    console.error('delete failed', error)
    return fail(500, 'failed', "We couldn't delete the account. Nothing was removed. Try again.")
  }
  await (await supabaseServer()).auth.signOut({ scope: 'local' })
  return Response.json({ ok: true })
}
