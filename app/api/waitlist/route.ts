import { joinWaitlist } from '@/lib/db'
import { fail, sameOrigin } from '@/lib/http'
import { ipSubject } from '@/lib/visitor'

export async function POST(request: Request) {
  if (!sameOrigin(request)) return fail(403, 'forbidden', 'This request came from another site.')
  const { email, plan } = (await request.json().catch(() => null)) ?? {}
  if (!['premium', 'pro'].includes(plan)) return fail(400, 'bad_plan', 'Pick a plan first.')
  if (typeof email !== 'string' || email.length > 254 || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email.trim()))
    return fail(400, 'bad_email', "That email address doesn't look right.")
  try {
    // The answer is the same for a repeat, so nobody can test who is on the list.
    if (!(await joinWaitlist(email.trim(), plan, `w:${ipSubject(request)}`)))
      return fail(429, 'rate', 'Too many tries. Wait a minute and try again.')
  } catch (error) {
    console.error('waitlist failed', error)
    return fail(503, 'unavailable', "We couldn't save that. Try again in a minute.")
  }
  return Response.json({ ok: true })
}
