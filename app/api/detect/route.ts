import { randomUUID } from 'node:crypto'
import { cookies } from 'next/headers'
import { loadAccount, logScan, refund, reserve } from '@/lib/db'
import { detect } from '@/lib/detector'
import { fail, sameOrigin } from '@/lib/http'
import { effectivePlan, GUEST_NETWORK_WORDS, MIN_WORDS, nextReset, PLANS, type PlanId } from '@/lib/plans'
import { currentUser } from '@/lib/supabase-server'
import { cleanText, countWords, looksEnglish } from '@/lib/text'
import { GUEST_COOKIE, guestSubject, ipSubject, userSubject } from '@/lib/visitor'

export const maxDuration = 300
const MAX_BODY = 1_000_000

export async function POST(request: Request) {
  if (!sameOrigin(request)) return fail(403, 'forbidden', 'This request came from another site.')
  if (Number(request.headers.get('content-length') ?? 0) > MAX_BODY)
    return fail(413, 'too_long', 'That text is too long to scan at once.')

  let raw: unknown
  try {
    raw = ((await request.json()) as { text?: unknown } | null)?.text
  } catch {
    return fail(400, 'bad_request', 'The text did not arrive properly. Try again.')
  }
  if (typeof raw !== 'string' || !raw.trim()) return fail(400, 'empty', 'Paste some text first.')
  if (raw.length > MAX_BODY) return fail(413, 'too_long', 'That text is too long to scan at once.')

  const { text, hidden } = cleanText(raw)
  const words = countWords(text)
  if (words < MIN_WORDS)
    return fail(422, 'too_short', `Add at least ${MIN_WORDS} words. Shorter text can't be judged fairly.`)
  if (!looksEnglish(text))
    return fail(422, 'language', 'This checker only works on English prose. You were not charged any words.')

  let subject: string
  let plan: PlanId
  let userId: string | null = null
  const ip = ipSubject(request)
  try {
    const user = await currentUser()
    if (user) {
      userId = user.id
      subject = userSubject(user.id)
      plan = effectivePlan((await loadAccount(subject, user.id)).subscription)
    } else {
      const jar = await cookies()
      let guest = jar.get(GUEST_COOKIE)?.value
      if (!guest) {
        guest = randomUUID()
        jar.set(GUEST_COOKIE, guest, {
          httpOnly: true,
          sameSite: 'lax',
          secure: process.env.NODE_ENV === 'production',
          maxAge: 60 * 60 * 24 * 365,
          path: '/',
        })
      }
      subject = guestSubject(guest)
      plan = 'anon'
    }
  } catch (error) {
    console.error('account lookup failed', error)
    return fail(503, 'unavailable', "We couldn't reach the server. Try again in a minute.")
  }

  const limits = PLANS[plan]
  if (text.length > limits.chars)
    return fail(
      402,
      'scan_limit',
      `The ${limits.name} plan checks up to ${limits.chars.toLocaleString('en-US')} characters at a time. This is ${text.length.toLocaleString('en-US')}.`,
      { plan },
    )

  const guestIp = plan === 'anon' ? ip : undefined
  let held
  try {
    held = await reserve({
      subject,
      words,
      limit: limits.words,
      rateSubject: guestIp ?? subject,
      // Guests are counted by address, so leave room for people sharing one.
      rateLimit: guestIp ? limits.perMinute * 4 : limits.perMinute,
      ipSubject: guestIp,
      ipLimit: guestIp ? GUEST_NETWORK_WORDS : undefined,
    })
  } catch (error) {
    console.error('reserve failed', error)
    return fail(503, 'unavailable', "We couldn't reach the server. Try again in a minute.")
  }
  if (!held.ok) {
    if (held.reason === 'rate')
      return fail(429, 'rate', 'Too many scans at once. Wait a minute and try again.')
    if (held.reason === 'network')
      return fail(402, 'network', 'Guest scans from this network are used up for the month. A free account has its own allowance.', { plan })
    const left = Math.max(0, limits.words - (held.used ?? 0))
    return fail(
      402,
      'quota',
      left
        ? `This text is ${words.toLocaleString('en-US')} words and you have ${left.toLocaleString('en-US')} left this month.`
        : `You've used all ${limits.words.toLocaleString('en-US')} words for this month.`,
      { plan, used: held.used, limit: limits.words, resetsAt: nextReset() },
    )
  }

  try {
    const result = await detect(text)
    if (userId) {
      const title = text.split(/\s+/).slice(0, 8).join(' ')
      // History is a convenience, so a failure here must not lose the result.
      await logScan(userId, title, words, result.score, result.verdict).catch((e) => console.error('history failed', e))
    }
    return Response.json({ ...result, text, words, hidden, plan, used: held.used, limit: limits.words })
  } catch (error) {
    console.error('detection failed', error)
    await refund(subject, words, held.period, guestIp).catch((e) => console.error('refund failed', e))
    return fail(500, 'failed', 'The scan failed. Your words were returned, so try again.')
  }
}
