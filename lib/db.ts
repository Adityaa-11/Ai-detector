import 'server-only'
import { createClient } from '@supabase/supabase-js'
import { serverKey, supabaseKey, supabaseUrl } from './env'
import type { SubscriptionRow } from './plans'

// Every call carries APP_SERVER_KEY. See supabase/migrations for the trust model.
async function rpc<T>(name: string, args: Record<string, unknown>): Promise<T> {
  const client = createClient(supabaseUrl(), supabaseKey(), {
    auth: { persistSession: false, autoRefreshToken: false },
  })
  const { data, error } = await client.rpc(name, { p_key: serverKey(), ...args })
  if (error) throw new Error(`${name}: ${error.message}`)
  return data as T
}

export type Reservation =
  | { ok: true; used: number; period: string }
  | { ok: false; reason: 'rate' | 'quota' | 'network'; used?: number }

export const reserve = (a: {
  subject: string
  words: number
  limit: number
  rateSubject: string
  rateLimit: number
  ipSubject?: string
  ipLimit?: number
}) =>
  rpc<Reservation>('app_reserve', {
    p_subject: a.subject,
    p_words: a.words,
    p_limit: a.limit,
    p_rate_subject: a.rateSubject,
    p_rate_limit: a.rateLimit,
    p_ip_subject: a.ipSubject ?? null,
    p_ip_limit: a.ipLimit ?? null,
  })

export const refund = (subject: string, words: number, period: string, ipSubject?: string) =>
  rpc<void>('app_refund', {
    p_subject: subject,
    p_words: words,
    p_period: period,
    p_ip_subject: ipSubject ?? null,
  })

export const loadAccount = (subject: string, userId: string | null) =>
  rpc<{ used: number; subscription: SubscriptionRow | null }>('app_account', {
    p_subject: subject,
    p_user: userId,
  })

export const logScan = (userId: string, title: string, words: number, score: number, verdict: string) =>
  rpc<string>('app_log_scan', {
    p_user: userId,
    p_title: title,
    p_words: words,
    p_score: score,
    p_verdict: verdict,
  })

export const setCustomer = (userId: string, customer: string) =>
  rpc<string>('app_set_customer', { p_user: userId, p_customer: customer })

export const setSubscription = (
  customer: string,
  s: {
    id: string | null
    plan: string
    status: string
    interval: string | null
    periodEnd: string | null
    cancel: boolean
  },
) =>
  rpc<boolean>('app_set_subscription', {
    p_customer: customer,
    p_subscription: s.id,
    p_plan: s.plan,
    p_status: s.status,
    p_interval: s.interval,
    p_period_end: s.periodEnd,
    p_cancel: s.cancel,
  })

export const deleteUser = (userId: string) => rpc<void>('app_delete_user', { p_user: userId })
export const cleanup = () => rpc<void>('app_cleanup', {})
export const joinWaitlist = (email: string, plan: string, rateSubject: string) =>
  rpc<boolean>('app_join_waitlist', { p_email: email, p_plan: plan, p_rate_subject: rateSubject })
