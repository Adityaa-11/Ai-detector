import type { EmailOtpType } from '@supabase/supabase-js'
import { siteUrl } from '@/lib/http'
import { safePath } from '@/lib/safe-path'
import { supabaseServer } from '@/lib/supabase-server'

// Lands every emailed link: sign-up confirmation and password reset.
export async function GET(request: Request) {
  const query = new URL(request.url).searchParams
  const next = safePath(query.get('next'))
  const supabase = await supabaseServer()
  const code = query.get('code')
  const token = query.get('token_hash')
  const type = query.get('type') as EmailOtpType | null

  let ok = false
  if (token && type) ok = !(await supabase.auth.verifyOtp({ token_hash: token, type })).error
  else if (code) ok = !(await supabase.auth.exchangeCodeForSession(code)).error

  return Response.redirect(`${siteUrl(request)}${ok ? next : '/login?notice=link'}`, 303)
}
