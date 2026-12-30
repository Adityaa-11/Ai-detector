import { NextResponse, type NextRequest } from 'next/server'
import { createServerClient } from '@supabase/ssr'

// Keeps the sign-in cookie fresh.
export async function proxy(request: NextRequest) {
  let response = NextResponse.next({ request })
  // Guests have nothing to refresh, so skip the round trip.
  if (!request.cookies.getAll().some((c) => c.name.startsWith('sb-'))) return response
  const supabase = createServerClient(
    process.env.NEXT_PUBLIC_SUPABASE_URL!,
    process.env.NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY!,
    {
      cookies: {
        getAll: () => request.cookies.getAll(),
        setAll: (list) => {
          for (const { name, value } of list) request.cookies.set(name, value)
          response = NextResponse.next({ request })
          for (const { name, value, options } of list) response.cookies.set(name, value, options)
        },
      },
    },
  )
  await supabase.auth.getUser()
  return response
}

export const config = {
  matcher: ['/((?!_next/|api/billing/webhook|api/cron|.*\\.(?:svg|png|ico|txt|xml|mjs|wasm)$).*)'],
}
