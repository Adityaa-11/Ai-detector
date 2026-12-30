import 'server-only'
import { cookies } from 'next/headers'
import { createServerClient } from '@supabase/ssr'
import { supabaseKey, supabaseUrl } from './env'

export async function supabaseServer() {
  const jar = await cookies()
  return createServerClient(supabaseUrl(), supabaseKey(), {
    cookies: {
      getAll: () => jar.getAll(),
      setAll: (list) => {
        try {
          for (const { name, value, options } of list) jar.set(name, value, options)
        } catch {
          // Server components cannot set cookies. proxy.ts refreshes them instead.
        }
      },
    },
  })
}

export async function currentUser() {
  const { data } = await (await supabaseServer()).auth.getUser()
  return data.user
}
