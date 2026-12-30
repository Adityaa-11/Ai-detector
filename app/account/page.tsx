import type { Metadata } from 'next'
import { redirect } from 'next/navigation'
import { Suspense } from 'react'
import { AccountPanel, type Scan } from '@/components/account-panel'
import { currentUser, supabaseServer } from '@/lib/supabase-server'

export const metadata: Metadata = { title: 'Account', robots: { index: false } }

export default async function AccountPage() {
  if (!(await currentUser())) redirect('/login?next=/account')
  const { data } = await (await supabaseServer())
    .from('scans')
    .select('id, created_at, title, words, score, verdict')
    .order('created_at', { ascending: false })
    .limit(50)
  return <Suspense><AccountPanel scans={(data ?? []) as Scan[]} /></Suspense>
}
