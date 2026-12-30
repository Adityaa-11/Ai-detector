import type { Metadata } from 'next'
import { redirect } from 'next/navigation'
import { NewPasswordForm } from '@/components/password-forms'
import { currentUser } from '@/lib/supabase-server'

export const metadata: Metadata = { title: 'New password', robots: { index: false } }
export default async function Password() {
  if (!(await currentUser())) redirect('/login?notice=link')
  return <div className="mx-auto max-w-md px-4 pt-12"><NewPasswordForm /></div>
}
