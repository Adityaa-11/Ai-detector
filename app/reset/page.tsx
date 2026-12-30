import type { Metadata } from 'next'
import { ResetForm } from '@/components/password-forms'

export const metadata: Metadata = { title: 'Reset password', robots: { index: false } }
export default function Reset() {
  return <div className="mx-auto max-w-md px-4 pt-12"><ResetForm /></div>
}
