import type { Metadata } from 'next'
import { Suspense } from 'react'
import { LoginForm } from '@/components/login-form'

export const metadata: Metadata = { title: 'Sign in', robots: { index: false } }
export default function Login() {
  return <div className="mx-auto max-w-md px-4 pt-12"><Suspense><LoginForm /></Suspense></div>
}
