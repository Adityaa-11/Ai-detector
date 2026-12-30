'use client'
import Link from 'next/link'
import { useAccount } from './account-context'

export function Header() {
  const { account } = useAccount()
  return (
    <header className="no-print border-b border-line bg-sheet">
      <nav className="wrap flex min-h-16 items-center gap-1 sm:gap-3" aria-label="Main">
        <Link href="/" className="mr-auto text-lg font-bold tracking-tight text-ink no-underline">
          Content<span className="bg-mark px-0.5">Verify</span>
        </Link>
        <Link href="/pricing" className="px-2 py-3 text-ink no-underline hover:underline">Pricing</Link>
        {account?.email ? (
          <Link href="/account" className="btn-quiet">Account</Link>
        ) : (
          <Link href="/login" className="btn-quiet">Sign in</Link>
        )}
      </nav>
    </header>
  )
}
