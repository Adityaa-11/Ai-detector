import type { Metadata } from 'next'
import { Suspense } from 'react'
import { Plans } from '@/components/plans'

export const metadata: Metadata = { title: 'Pricing', description: 'Check 10,000 words a month free, or up to 500,000 on a paid plan.' }

export default function Pricing() {
  return (
    <section className="wrap pt-10 sm:pt-16">
      <h1 className="text-4xl sm:text-5xl">Start free. Pay when you write more.</h1>
      <Suspense><Plans /></Suspense>
      <p className="mt-8 max-w-prose text-soft">
        Words reset on the 1st of each month and don&apos;t roll over. Every plan uses the same checker, so paying never changes your score. Cancel any time and keep your plan until the end of the period you paid for.
      </p>
    </section>
  )
}
