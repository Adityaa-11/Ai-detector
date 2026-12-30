import type { Metadata } from 'next'
export const metadata: Metadata = { title: 'Terms' }
export default function Terms() {
  return (
    <article className="wrap max-w-prose space-y-5 pt-12 [&_h2]:pt-4 [&_h2]:text-xl">
      <h1 className="text-4xl">Terms</h1>
      <p>Last updated December 30, 2026.</p>
      <h2>What the score means</h2>
      <p>The score estimates how much text resembles AI writing. It is often wrong in both directions. Don&apos;t use it as the only reason to accuse, grade, fail, hire or reject anyone.</p>
      <h2>Your account</h2>
      <p>One account per person. Don&apos;t share it, get around the word limits, or run automated scans. We may close accounts that do.</p>
      <h2>Your text stays yours</h2>
      <p>You keep all rights to what you check. Only check text you&apos;re allowed to share.</p>
      <h2>Paying and canceling</h2>
      <p>Paid plans renew each month or year until you cancel from the account page. After canceling you keep the plan until the period you paid for ends. Unused words don&apos;t roll over.</p>
      <h2>No guarantee</h2>
      <p>The service is provided as is. As far as the law allows, we aren&apos;t liable for decisions made using a score, and our total liability is limited to what you paid in the past 12 months.</p>
    </article>
  )
}
