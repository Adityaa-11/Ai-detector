import type { Metadata } from 'next'
export const metadata: Metadata = { title: 'Privacy' }
export default function Privacy() {
  return (
    <article className="wrap max-w-prose space-y-5 pt-12 [&_h2]:pt-4 [&_h2]:text-xl">
      <h1 className="text-4xl">Privacy</h1>
      <p>Last updated December 30, 2026.</p>
      <h2>Your text</h2>
      <p>Text you check is sent to our server, scored in memory, and discarded. We don&apos;t store it, sell it, or train on it. Word and PDF files are opened in your browser and never uploaded. An unfinished draft stays in your browser tab until you close it.</p>
      <h2>What we store</h2>
      <p>If you sign in: your email, how many words you&apos;ve used, your plan, and for each check the date, word count, score and first eight words. If you don&apos;t: a random cookie and a scrambled form of your network address, used only to count free words. Old counts are deleted after about three months. If you ask to hear when paid plans open, we keep that email address and use it only for that.</p>
      <h2>Who helps us run this</h2>
      <p>Vercel hosts the site, Supabase stores accounts, and Stripe handles payments. We never see your card number.</p>
      <h2>Cookies</h2>
      <p>Only the ones needed to keep you signed in and count free words. No ads and no tracking.</p>
      <h2>Deleting your data</h2>
      <p>Delete single checks or your whole account from the account page. Stripe keeps payment records as the law requires.</p>
      <h2>Age</h2>
      <p>You must be 13 or older to make an account.</p>
    </article>
  )
}
