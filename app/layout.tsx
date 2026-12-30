import type { Metadata, Viewport } from 'next'
import { Hanken_Grotesk, Source_Serif_4 } from 'next/font/google'
import Link from 'next/link'
import { AccountProvider } from '@/components/account-context'
import { Header } from '@/components/header'
import './globals.css'

const ui = Hanken_Grotesk({ subsets: ['latin'], variable: '--font-ui' })
const serif = Source_Serif_4({ subsets: ['latin'], variable: '--font-serif' })

const site =
  process.env.NEXT_PUBLIC_SITE_URL ||
  (process.env.VERCEL_PROJECT_PRODUCTION_URL ? `https://${process.env.VERCEL_PROJECT_PRODUCTION_URL}` : 'http://localhost:3000')
const description =
  'Check your essay before you turn it in. See which passages read like AI, and how sure the checker is. 10,000 words a month free.'

export const metadata: Metadata = {
  metadataBase: new URL(site),
  title: { default: 'ContentVerify: AI detector for students', template: '%s | ContentVerify' },
  description,
  openGraph: { title: 'ContentVerify: AI detector for students', description, type: 'website' },
}
export const viewport: Viewport = { themeColor: '#ffffff' }

export default function Layout({ children }: { children: React.ReactNode }) {
  const support = process.env.NEXT_PUBLIC_SUPPORT_EMAIL
  return (
    <html lang="en" className={`${ui.variable} ${serif.variable}`}>
      <body className="flex min-h-dvh flex-col">
        <AccountProvider>
          <Header />
          <main className="flex-1">{children}</main>
        </AccountProvider>
        <footer className="no-print mt-20 border-t border-line">
          <div className="wrap flex flex-wrap gap-x-6 gap-y-2 py-8 text-sm text-soft">
            <p className="mr-auto">A score is a hint, never proof.</p>
            <Link href="/privacy">Privacy</Link>
            <Link href="/terms">Terms</Link>
            {support && <a href={`mailto:${support}`}>Contact</a>}
          </div>
        </footer>
      </body>
    </html>
  )
}
