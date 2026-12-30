import Link from 'next/link'
import { Checker } from '@/components/checker'
import { PLANS } from '@/lib/plans'

const QUESTIONS = [
  [
    'Can a professor use this to prove I cheated?',
    'No, and neither can any other detector. It measures how much text resembles AI writing. It cannot know who typed it. If you get accused, drafts and version history are much stronger evidence.',
  ],
  [
    'How often is it wrong?',
    'We tested it on 394 essays and abstracts written by people. About 5 in 100 were wrongly marked as AI. None of the 158 essays by American high school students and college applicants were, but about 13 in 100 essays by people learning English were. It also misses AI text, especially when it has been reworded.',
  ],
  [
    'Why does the score stop around 85%?',
    'Because more certainty than that would be made up. The score is set from how the checker did on real essays.',
  ],
  [
    'Do you keep my essay?',
    'No. Your text is scored in memory and thrown away. If you sign in, we save the date, word count, score and first eight words so you can find past checks. You can delete those.',
  ],
]

export default function Home() {
  return (
    <>
      <section className="wrap pt-10 pb-4 sm:pt-16">
        <h1 className="max-w-2xl text-4xl leading-[1.08] sm:text-5xl">
          Find out if your essay <span className="whitespace-nowrap bg-[linear-gradient(transparent_12%,var(--color-mark)_12%_92%,transparent_92%)] px-1">reads like AI</span> before someone else does
        </h1>
        <p className="mt-4 mb-8 max-w-xl text-lg text-soft">
          Paste it in and see which passages could get flagged. No account needed for your first {PLANS.anon.words.toLocaleString('en-US')} words.
        </p>
        <Checker />
      </section>
      <section className="wrap no-print mt-20 grid gap-8 md:grid-cols-[1fr_2fr]">
        <h2 className="text-3xl">Fair questions</h2>
        <dl className="space-y-8">
          {QUESTIONS.map(([question, answer]) => (
            <div key={question}>
              <dt className="text-lg font-semibold">{question}</dt>
              <dd className="mt-1 max-w-prose text-soft">{answer}</dd>
            </div>
          ))}
        </dl>
      </section>
      <section className="wrap no-print mt-20">
        <div className="flex flex-wrap items-center gap-4 rounded-xl bg-ink p-6 text-white sm:p-8">
          <p className="mr-auto max-w-lg text-xl font-semibold">A free account checks {PLANS.free.words.toLocaleString('en-US')} words every month.</p>
          <Link href="/pricing" className="inline-flex min-h-11 items-center rounded-lg bg-mark px-5 font-semibold text-ink no-underline">Compare plans</Link>
        </div>
      </section>
    </>
  )
}
