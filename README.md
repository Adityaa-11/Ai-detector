# ContentVerify

An AI detector for students. Paste an essay, see which passages read like AI. Free up to a monthly word limit, then paid plans.

Next.js on Vercel, Supabase for accounts and usage, Stripe for payments. The detector runs inside the app, so there is no AI API bill.

| | Guest | Free | Premium | Professional |
|---|---|---|---|---|
| Words a month | 2,000 | 10,000 | 300,000 | 500,000 |
| Characters per check | 5,000 | 10,000 | 50,000 | 150,000 |
| Price | $0 | $0 | $9.99, or $71.88 a year | $19.99, or $143.88 a year |

Limits and prices live in `lib/plans.ts`.

## Launch checklist

The checker works for guests as soon as it is deployed. These steps turn on the rest.

1. **Sign-in links.** Supabase > Authentication > URL Configuration. Set Site URL to the live address and add `https://YOUR-SITE/**` to Redirect URLs.
2. **Email.** Supabase's built-in sender only delivers to members of your own Supabase team. Add an SMTP provider under Authentication > Emails > SMTP Settings. Keep Confirm email on, or people can farm free accounts.
3. **Hosting plan.** Vercel's free Hobby plan is for non-commercial use, so move to Pro before taking payments.
4. **Payments.** With a Stripe account, put `STRIPE_SECRET_KEY=...` in `.env.local` (a test key first), then run this once:

   ```bash
   npm run stripe:setup -- https://YOUR-SITE
   ```

   It creates the plans, billing page and webhook, then prints the webhook secret. Add `STRIPE_SECRET_KEY` and `STRIPE_WEBHOOK_SECRET` in Vercel and redeploy. Until both are set, the pricing page offers "Tell me when paid plans open" instead. To see who asked, run `select * from app_private.waitlist;` in the Supabase SQL editor.
5. **Going from test to live Stripe.** Run the setup again with the live key, swap both variables, and clear test customers with `delete from public.subscriptions;`.
6. Set `NEXT_PUBLIC_SITE_URL`, and `NEXT_PUBLIC_SUPPORT_EMAIL` if you want a contact link.

## How it works

- `lib/detector.ts` splits text into passages of up to 180 words and scores each with two small open models. The overall score is the average, weighted by words.
- `app/api/detect` takes words from the monthly allowance before scanning and gives them back if the scan fails. The database does this in one step, so parallel requests can't overspend.
- Essay text is never stored. Signed-in history keeps the date, word count, score and first eight words.
- Stripe webhooks are only a hint that something changed. The app then reads the current subscription from Stripe, so late, repeated or out-of-order events do no harm.
- The database functions refuse to run without `APP_SERVER_KEY`. Supabase's advisor lists them as publicly callable. That is expected.
- A daily cron clears old counters, which also stops Supabase from pausing the free project.

## How accurate is it

Measured with `scripts/calibrate.mts` on the essays from [Liang et al. 2023](https://github.com/Weixin-Liang/ChatGPT-Detector-Bias), plus 6 passages from a newer model. Share marked "Reads like AI":

| Human writing | Marked AI |
|---|---|
| College application essays (70) | 0% |
| US student essays (88) | 0% |
| Stanford CS abstracts (145) | 6% |
| TOEFL essays by English learners (91) | 13% |

| AI writing | Marked AI |
|---|---|
| GPT-3.5 college essays (31) | 100% |
| GPT-3.5 abstracts (145) | 90% |
| Same abstracts, prompted to sound better (145) | 58% |
| Same essays, prompted to sound better (31) | 45% |
| Newer model (6) | 17%. Of the other five, 3 were "Unclear" and 2 passed as human |

AUROC is 0.929. The cutoffs were chosen on this same data, so expect somewhat worse results in the wild. It is weakest on newer models and reworded text. That is why the site never calls a score proof.

## Develop

```bash
npm install
cp .env.example .env.local   # fill in
npm run dev
npm test                     # unit tests
```

### Set up from scratch

Run the files in `supabase/migrations` in order on a new Supabase project, then store the hash of your `APP_SERVER_KEY`:

```sql
insert into app_private.server_key (sha256) values ('<output of: printf %s "$APP_SERVER_KEY" | shasum -a 256>');
```

### End-to-end test

`npm run e2e` drives the built app in Chromium with a local Supabase and a fake Stripe. It resets the local database.

```bash
npx supabase start
export NEXT_PUBLIC_SUPABASE_URL=http://127.0.0.1:54321 NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY=<from supabase status>
export E2E_SUPABASE_URL=$NEXT_PUBLIC_SUPABASE_URL E2E_SUPABASE_KEY=$NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY
export E2E_SQL="docker exec -i supabase_db_contentverify psql -U postgres -v ON_ERROR_STOP=1 -At"
npm run build && npm run e2e
```

Set `E2E_CHROMIUM` to a Chromium binary if Playwright's own is not installed.

## Credits

Models: [Deckard618/textdet](https://huggingface.co/Deckard618/textdet) (Ettin 68M) and [limanup/e5-small](https://huggingface.co/limanup/e5-small). Both are published under the MIT license. See `THIRD_PARTY.md`.
