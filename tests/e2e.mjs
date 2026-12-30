// Drives the built app in a real browser against a local Supabase and a fake Stripe.
//   npm run build && npm run e2e   (setup is in README.md)
import { spawn } from 'node:child_process'
import { createHash, randomBytes } from 'node:crypto'
import { mkdirSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'
import assert from 'node:assert/strict'
import { chromium } from 'playwright-core'
import Stripe from 'stripe'
import { start as startStripe } from './fake-stripe.mjs'

const API = process.env.E2E_SUPABASE_URL
const ANON = process.env.E2E_SUPABASE_KEY
const MAIL = process.env.E2E_MAIL_URL ?? 'http://127.0.0.1:54324'
const SQL = process.env.E2E_SQL // command that runs SQL from stdin
assert(API?.includes('127.0.0.1') && ANON && SQL, 'Set E2E_SUPABASE_URL, E2E_SUPABASE_KEY and E2E_SQL. Local only.')

const PORT = 3100
const STRIPE_PORT = 3101
const SITE = `http://localhost:${PORT}`
const SHOTS = path.join(tmpdir(), 'contentverify-e2e')
mkdirSync(SHOTS, { recursive: true })
const KEY = randomBytes(32).toString('hex')
const HOOK = 'whsec_local_test'
const stripeEnv = { STRIPE_SECRET_KEY: 'sk_test_fake', STRIPE_MOCK_PORT: String(STRIPE_PORT) }

const run = (cmd, input = '', env = {}) =>
  new Promise((resolve, reject) => {
    const child = spawn(cmd, { shell: true, env: { ...process.env, ...env } })
    let out = ''
    child.stdout.on('data', (d) => (out += d))
    child.stderr.on('data', (d) => (out += d))
    child.on('close', (code) => (code ? reject(new Error(out)) : resolve(out)))
    child.stdin.end(input)
  })
const sql = (q) => run(SQL, q)

const HUMAN = `My brother taught me to drive in the lot behind the closed Kmart because our dad had already given up on both of us. The car was a Corolla with one working speaker, and it was always the left one, so every song I learned that summer I only half know. He would sit there eating sunflower seeds and saying nothing until I did something really dumb, and then he'd say "huh." That was it. Huh. I hit a cart return once, going maybe four miles an hour, and he got out and looked at it for a long time and got back in and said huh. I think about that more than anything a teacher ever told me. When I started working the register at the hardware store I messed up a contractor's order so bad we had to send a truck back out, and my manager was yelling, and all I could hear was my brother not yelling. So I fixed it. I called the guy, I drove the stuff over myself in the same Corolla, and he gave me a Gatorade.`
const AI = `Artificial intelligence has emerged as a transformative force in modern education, reshaping how students learn and how educators teach. One of the most significant benefits is personalized learning, which allows systems to adapt content to the individual needs of each student. In addition, automated tools can reduce administrative burdens, enabling teachers to focus on meaningful interactions. However, it is important to acknowledge the challenges associated with this technology. Concerns about data privacy, algorithmic bias, and overreliance on automated systems must be carefully addressed. Furthermore, unequal access to technology may widen existing gaps between students. In conclusion, artificial intelligence offers tremendous potential to enhance education, but its implementation must be guided by ethical considerations and a commitment to equity.`

const results = []
// After a failed `must` step the rest would only fail for the same reason, so skip them.
let stopped = false
async function step(name, fn, must = false) {
  if (stopped) return
  try {
    await fn()
    results.push(true)
    console.log('PASS', name)
  } catch (error) {
    results.push(false)
    stopped = must
    await shot(`failed-${results.length}`).catch(() => {})
    console.log('FAIL', name, '\n    ', String(error.message).split('\n').slice(0, 6).join('\n     '))
  }
}

const fake = await startStripe(STRIPE_PORT)
const stripeTest = (p, body) =>
  fetch(`http://127.0.0.1:${STRIPE_PORT}${p}`, body ? { method: 'POST', body: new URLSearchParams(body) } : {}).then((r) => r.json())
await sql(`insert into app_private.server_key (sha256) values ('${createHash('sha256').update(KEY).digest('hex')}')
  on conflict (id) do update set sha256 = excluded.sha256; truncate app_private.usage, app_private.hits; delete from auth.users;`)
const app = spawn('npx', ['next', 'start', '-p', String(PORT)], {
  detached: true,
  env: {
    ...process.env, ...stripeEnv,
    APP_SERVER_KEY: KEY, CRON_SECRET: 'cron-test', STRIPE_WEBHOOK_SECRET: HOOK, NEXT_PUBLIC_SITE_URL: '',
  },
})
let log = ''
app.stdout.on('data', (d) => (log += d))
app.stderr.on('data', (d) => (log += d))
for (let i = 0; i < 60; i++) {
  if (await fetch(SITE).then((r) => r.ok, () => false)) break
  await new Promise((r) => setTimeout(r, 250))
}

const browser = await chromium.launch(process.env.E2E_CHROMIUM ? { executablePath: process.env.E2E_CHROMIUM } : {})
const context = await browser.newContext({ viewport: { width: 1200, height: 900 } })
const page = await context.newPage()
page.setDefaultTimeout(8000)
const problems = []
page.on('pageerror', (e) => problems.push(e.message))
page.on('console', (m) => m.type() === 'error' && !/status of (4|5)\d\d/.test(m.text()) && problems.push(m.text()))
const shot = (name) => page.screenshot({ path: path.join(SHOTS, `${name}.png`), fullPage: true })
const api = async (url, body, ctx = context) => {
  const r = await (body ? ctx.request.post(SITE + url, { data: body }) : ctx.request.get(SITE + url))
  return { status: r.status(), body: await r.json().catch(() => null) }
}
const scanApi = (text, ctx) => api('/api/detect', { text }, ctx)
async function emailLink(to) {
  for (let i = 0; i < 40; i++) {
    const { messages } = await fetch(`${MAIL}/api/v1/search?query=${encodeURIComponent(`to:${to}`)}`).then((r) => r.json())
    if (messages?.[0]) {
      const { HTML, ID } = await fetch(`${MAIL}/api/v1/message/${messages[0].ID}`).then((r) => r.json())
      await fetch(`${MAIL}/api/v1/messages`, { method: 'DELETE', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ IDs: [ID] }) })
      return HTML.match(/href="([^"]+verify[^"]+)"/)[1].replaceAll('&amp;', '&')
    }
    await new Promise((r) => setTimeout(r, 250))
  }
  throw new Error('no email arrived')
}
const signer = new Stripe('sk_test_fake')
const webhook = (type, customer, secret = HOOK) => {
  const payload = JSON.stringify({ id: 'evt_1', object: 'event', type, data: { object: { customer } } })
  return fetch(`${SITE}/api/billing/webhook`, {
    method: 'POST', body: payload,
    headers: { 'stripe-signature': signer.webhooks.generateTestHeaderString({ payload, secret }) },
  }).then((r) => r.status)
}
const EMAIL = `student${Date.now()}@example.com`
const PASS = randomBytes(12).toString('base64url')
const PASS2 = randomBytes(12).toString('base64url')
let customer
let sub

// Guests
await step('home page loads', async () => {
  await page.goto(SITE)
  await page.getByText('2,000 words left this month').waitFor()
  await shot('home')
})
await step('short text cannot be sent', async () => {
  await page.locator('#essay').fill('too short')
  assert(await page.getByRole('button', { name: 'Check my text' }).isDisabled())
  await page.getByText('Add 48 more words').waitFor()
})
await step('AI text is flagged and words are counted', async () => {
  await page.locator('#essay').fill(AI)
  await page.getByRole('button', { name: 'Check my text' }).click()
  await page.getByRole('heading', { name: 'Reads like AI', exact: true }).waitFor()
  await shot('report-ai')
  assert.equal((await api('/api/account')).body.used, 118)
})
await step('human text is not flagged', async () => {
  await page.getByRole('button', { name: 'Check something else' }).click()
  await page.locator('#essay').fill(HUMAN)
  await page.getByRole('button', { name: 'Check my text' }).click()
  await page.getByRole('heading', { name: 'Reads like a person wrote it' }).waitFor()
  await shot('report-human')
})
await step('a text file opens in the editor, a bad type is refused', async () => {
  await page.getByRole('button', { name: 'Check something else' }).click()
  await page.locator('input[type=file]').setInputFiles({ name: 'e.txt', mimeType: 'text/plain', buffer: Buffer.from(HUMAN) })
  await page.waitForFunction((t) => document.querySelector('#essay').value === t, HUMAN)
  await page.locator('input[type=file]').setInputFiles({ name: 'e.png', mimeType: 'image/png', buffer: Buffer.from('x') })
  await page.getByText('Use a .docx, .pdf').waitFor()
})
for (const type of ['docx', 'pdf'])
  if (process.env[`E2E_${type.toUpperCase()}`])
    await step(`a .${type} file opens in the editor`, async () => {
      await page.locator('#essay').fill('')
      await page.locator('input[type=file]').setInputFiles(process.env[`E2E_${type.toUpperCase()}`])
      await page.waitForFunction(() => /brother taught me to drive/.test(document.querySelector('#essay').value), null, { timeout: 15000 })
    })
await step('server rejects bad input without charging', async () => {
  const before = (await api('/api/account')).body.used
  assert.equal((await scanApi('')).body.error.code, 'empty')
  assert.equal((await scanApi(42)).body.error.code, 'empty')
  assert.equal((await scanApi('one two')).body.error.code, 'too_short')
  assert.equal((await scanApi('El perro grande corre por el parque con su amigo cada tarde. '.repeat(10))).body.error.code, 'language')
  assert.equal((await scanApi(HUMAN.repeat(8))).body.error.code, 'scan_limit')
  assert.equal((await scanApi('a '.repeat(600_000))).status, 413)
  assert.equal((await api('/api/account')).body.used, before)
})
await step('requests from another site are blocked', async () => {
  const r = await context.request.post(`${SITE}/api/detect`, { data: { text: HUMAN }, headers: { origin: 'https://evil.example' } })
  assert.equal(r.status(), 403)
})
await step('guest limit shows the sign-up wall', async () => {
  await sql(`update app_private.usage set words = 1990 where subject like 'a:%'`)
  await page.reload()
  await page.locator('#essay').fill(HUMAN)
  await page.getByRole('button', { name: 'Check my text' }).click()
  await page.getByRole('link', { name: 'Get 10,000 free words' }).waitFor()
  await shot('wall-guest')
})
await step('clearing cookies cannot get past the network limit', async () => {
  await sql(`update app_private.usage set words = 39990 where subject like 'ip:%'`)
  const fresh = await browser.newContext()
  assert.equal((await scanApi(HUMAN, fresh)).body.error.code, 'network')
  await fresh.close()
})
await step('billing and account pages need sign-in', async () => {
  assert.equal((await api('/api/billing/checkout', { plan: 'pro', interval: 'month' })).status, 401)
  assert.equal((await api('/api/account/delete', { confirm: 'DELETE' })).status, 401)
  await page.goto(`${SITE}/account`)
  await page.waitForURL(/\/login/)
})

// Accounts
await step('sign up, confirm by email, draft survives', async () => {
  await page.goto(SITE)
  assert.equal(await page.locator('#essay').inputValue(), HUMAN)
  await page.goto(`${SITE}/login?mode=signup`)
  await page.getByLabel('Email').fill(EMAIL)
  await page.getByLabel('Password').fill(PASS)
  await shot('signup')
  await page.getByRole('button', { name: 'Create account' }).click()
  await page.getByText('Check your email').waitFor()
  await page.goto(await emailLink(EMAIL))
  await page.getByText('10,000 words left this month').waitFor()
}, true)
await step('a used link explains itself', async () => {
  await page.goto(`${SITE}/auth/confirm?code=nope&next=//evil.example`)
  await page.getByText('That link has expired').waitFor()
})
await step('scan is saved to history', async () => {
  assert.equal((await scanApi(AI)).status, 200)
  await page.goto(`${SITE}/account`)
  await page.getByText('Artificial intelligence has emerged').waitFor()
  await shot('account-free')
})
await step('parallel scans cannot overspend', async () => {
  await sql(`update app_private.usage set words = 9700 where subject like 'u:%'; truncate app_private.hits`)
  const all = await Promise.all(Array.from({ length: 6 }, () => scanApi(AI)))
  assert.equal(all.filter((r) => r.status === 200).length, 2)
  assert.equal((await api('/api/account')).body.used, 9936)
})
await step('burst of scans is rate limited', async () => {
  await sql(`truncate app_private.hits`)
  const all = await Promise.all(Array.from({ length: 14 }, () => scanApi(AI)))
  assert(all.some((r) => r.status === 429))
})
await step('free limit shows the paywall', async () => {
  await sql(`truncate app_private.hits`)
  await page.goto(SITE)
  await page.locator('#essay').fill(AI)
  await page.getByRole('button', { name: 'Check my text' }).click()
  await page.getByText('you have 64 left this month').waitFor()
  await shot('wall-free')
  await page.getByRole('link', { name: 'See plans' }).click()
  await page.getByRole('button', { name: 'Get Premium' }).waitFor()
  await shot('pricing')
})

// Database rules
await step('browsers cannot give themselves a plan or see others', async () => {
  const token = JSON.parse(await run(`curl -s '${API}/auth/v1/token?grant_type=password' -H 'apikey: ${ANON}' -H 'Content-Type: application/json' -d @-`, JSON.stringify({ email: EMAIL, password: PASS }))).access_token
  const rest = (p, init = {}) => fetch(`${API}/rest/v1/${p}`, { ...init, headers: { apikey: ANON, Authorization: `Bearer ${token}`, 'Content-Type': 'application/json' } })
  const uid = JSON.parse(atob(token.split('.')[1])).sub
  assert((await rest('subscriptions', { method: 'POST', body: JSON.stringify({ user_id: uid, plan: 'pro', status: 'active' }) })).status >= 400)
  assert((await rest('scans', { method: 'POST', body: JSON.stringify({ user_id: uid, title: 'x', words: 1, score: 0, verdict: 'ai' }) })).status >= 400)
  assert((await rest('rpc/app_delete_user', { method: 'POST', body: JSON.stringify({ p_key: 'guess', p_user: uid }) })).status >= 400)
  assert((await rest('rpc/app_account', { method: 'POST', body: JSON.stringify({ p_key: null, p_subject: `u:${uid}` }) })).status >= 400)
  const anon = await fetch(`${API}/rest/v1/scans`, { headers: { apikey: ANON } })
  assert(anon.status >= 400 || (await anon.json()).length === 0)
})

// Paying
await step('setup script creates prices and is safe to rerun', async () => {
  await run(`node scripts/stripe-setup.mjs https://example.com`, '', stripeEnv)
  await run(`node scripts/stripe-setup.mjs https://example.com`, '', stripeEnv)
  const db = await stripeTest('/test/db')
  assert.equal(db.prices.length, 4)
  assert.equal(db.hooks.length, 1)
})
await step('checkout opens and older checkouts are closed', async () => {
  const first = await api('/api/billing/checkout', { plan: 'premium', interval: 'month' })
  assert.equal(first.status, 200, JSON.stringify(first.body))
  await api('/api/billing/checkout', { plan: 'premium', interval: 'year' })
  assert.equal((await api('/api/billing/checkout', { plan: 'gold', interval: 'year' })).status, 400)
  const { sessions, customers } = await stripeTest('/test/db')
  assert.deepEqual(sessions.map((s) => s.status), ['expired', 'open'])
  assert.equal(Object.keys(customers).length, 1)
  customer = sessions[0].customer
})
await step('forged webhook is refused', async () => assert.equal(await webhook('customer.subscription.created', customer, 'whsec_wrong'), 400))
await step('paying unlocks Premium right away', async () => {
  sub = await stripeTest('/test/subscribe', { customer, key: 'contentverify_premium_month' })
  assert.equal(await webhook('checkout.session.completed', customer), 200)
  await page.goto(`${SITE}/account?checkout=done`)
  await page.getByText("You're on Premium").waitFor()
  await shot('account-premium')
  await page.goto(SITE)
  await page.getByText('of 50,000 characters').waitFor()
  assert.equal((await scanApi(AI)).status, 200)
}, true)
await step('plan is right on return even with no webhook', async () => {
  await sql(`update public.subscriptions set plan = 'free', status = 'none'`)
  await page.goto(`${SITE}/account?checkout=done`)
  await page.getByText("You're on Premium").waitFor()
})
await step('a subscriber is never sent to a second checkout', async () => {
  assert.match((await api('/api/billing/checkout', { plan: 'pro', interval: 'month' })).body.url, /portal/)
})
await step('late payment keeps access and warns', async () => {
  await stripeTest(`/test/update/${sub.id}`, { status: 'past_due' })
  await webhook('customer.subscription.updated', customer)
  await page.goto(`${SITE}/account`)
  await page.getByText("Your last payment didn't go through").waitFor()
  assert.equal((await api('/api/account')).body.plan, 'premium')
})
await step('stale webhook after cancel cannot bring the plan back', async () => {
  await stripeTest(`/test/update/${sub.id}`, { status: 'canceled' })
  await webhook('customer.subscription.deleted', customer)
  await webhook('customer.subscription.updated', customer)
  assert.equal((await api('/api/account')).body.plan, 'free')
})
await step('resubscribing to Professional works', async () => {
  assert.doesNotMatch((await api('/api/billing/checkout', { plan: 'pro', interval: 'year' })).body.url, /portal/)
  sub = await stripeTest('/test/subscribe', { customer, key: 'contentverify_pro_year' })
  await webhook('customer.subscription.created', customer)
  assert.equal((await api('/api/account')).body.plan, 'pro')
})
await step('a long Professional scan finishes', async () => {
  const long = Array.from({ length: 150 }, () => HUMAN).join('\n\n').slice(0, 149_000)
  const t = Date.now()
  const r = await scanApi(long)
  assert.equal(r.status, 200, JSON.stringify(r.body).slice(0, 200))
  console.log(`     ${r.body.words} words in ${((Date.now() - t) / 1000).toFixed(1)}s`)
})

// Leaving
await step('password reset by email', async () => {
  await page.goto(`${SITE}/account`)
  await page.getByRole('button', { name: 'Sign out' }).click()
  await page.getByRole('link', { name: 'Sign in' }).waitFor()
  await sql(`update auth.users set confirmation_sent_at = null, recovery_sent_at = null`)
  await page.goto(`${SITE}/reset`)
  await page.getByLabel('Email').fill(EMAIL)
  await page.getByRole('button', { name: 'Send reset link' }).click()
  await page.getByText('Check your email').waitFor()
  await page.goto(await emailLink(EMAIL))
  await page.getByLabel('New password').fill(PASS2)
  await page.getByRole('button', { name: 'Save password' }).click()
  await page.getByText('Password changed').waitFor()
})
await step('old password fails, new one works, and next is honoured', async () => {
  await page.getByRole('button', { name: 'Sign out' }).click()
  await page.getByRole('link', { name: 'Sign in' }).waitFor()
  await page.goto(`${SITE}/login?next=/pricing`)
  await page.getByLabel('Email').fill(EMAIL)
  await page.getByLabel('Password').fill(PASS)
  await page.getByRole('button', { name: 'Sign in' }).click()
  await page.getByText('don\u2019t match').waitFor()
  await page.getByLabel('Password').fill(PASS2)
  await page.getByRole('button', { name: 'Sign in' }).click()
  await page.waitForURL(`${SITE}/pricing`)
})
await step('history can be deleted', async () => {
  await page.goto(`${SITE}/account`)
  await page.getByRole('button', { name: 'Delete all' }).click()
  await page.getByText('Nothing here yet').waitFor()
  await page.reload()
  await page.getByText('Nothing here yet').waitFor()
})
await step('phone layout does not scroll sideways', async () => {
  await page.setViewportSize({ width: 360, height: 740 })
  for (const p of ['/', '/pricing', '/account', '/login', '/privacy']) {
    await page.goto(SITE + p)
    await page.waitForTimeout(150)
    const over = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)
    assert(over <= 0, `${p} is ${over}px too wide`)
    await shot(`phone${p.replace('/', '-')}`)
  }
  await page.setViewportSize({ width: 1200, height: 900 })
})
await step('deleting the account cancels billing and erases data', async () => {
  await page.goto(`${SITE}/account`)
  await page.getByText('Delete account').click()
  await page.getByLabel('Type DELETE').fill('DELETE')
  await page.getByRole('button', { name: 'Delete my account' }).click()
  await page.waitForURL(`${SITE}/`)
  await page.getByRole('link', { name: 'Sign in' }).waitFor()
  assert((await stripeTest('/test/db')).subs.every((s) => s.status === 'canceled'))
  assert.match(await sql(`select 'left:' || ((select count(*) from auth.users) + (select count(*) from public.subscriptions) + (select count(*) from app_private.usage where subject like 'u:%'));`), /left:0/)
  assert.equal(await webhook('customer.subscription.deleted', customer), 200)
})
await step('cron needs its secret', async () => {
  assert.equal((await fetch(`${SITE}/api/cron`)).status, 401)
  assert.equal((await fetch(`${SITE}/api/cron`, { headers: { authorization: 'Bearer cron-test' } })).status, 200)
})
await step('no browser errors', async () => assert.deepEqual(problems, []))

await browser.close()
fake.close()
process.kill(-app.pid)
const failed = results.filter((r) => !r).length
if (failed) writeFileSync(path.join(SHOTS, 'server.log'), log)
console.log(`\n${results.length - failed} passed, ${failed} failed. Screenshots: ${SHOTS}`)
process.exit(failed ? 1 : 0)
