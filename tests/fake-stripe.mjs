// A tiny in-memory Stripe for the billing test: only the endpoints the app calls.
import http from 'node:http'

const db = { customers: {}, products: {}, prices: [], sessions: [], subs: [], configs: [], hooks: [] }
let n = 0
const id = (p) => `${p}_${++n}`
const list = (data) => ({ object: 'list', data, has_more: false })

function parse(body) {
  const out = {}
  for (const [k, v] of new URLSearchParams(body)) {
    const keys = k.replace(/\]/g, '').split('[')
    let o = out
    keys.slice(0, -1).forEach((key) => (o = o[key] ??= {}))
    o[keys.at(-1)] = v
  }
  return out
}

const routes = [
  ['POST', /^\/v1\/customers$/, (_, b) => (db.customers[id('cus')] = { id: `cus_${n}`, ...b })],
  ['GET', /^\/v1\/products\/(.+)$/, ([p]) => db.products[p] ?? 404],
  ['POST', /^\/v1\/products$/, (_, b) => (db.products[b.id] = b)],
  ['GET', /^\/v1\/prices$/, (_, q) => list(db.prices.filter((p) => p.active && Object.values(q.lookup_keys).includes(p.lookup_key)))],
  ['POST', /^\/v1\/prices$/, (_, b) => {
    db.prices.forEach((p) => p.lookup_key === b.lookup_key && (p.lookup_key = null))
    const price = { id: id('price'), active: true, ...b, unit_amount: Number(b.unit_amount) }
    db.prices.push(price)
    return price
  }],
  ['GET', /^\/v1\/checkout\/sessions$/, (_, q) => list(db.sessions.filter((s) => s.customer === q.customer && s.status === q.status))],
  ['POST', /^\/v1\/checkout\/sessions\/(.+)\/expire$/, ([s]) => Object.assign(db.sessions.find((x) => x.id === s), { status: 'expired' })],
  ['POST', /^\/v1\/checkout\/sessions$/, (_, b) => {
    const s = { id: id('cs'), status: 'open', ...b }
    s.url = `http://localhost/${s.id}`
    db.sessions.push(s)
    return s
  }],
  ['GET', /^\/v1\/subscriptions$/, (_, q) => list(db.subs.filter((s) => s.customer === q.customer))],
  ['DELETE', /^\/v1\/subscriptions\/(.+)$/, ([s]) => Object.assign(db.subs.find((x) => x.id === s), { status: 'canceled' })],
  ['GET', /^\/v1\/billing_portal\/configurations$/, () => list(db.configs)],
  ['POST', /^\/v1\/billing_portal\/configurations(?:\/.+)?$/, (_, b) => (db.configs[0] = { id: 'bpc_1', active: true, ...b })],
  ['POST', /^\/v1\/billing_portal\/sessions$/, (_, b) => ({ id: id('bps'), url: 'http://localhost/portal', ...b })],
  ['GET', /^\/v1\/webhook_endpoints$/, () => list(db.hooks)],
  ['POST', /^\/v1\/webhook_endpoints$/, (_, b) => (db.hooks.push(b), { ...b, secret: 'whsec_fake' })],
  // Test controls, not part of Stripe.
  ['POST', /^\/test\/subscribe$/, (_, b) => {
    const price = db.prices.find((p) => p.lookup_key === b.key)
    const sub = {
      id: id('sub'), customer: b.customer, status: b.status ?? 'active', created: n, metadata: {},
      cancel_at_period_end: false, cancel_at: null,
      items: { data: [{ current_period_end: 1893456000, price }] },
    }
    db.subs.push(sub)
    return sub
  }],
  ['POST', /^\/test\/update\/(.+)$/, ([s], b) => Object.assign(db.subs.find((x) => x.id === s), b)],
  ['GET', /^\/test\/db$/, () => db],
]

export const start = (port) =>
  new Promise((resolve) => {
    const server = http.createServer(async (req, res) => {
      const url = new URL(req.url, 'http://x')
      let body = ''
      for await (const chunk of req) body += chunk
      for (const [method, pattern, run] of routes) {
        const m = method === req.method && pattern.exec(url.pathname)
        if (!m) continue
        const out = run(m.slice(1), parse(req.method === 'GET' ? url.search.slice(1) : body))
        res.writeHead(out === 404 ? 404 : 200, { 'Content-Type': 'application/json' })
        return res.end(JSON.stringify(out === 404 ? { error: { type: 'invalid_request_error', code: 'resource_missing' } } : out))
      }
      res.writeHead(500, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ error: { type: 'api_error', message: `fake Stripe has no ${req.method} ${url.pathname}` } }))
    })
    server.listen(port, '127.0.0.1', () => resolve(server))
  })
