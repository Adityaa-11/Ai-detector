import 'server-only'
import { createHmac } from 'node:crypto'
import { serverKey } from './env'

export const GUEST_COOKIE = 'cv_guest'

const hash = (value: string) =>
  createHmac('sha256', serverKey()).update(value).digest('hex').slice(0, 32)

// Addresses are only ever stored as a keyed hash.
export function ipSubject(request: Request): string {
  const ip =
    request.headers.get('x-real-ip') ??
    request.headers.get('x-forwarded-for')?.split(',')[0].trim() ??
    'unknown'
  // An IPv6 household owns a whole /64, so count that as one address.
  const network = ip.includes(':') && !ip.includes('.') ? ip.split(':').slice(0, 4).join(':') : ip
  return `ip:${hash(network)}`
}

export const guestSubject = (cookie: string) => `a:${hash(cookie)}`
export const userSubject = (id: string) => `u:${id}`
