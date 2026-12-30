'use client'
import { createContext, useCallback, useContext, useEffect, useState } from 'react'
import type { Interval, PlanId } from '@/lib/plans'

export interface Account {
  email: string | null
  plan: PlanId
  used: number
  limit: number
  resetsAt: string
  subscription: {
    status: string
    interval: Interval | null
    periodEnd: string | null
    cancelAtPeriodEnd: boolean
  } | null
  paymentsOn: boolean
}

interface Value {
  account: Account | null
  failed: boolean
  refresh: () => Promise<void>
  setUsed: (used: number) => void
}
const Context = createContext<Value | null>(null)

export function AccountProvider({ children }: { children: React.ReactNode }) {
  const [account, setAccount] = useState<Account | null>(null)
  const [failed, setFailed] = useState(false)
  const refresh = useCallback(async () => {
    try {
      const response = await fetch('/api/account')
      if (!response.ok) throw new Error()
      setAccount(await response.json())
      setFailed(false)
    } catch {
      setFailed(true)
    }
  }, [])
  const setUsed = useCallback((used: number) => setAccount((a) => (a ? { ...a, used } : a)), [])
  useEffect(() => void refresh(), [refresh])
  return <Context value={{ account, failed, refresh, setUsed }}>{children}</Context>
}

export const useAccount = () => useContext(Context)!

export async function post<T>(url: string, body: object = {}): Promise<T> {
  let response: Response
  try {
    response = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    })
  } catch {
    throw new ApiError('offline', "We couldn't reach the server. Check your connection and try again.")
  }
  const data = await response.json().catch(() => null)
  if (!response.ok)
    throw new ApiError(
      data?.error?.code ?? 'failed',
      data?.error?.message ?? 'The server took too long or had a problem. Try again.',
    )
  return data
}

export class ApiError extends Error {
  code: string
  constructor(code: string, message: string) {
    super(message)
    this.code = code
  }
}
