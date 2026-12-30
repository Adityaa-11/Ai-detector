import 'server-only'

function required(name: string): string {
  const value = process.env[name]
  if (!value) throw new Error(`Missing environment variable ${name}`)
  return value
}

export const serverKey = () => required('APP_SERVER_KEY')
export const supabaseUrl = () => required('NEXT_PUBLIC_SUPABASE_URL')
export const supabaseKey = () => required('NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY')
