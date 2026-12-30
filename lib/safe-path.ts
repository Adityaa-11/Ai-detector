// Only paths on this site, so a crafted link cannot send people elsewhere.
export const safePath = (value: string | null | undefined, fallback = '/') =>
  value && /^\/(?![/\\])[^\\\s]*$/.test(value) ? value : fallback
