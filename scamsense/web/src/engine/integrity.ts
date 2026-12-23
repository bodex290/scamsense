export async function sha256Hex(data: ArrayBuffer): Promise<string> {
  const d = await crypto.subtle.digest('SHA-256', data)
  return [...new Uint8Array(d)].map((b) => b.toString(16).padStart(2, '0')).join('')
}

/** Refuse to run a model file that is not the one that was tested. */
export async function verify(name: string, data: ArrayBuffer, expected: string): Promise<void> {
  if ((await sha256Hex(data)) !== expected) throw new Error(`Integrity check failed for ${name}`)
}
