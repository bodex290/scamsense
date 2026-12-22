import { getDomain } from 'tldts'
import { findUrls, harden } from './textprep'
import type { Tactic } from './tactics'

/** Everything an opt-in report may contain. There is deliberately no field for the message, the sender or a user ID. */
export type Report = { version: 1; week: string; domains: string[]; tactics: string[] }

function isoWeek(d: Date): string {
  const t = new Date(Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate()))
  t.setUTCDate(t.getUTCDate() + 4 - (t.getUTCDay() || 7))
  const week = Math.ceil(((t.getTime() - Date.UTC(t.getUTCFullYear(), 0, 1)) / 86400000 + 1) / 7)
  return `${t.getUTCFullYear()}-W${String(week).padStart(2, '0')}`
}

/** Keeps only the registrable domain: paths, queries and subdomains can carry a victim's ID, name or email. */
export function buildReport(message: string, tactics: readonly Tactic[], now = new Date()): Report {
  const domains = [...harden(message).matchAll(findUrls())].map((m) => getDomain(m[0])).filter((d): d is string => !!d)
  return { version: 1, week: isoWeek(now), domains: [...new Set(domains)].sort(), tactics: tactics.map((t) => t.id) }
}
