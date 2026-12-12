// One typed function for every HTTP path of docs/API.md. With ?demo=1 they answer with made-up data.
import type {
  Discovery, EventKind, GateResult, History, Layout, Relative, RunInfo, WorldEvent, WorldSummary,
} from './types'

export interface Health { ok: boolean; device: string; run: string | null; step: number }
export interface Moment { step: number; file: string }
export interface EventQuery { after?: number; limit?: number; kinds?: EventKind[]; newest?: boolean }
export type SpeciesName = 'grazer' | 'predator' | 'human'

export function inDemo(): boolean {
  return new URLSearchParams(window.location.search).get('demo') === '1'
}

const demo = () => import('./demo')

async function get<T>(path: string, signal?: AbortSignal): Promise<T> {
  const answer = await fetch(path, { signal: signal ?? null, headers: { accept: 'application/json' } })
  if (!answer.ok) throw new Error(`The server answered ${answer.status} for ${path}`)
  return await answer.json() as T
}

const runPath = (run: string, rest: string, query: Record<string, string | number> = {}): string => {
  const search = new URLSearchParams(Object.entries(query).map(([k, v]) => [k, String(v)])).toString()
  return `/api/runs/${encodeURIComponent(run)}/${rest}${search && `?${search}`}`
}

export async function getHealth(signal?: AbortSignal): Promise<Health> {
  return inDemo() ? (await demo()).demoHealth() : get('/health', signal)
}

export async function getLayout(signal?: AbortSignal): Promise<Layout> {
  return inDemo() ? (await demo()).demoLayout() : get('/api/layout', signal)
}

export async function getRuns(signal?: AbortSignal): Promise<RunInfo[]> {
  return inDemo() ? (await demo()).demoRuns() : get('/api/runs', signal)
}

export async function getHistory(run: string, world: number, signal?: AbortSignal): Promise<History> {
  return inDemo() ? (await demo()).demoHistory() : get(runPath(run, 'history', { world }), signal)
}

export async function getEvents(
  run: string, world: number, query: EventQuery = {}, signal?: AbortSignal,
): Promise<WorldEvent[]> {
  const { after = 0, limit = 200, kinds = [], newest = false } = query
  if (inDemo()) return (await demo()).demoEvents({ after, limit, kinds, newest })
  const chosen: Record<string, string> = { ...(kinds.length > 0 ? { kinds: kinds.join(',') } : {}), ...(newest ? { newest: '1' } : {}) }
  return get(runPath(run, 'events', { world, after, limit, ...chosen }), signal)
}

export async function getMoments(run: string, world: number, signal?: AbortSignal): Promise<Moment[]> {
  return inDemo() ? (await demo()).demoMoments() : get(runPath(run, 'moments', { world }), signal)
}

export async function getFamily(
  run: string, world: number, species: SpeciesName, signal?: AbortSignal,
): Promise<Relative[]> {
  return inDemo() ? (await demo()).demoFamily(species) : get(runPath(run, 'family', { world, species }), signal)
}

export async function getDiscoveries(run: string, world: number, signal?: AbortSignal): Promise<Discovery[]> {
  return inDemo() ? (await demo()).demoDiscoveries() : get(runPath(run, 'discoveries', { world }), signal)
}

export async function getWorlds(run: string, signal?: AbortSignal): Promise<WorldSummary[]> {
  return inDemo() ? (await demo()).demoWorlds() : get(runPath(run, 'worlds'), signal)
}

export async function getLab(signal?: AbortSignal): Promise<GateResult[]> {
  return inDemo() ? (await demo()).demoLab() : get('/api/lab', signal)
}
