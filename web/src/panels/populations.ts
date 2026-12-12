// The sums behind the timeline, apart from the drawing so they can be tested.
import type { History, WorldEvent } from '../net/types'

export type MarkKind = 'first' | 'storm' | 'fire'
export interface Mark { step: number; kind: MarkKind; text: string }

/** Where a step sits between the left and right edge. Steps after the last sample stay at the edge. */
export function across(step: number, end: number, width: number): number {
  return end <= 0 ? 0 : Math.min(1, Math.max(0, step / end)) * width
}

/** One population as an SVG path, scaled to its own highest point. */
export function linePath(history: History, values: number[], end: number, width: number, height: number): string {
  const most = Math.max(1, ...values)
  return values.map((value, i) => {
    const x = across(history.step[i], end, width).toFixed(1)
    const y = (height - (value / most) * height).toFixed(1)
    return `${i === 0 ? 'M' : 'L'}${x} ${y}`
  }).join('')
}

/** The index of the value nearest to `wanted` in a rising list. -1 for an empty one. */
export function nearest(rising: number[], wanted: number): number {
  if (rising.length === 0) return -1
  let low = 0
  let high = rising.length - 1
  while (low < high) {
    const middle = (low + high) >> 1
    if (rising[middle] < wanted) low = middle + 1
    else high = middle
  }
  return low > 0 && wanted - rising[low - 1] <= rising[low] - wanted ? low - 1 : low
}

const KINDS: Partial<Record<WorldEvent['kind'], MarkKind>> = { first: 'first', weather: 'storm', fire: 'fire' }
const ORDER: MarkKind[] = ['first', 'fire', 'storm']

/** Marks that would overlap are thinned: first times win, then fires, then weather. */
export function marksFrom(events: WorldEvent[], end: number, width: number, gap = 9): Mark[] {
  const marks = events.flatMap((e): Mark[] => {
    const kind = KINDS[e.kind]
    const weatherEnded = e.kind === 'weather' && e.data.code === 0
    return kind && !weatherEnded ? [{ step: e.step, kind, text: e.text }] : []
  })
  const taken = new Set<number>()
  return marks
    .sort((a, b) => ORDER.indexOf(a.kind) - ORDER.indexOf(b.kind) || a.step - b.step)
    .filter(({ step }) => {
      const slot = Math.round(across(step, end, width) / gap)
      if (taken.has(slot)) return false
      taken.add(slot)
      return true
    })
    .sort((a, b) => a.step - b.step)
}
