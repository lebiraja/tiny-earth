// Finds which connections to draw. All matrices are [to][from], row after row, as in docs/API.md.
import type { WeightsFrame } from '../net/types'

export type Source = 'born' | 'learned' | 'both'
export type LinkKind = 'sense' | 'between' | 'action'
export interface Link { kind: LinkKind; from: number; to: number; weight: number }
export interface Node { kind: 'sense' | 'neuron' | 'action'; index: number }

/** How many of the strongest to show while nothing is pointed at. */
export const SHOWN: Record<LinkKind, number> = { sense: 40, between: 16, action: 36 }

const NOTICEABLE = 1e-4

interface Table { kind: LinkKind; to: number; from: number; parts: Float32Array[] }

function tablesOf(w: WeightsFrame, source: Source): Table[] {
  const pick = (born: Float32Array | null, learned: Float32Array | null) =>
    [source === 'learned' ? null : born, source === 'born' ? null : learned].filter((part) => part !== null)
  return [
    { kind: 'sense', to: w.hidden, from: w.inputs, parts: pick(w.bornSenses, null) },
    { kind: 'between', to: w.hidden, from: w.hidden, parts: pick(w.bornRecurrent, w.learnedRecurrent) },
    { kind: 'action', to: w.outputs, from: w.hidden, parts: pick(w.bornActions, w.learnedActions) },
  ]
}

function linksIn(table: Table, wanted: (to: number, from: number) => boolean): Link[] {
  const links: Link[] = []
  if (table.parts.length === 0) return links
  for (let to = 0; to < table.to; to++) {
    for (let from = 0; from < table.from; from++) {
      if (!wanted(to, from)) continue
      let weight = 0
      for (const part of table.parts) weight += part[to * table.from + from]
      if (Math.abs(weight) > NOTICEABLE) links.push({ kind: table.kind, from, to, weight })
    }
  }
  return links.sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight))
}

/** The strongest connections of each kind. `sees` can leave out senses, to look at one kind of sight. */
export function strongest(w: WeightsFrame, source: Source, sees: (sense: number) => boolean = () => true): Link[] {
  return tablesOf(w, source).flatMap((table) =>
    linksIn(table, (_, from) => table.kind !== 'sense' || sees(from)).slice(0, SHOWN[table.kind]))
}

/** Every connection into and out of one sense, neuron or action. */
export function linksOf(w: WeightsFrame, source: Source, { kind, index }: Node): Link[] {
  return tablesOf(w, source).flatMap((table) => linksIn(table, (to, from) => {
    if (kind === 'sense') return table.kind === 'sense' && from === index
    if (kind === 'action') return table.kind === 'action' && to === index
    return (table.kind !== 'sense' && from === index) || (table.kind !== 'action' && to === index)
  }))
}

export function hasLearned(w: WeightsFrame): boolean {
  const changed = (weight: number) => Math.abs(weight) > NOTICEABLE
  return w.learnedRecurrent.some(changed) || w.learnedActions.some(changed)
}
