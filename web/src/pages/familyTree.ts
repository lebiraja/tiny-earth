// Places a family as rows of generations. Children sit under the middle of their parents, so lines
// stay short and families stay together.
import type { Relative } from '../net/types'

export const SPACING = 64
export const ROW_HEIGHT = 88

export interface Placed { person: Relative; x: number; y: number }

export function placeFamily(people: Relative[]): Map<number, Placed> {
  const placed = new Map<number, Placed>()
  const rows = new Map<number, Relative[]>()
  for (const person of people) rows.set(person.generation, [...(rows.get(person.generation) ?? []), person])
  const generations = [...rows.keys()].sort((a, b) => a - b)

  generations.forEach((generation, row) => {
    const under = (p: Relative) => {
      const xs = [p.mother, p.father].map((id) => placed.get(id)?.x).filter((x) => x !== undefined)
      return xs.length === 0 ? null : xs.reduce((a, b) => a + b, 0) / xs.length
    }
    const members = rows.get(generation)!
      .map((person) => ({ person, key: under(person) }))
      .sort((a, b) => (a.key ?? -Infinity) - (b.key ?? -Infinity) || a.person.bornStep - b.person.bornStep)
    const start = -((members.length - 1) * SPACING) / 2
    members.forEach(({ person }, i) => placed.set(person.id, { person, x: start + i * SPACING, y: row * ROW_HEIGHT }))
  })
  return placed
}

/** Everyone it descends from and everyone who descends from it, itself included. */
export function lineOf(id: number, people: Relative[]): Set<number> {
  const byId = new Map(people.map((p) => [p.id, p]))
  const children = new Map<number, number[]>()
  for (const p of people) {
    for (const parent of [p.mother, p.father]) if (parent >= 0) children.set(parent, [...(children.get(parent) ?? []), p.id])
  }
  const found = new Set<number>([id])
  const walk = (start: number, next: (at: number) => number[]) => {
    const waiting = [start]
    while (waiting.length > 0) {
      for (const other of next(waiting.pop()!)) {
        if (other >= 0 && !found.has(other)) { found.add(other); waiting.push(other) }
      }
    }
  }
  walk(id, (at) => { const p = byId.get(at); return p ? [p.mother, p.father] : [] })
  walk(id, (at) => children.get(at) ?? [])
  return found
}

/** Similar born brains get similar colours. `brain` holds three positions between 0 and 1. */
export function brainColour([x, y, z]: [number, number, number]): string {
  return `oklab(${(0.42 + 0.22 * z).toFixed(3)} ${((x - 0.5) * 0.26).toFixed(3)} ${((y - 0.5) * 0.26).toFixed(3)})`
}
