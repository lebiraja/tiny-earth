// Plain words for what the engine reports as numbers and short codes.
import type { Creature, Layout, RunInfo, Species, Thing } from '../net/types'
import type { SpeciesName } from '../net/api'

export const SPECIES_NAMES: SpeciesName[] = ['grazer', 'predator', 'human']
export const PLURALS = ['Grazers', 'Predators', 'Humans']
export const SPECIES_COLOURS = ['var(--grazer)', 'var(--predator)', 'var(--human)']
const STAGES = ['infant', 'child', 'adult', 'elder']

export const count = (n: number) => Math.round(n).toLocaleString('en')
export const plural = (n: number, one: string, many = `${one}s`) => `${count(n)} ${n === 1 ? one : many}`
export const capital = (text: string) => text.charAt(0).toUpperCase() + text.slice(1)

export function kindOf(c: { species: Species; female: boolean; stage: number }): string {
  return `${c.female ? 'Female' : 'Male'} ${SPECIES_NAMES[c.species]}, ${STAGES[c.stage]}`
}

const MOVING: Record<string, string> = {
  stay: 'Staying in place',
  forward: 'Moving forward',
  left: 'Moving left',
  right: 'Moving right',
  back: 'Moving back',
  sleep: 'Asleep',
}

// The engine reports what a creature chose, not whether it worked, so these say "trying".
const HANDLING: Record<string, string> = {
  'pick up': 'trying to pick something up',
  drop: 'putting something down',
  eat: 'trying to eat',
  drink: 'trying to drink',
  hit: 'hitting',
  join: 'trying to join two things',
  give: 'trying to give something',
  mate: 'trying to mate',
  rub: 'rubbing two things together',
}

type Acting = Pick<Creature, 'move' | 'hand' | 'sound'>
type ActionNames = Pick<Layout, 'moves' | 'hands' | 'sounds'>

export function doing({ move, hand, sound }: Acting, names: ActionNames): string {
  const parts = [MOVING[names.moves[move]] ?? 'Doing something unknown']
  const handling = HANDLING[names.hands[hand]]
  if (handling) parts.push(handling)
  if (sound > 0) parts.push(`making ${names.sounds[sound]}`)
  return parts.length < 3 ? parts.join(', ') : `${parts[0]}, ${parts[1]} and ${parts[2]}`
}

export type Shape = Partial<Pick<Thing,
  'mass' | 'length' | 'hardness' | 'brittleness' | 'sharpness' | 'flexibility' | 'wetness' | 'wear'>>

/** At most four words, the most telling first: "long, sharp, light". Limits follow lab/discoveries.py. */
export function thingWords(thing: Shape): string {
  const { mass = 1, length = 0.3, hardness = 0.5, brittleness = 0, sharpness = 0, flexibility = 0 } = thing
  const words = [
    length >= 1 ? 'long' : length < 0.2 ? 'short' : '',
    sharpness >= 0.6 ? 'sharp' : sharpness >= 0.4 ? 'slightly sharp' : '',
    mass >= 5 ? 'heavy' : mass < 0.5 ? 'light' : '',
    flexibility >= 0.5 ? 'bendy' : '',
    hardness >= 0.6 ? 'hard' : hardness < 0.25 ? 'soft' : '',
    brittleness >= 0.7 ? 'brittle' : '',
    (thing.wetness ?? 0) >= 0.6 ? 'wet' : '',
    (thing.wear ?? 0) >= 0.7 ? 'worn out' : '',
  ].filter(Boolean)
  return words.length > 0 ? words.slice(0, 4).join(', ') : 'middling in size, weight and edge'
}

/** What it is made of, largest share first: "wood and stone". */
export function madeOf(origin: number[], names: string[]): string {
  const parts = origin
    .map((share, i) => ({ share, name: names[i] ?? 'something unknown' }))
    .filter(({ share }) => share >= 0.1)
    .sort((a, b) => b.share - a.share)
    .map(({ name }) => name)
  if (parts.length === 0) return 'unknown material'
  return parts.length === 1 ? parts[0] : `${parts.slice(0, -1).join(', ')} and ${parts[parts.length - 1]}`
}

/** The number the map uses to draw what is held: the largest share, or 255 for empty hands. */
export function lookOf(origin: number[] | undefined): number {
  return origin && origin.length > 0 ? origin.indexOf(Math.max(...origin)) : 255
}

export const massWords = (kg: number) => (kg < 1 ? `${Math.round(kg * 1000)} g` : `${kg.toFixed(1)} kg`)
export const lengthWords = (m: number) => (m < 1 ? `${Math.round(m * 100)} cm` : `${m.toFixed(1)} m`)

const RUN_KINDS: Record<RunInfo['kind'], string> = {
  demo: 'Practice world',
  ancestors: 'Ancestors',
  real: 'Real world',
  lab: 'Lab test',
}

export function runName(run: Pick<RunInfo, 'kind' | 'created'>): string {
  const when = new Date(run.created)
  if (Number.isNaN(when.getTime())) return RUN_KINDS[run.kind]
  return `${RUN_KINDS[run.kind]}, ${when.toLocaleDateString('en', { day: 'numeric', month: 'short' })}`
}
