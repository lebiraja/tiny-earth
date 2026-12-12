// Made-up history, families, finds and worlds for the pages of the demo. Lab gates are listed as not run.
import type {
  Discovery, EventKind, GateResult, History, Relative, RunInfo, WorldEvent, WorldSummary,
} from '../types'
import { clamp, random, smooth } from './land'
import { STEPS_PER_DAY, STEPS_PER_YEAR, momentAt } from './weather'

export const START_STEP = 3 * STEPS_PER_YEAR + 4 * STEPS_PER_DAY + 92

export function runs(): RunInfo[] {
  return [
    {
      id: 'demo-island', kind: 'demo', created: '2026-12-12T08:00:00Z', step: START_STEP, worlds: 4, size: 128,
      status: 'made up', species: ['grazer', 'predator', 'human'], note: 'Invented data to show the page',
    },
    {
      id: 'demo-ancestors', kind: 'ancestors', created: '2026-12-11T21:00:00Z', step: START_STEP, worlds: 8, size: 128,
      status: 'made up', species: ['grazer', 'predator', 'human'], note: 'Invented data to show the page',
    },
  ]
}

export function history(): History {
  const points = 400
  const result: History = { step: [], grazer: [], predator: [], human: [], air: [], rain: [], fires: [] }
  for (let i = 0; i < points; i++) {
    const step = Math.round((START_STEP * i) / (points - 1))
    const t = step / STEPS_PER_YEAR
    const { air, rain } = momentAt(step)
    result.step.push(step)
    result.grazer.push(Math.round(44 + 18 * Math.sin(t * 2.6) + 6 * Math.sin(t * 9)))
    result.predator.push(Math.round(7 + 3 * Math.sin(t * 2.6 - 1.2)))
    result.human.push(Math.round(4 + 8 * smooth(0.6, 3.1, t) + Math.sin(t * 5)))
    result.air.push(air)
    result.rain.push(rain)
    result.fires.push(t % 1 > 0.43 && t % 1 < 0.52 ? Math.round(30 * Math.sin(((t % 1) - 0.43) * 35)) : 0)
  }
  return result
}

const CAUSES = ['starved', 'thirst', 'cold', 'injury', 'illness', 'age']
const SPECIES = ['grazer', 'predator', 'human']

/** Event number n, the same every time it is asked for. */
export function makeEvent(n: number, step: number, world: number): WorldEvent {
  const own = random(n * 31 + 5)
  const species = own() < 0.75 ? 0 : own() < 0.4 ? 1 : 2
  const [first, count] = [[1000, 60], [1060, 8], [1068, 12]][species]
  const id = first + Math.floor(own() * count)
  const other = first + Math.floor(own() * count)
  const name = `${SPECIES[species]} ${id}`
  const cause = CAUSES[Math.floor(own() * CAUSES.length)]
  const stories: [EventKind, string, Record<string, unknown>][] = [
    ['birth', `${name} was born to ${other}`, { species, mother: other }],
    ['birth', `${name} was born to ${other}`, { species, mother: other }],
    ['death', `${name} died: ${cause}`, { species, cause }],
    ['death', `${name} died: ${cause}`, { species, cause }],
    ['attack', `predator ${1060 + (n % 8)} hurt grazer ${1000 + (n % 60)}`, {}],
    ['made', `human ${1068 + (n % 12)} split a stone`, { depth: 1, object: 7000 + n }],
    ['first', 'First time a human held something sharp while eating', {}],
    ['weather', ['A storm came in', 'A dry spell began', 'A cold snap began'][n % 3], {}],
    ['fire', 'Lightning set a wood alight', {}],
  ]
  const [kind, text, data] = stories[Math.floor(own() * stories.length)]
  const about: Partial<Record<EventKind, [number, number]>> = {
    birth: [id, other], death: [id, -1], attack: [1000 + (n % 60), 1060 + (n % 8)],
    made: [1068 + (n % 12), -1], first: [1068 + (n % 12), -1],
  }
  const [who, whom] = about[kind] ?? [-1, -1]
  return {
    n, step, world, kind, text, data, id: who, other: whom,
    row: 40 + Math.floor(own() * 48), col: 40 + Math.floor(own() * 48),
  }
}

export const PAST_EVENTS = 160

export function pastEvents(world: number): WorldEvent[] {
  return Array.from({ length: PAST_EVENTS }, (_, i) =>
    makeEvent(i + 1, Math.round((START_STEP * (i + 1)) / (PAST_EVENTS + 1)), world))
}

export function moments(): { step: number; file: string }[] {
  return Array.from({ length: 38 }, (_, i) => {
    const step = (i + 1) * STEPS_PER_DAY
    return { step, file: `${step}.npz` }
  })
}

export interface Living { id: number; mother: number; father: number; generation: number; female: boolean; ageYears: number }

/** The living demo creatures of one species with their real ids, plus invented dead ones of both generations. */
export function family(species: string, living: Living[]): Relative[] {
  const own = random(SPECIES.indexOf(species) + 400)
  const brains = new Map<number, [number, number, number]>()
  const brainOf = (id: number, mother: number, father: number): [number, number, number] => {
    const parent = brains.get(own() < 0.5 ? mother : father)
    const made: [number, number, number] = parent
      ? [0, 1, 2].map((axis) => clamp(parent[axis] + (own() - 0.5) * 0.14)) as [number, number, number]
      : [0.2 + own() * 0.6, 0.2 + own() * 0.6, 0.2 + own() * 0.6]
    brains.set(id, made)
    return made
  }
  const bornAt = (ageYears: number) => Math.max(0, START_STEP - Math.round(ageYears * STEPS_PER_YEAR))
  const founders = living.filter((b) => b.generation === 1)
  const list: Relative[] = []
  const add = (b: Living, diedStep: number | null) => list.push({
    id: b.id, mother: b.mother, father: b.father, generation: b.generation, female: b.female,
    bornStep: bornAt(b.ageYears), diedStep, cause: diedStep === null ? null : CAUSES[Math.floor(own() * CAUSES.length)],
    brain: brainOf(b.id, b.mother, b.father),
  })
  founders.forEach((b) => add(b, null))
  founders.forEach((b, k) => {
    if (k % 2 === 1) return
    const ageYears = b.ageYears + own()
    add({ id: 9000 + b.id, mother: -1, father: -1, generation: 1, female: own() < 0.5, ageYears }, bornAt(ageYears / 2))
  })
  living.filter((b) => b.generation > 1).forEach((b) => add(b, null))
  founders.forEach((b, k) => {
    if (k % 2 === 1 || k + 1 >= founders.length) return
    const ageYears = own() * 2
    const child = { id: 8000 + b.id, mother: founders[k + 1].id, father: b.id, generation: 2, female: own() < 0.5, ageYears }
    add(child, bornAt(ageYears * 0.3))
  })
  return list
}

export function discoveries(): Discovery[] {
  const make = (
    id: number, label: string, origin: number[], props: Record<string, number>, rest: Partial<Discovery>,
  ): Discovery => ({
    id, label, origin, props, firstStep: 2100 * id, maker: 1067 + id, makerSpecies: 2, depth: 1, made: 6, users: 3,
    uses: 40, meanGain: 0.4, outlivedMaker: false, ...rest,
  })
  return [
    make(1, 'sharp stone piece', [1, 0, 0, 0, 0, 0],
      { mass: 0.5, length: 0.12, hardness: 0.9, brittleness: 0.7, sharpness: 0.82, flexibility: 0 },
      { made: 31, users: 7, uses: 212, meanGain: 0.8, outlivedMaker: true }),
    make(2, 'long branch', [0, 1, 0, 0, 0, 0],
      { mass: 1.4, length: 1.9, hardness: 0.4, brittleness: 0.3, sharpness: 0.1, flexibility: 0.4 },
      { made: 18, users: 5, uses: 96, depth: 0 }),
    make(3, 'stone tied to wood with fibre', [0.45, 0.45, 0.1, 0, 0, 0],
      { mass: 1.9, length: 1.1, hardness: 0.8, brittleness: 0.5, sharpness: 0.71, flexibility: 0.1 },
      { made: 3, users: 2, uses: 27, meanGain: 1.3, depth: 3 }),
    make(4, 'splintered bone', [0, 0, 0, 1, 0, 0],
      { mass: 0.3, length: 0.3, hardness: 0.6, brittleness: 0.6, sharpness: 0.55, flexibility: 0.1 }, {}),
  ]
}

export function worlds(count: number): WorldSummary[] {
  return Array.from({ length: count }, (_, world) => {
    const own = random(world + 70)
    const lost = world % 4 === 3
    const end = lost ? 0.55 + own() * 0.2 : 2
    const curve = Array.from({ length: 60 }, (_, i) => {
      const t = i / 59
      const level = 2 + t * (9 + own() * 3) + Math.sin(t * 9 + world) * 1.5
      return Math.max(0, Math.round(level * (1 - smooth(end - 0.2, end, t))))
    })
    const alive: [number, number, number] = [40 + Math.floor(own() * 30), 5 + Math.floor(own() * 6), curve[59]]
    return {
      world, alive: world === 0 ? [60, 8, 12] : alive, generation: lost ? 1 : 2 + (world % 3), lastStep: START_STEP,
      extinctStep: lost ? Math.round(START_STEP * end) : null, curve,
    }
  })
}

/** The planned tests. A demo has no results, so every gate stays "not run". */
export function lab(): GateResult[] {
  const gate = (n: number, title: string, question: string, measure: string, passMark: string): GateResult => ({
    gate: n, title, question, measure, passMark, result: null, control: null, interval: null, seeds: 0,
    passed: null, ranAt: null, note: 'Not run yet. The demo never shows results.',
  })
  return [
    gate(0, 'A steady world', 'Does the climate stay in balance?', 'drift of energy and water over 100 years',
      'books within 0.1%, at least 1,000 steps/s'),
    gate(1, 'Grazers evolve', 'Do evolved grazers live longer than random ones?', 'life span on unseen maps',
      'at least 2x random, population lasts 50 years without help'),
    gate(2, 'Hunters and hunted', 'Can both animals last together?', 'worlds where both live for 50 years',
      'at least 70% of worlds'),
    gate(3, 'Learning in life', 'Does learning help when food moves?', 'life span with learning on and off',
      'learners live longer'),
    gate(4, 'A family of humans', 'Can one couple found a people?', 'worlds with a third generation',
      'at least 25% of couple worlds, against a blank couple'),
    gate(5, 'Useful things', 'Are made objects used for what they can do?', 'use and life span of users',
      'more than when properties are shuffled'),
    gate(6, 'Passing it on', 'Do behaviours spread beyond the family?', 'spread after the first user has died',
      'more than with copying off'),
  ]
}
