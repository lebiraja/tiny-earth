// Scripted animals and people for the demo. They follow simple rules, they do not think.
import type { Creature, CreatureDetail, GroundObject, Species, Thing } from '../types'
import { SIZE, clamp, random, smooth } from './land'
import type { DemoLand, Random } from './land'
import { STEPS_PER_YEAR, momentAt } from './weather'

const STEPS: [row: number, col: number][] = [[-1, 0], [-1, 1], [0, 1], [1, 1], [1, 0], [1, -1], [0, -1], [-1, -1]]
const COUNTS = [60, 8, 12]
const ADULT_YEARS = [1, 1.5, 15]
const OLD_YEARS = [9, 10, 45]
// Positions in layout.MOVES and layout.HANDS.
const STAY = 0, FORWARD = 1, SLEEP = 5
const NOTHING = 0, EAT = 3, DRINK = 4, HIT = 5
const WET = 0.12

interface Body extends Creature {
  mother: number
  father: number
  goal: [row: number, col: number]
  busy: number          // steps left of standing still
  thirst: number        // 0..1 at which this one walks to water
}

export interface DemoLife {
  bodies: Body[]
  objects: GroundObject[]
  step: (step: number) => void
  detail: (id: number, step: number) => CreatureDetail | null
}

export function makeLife(land: DemoLand, seed: number): DemoLife {
  const next = random(seed + 99)
  const bodies: Body[] = []
  const herds = [dryPlace(land, next), dryPlace(land, next), dryPlace(land, next), dryPlace(land, next)]
  const camp = nearest(land, land.lake, (i) => land.water[i] < 0.02 && land.height[i] > 1)

  COUNTS.forEach((count, species) => {
    for (let n = 0; n < count; n++) {
      const home = species === 0 ? herds[n % herds.length] : species === 2 ? camp : dryPlace(land, next)
      bodies.push(makeBody(species as Species, n, bodies.length, scatter(land, home, species === 2 ? 5 : 8, next), next))
    }
  })
  const objects = makeObjects(land, camp, next)

  const step = (now: number) => {
    const { sunHeight } = momentAt(now)
    for (const body of bodies) act(body, sunHeight)
    if (now % 120 === 0) herds.forEach((_, h) => { herds[h] = dryPlace(land, next) })
  }

  const act = (body: Body, sunHeight: number) => {
    body.water = clamp(body.water - 0.0022)
    body.energy = clamp(body.energy - 0.0011)
    body.warmth = 37 + (sunHeight - 0.3) * 0.5
    body.sound = next() < 0.012 ? 1 + Math.floor(next() * 4) : body.sound > 0 && next() < 0.7 ? body.sound : 0
    const asleep = body.species === 1 ? sunHeight > 0.45 : sunHeight < -0.12
    body.tired = clamp(body.tired + (asleep ? -0.012 : 0.004))
    body.move = STAY
    body.hand = NOTHING
    if (asleep && body.water > 0.2) {
      body.move = SLEEP
      body.sound = 0
      return
    }
    const here = body.row * SIZE + body.col
    if (body.goal === land.lake && besideWater(land, body.row, body.col)) {
      body.hand = DRINK
      body.water = clamp(body.water + 0.09)
      if (body.water > 0.95) body.goal = newGoal(body)
      return
    }
    if (body.busy > 0) {
      body.busy--
      body.hand = chooseWork(body)
      if (body.hand === EAT) body.energy = clamp(body.energy + 0.006 * (0.4 + land.grass[here]))
      return
    }
    if (body.water < body.thirst) body.goal = land.lake
    walk(body)
  }

  const chooseWork = (body: Body): number => {
    if (body.species !== 2) return EAT
    if (body.heldLook !== 255 && body.id % 3 === 0) return HIT
    return body.id % 2 === 0 ? EAT : NOTHING
  }

  const walk = (body: Body) => {
    const away = Math.hypot(body.goal[0] - body.row, body.goal[1] - body.col)
    if (away < 2.5 || next() < 0.004) {
      body.busy = 8 + Math.floor(next() * (body.species === 1 ? 12 : 40))
      body.goal = newGoal(body)
      return
    }
    const wish = Math.atan2(body.goal[1] - body.col, -(body.goal[0] - body.row)) / (Math.PI / 4)
    const straight = (Math.round(wish + (next() - 0.5) * 0.9) + 8) % 8
    for (const turn of [0, 1, -1, 2, -2, 3, -3]) {
      const heading = (straight + turn + 8) % 8
      const row = body.row + STEPS[heading][0]
      const col = body.col + STEPS[heading][1]
      if (!dry(land, row, col)) continue
      body.row = row
      body.col = col
      body.heading = heading
      body.move = FORWARD
      return
    }
  }

  const newGoal = (body: Body): [number, number] => {
    if (body.species === 0) return scatter(land, herds[body.id % herds.length], 9, next)
    if (body.species === 2) return scatter(land, camp, next() < 0.75 ? 8 : 26, next)
    const prey = bodies[Math.floor(next() * COUNTS[0])]
    return [prey.row, prey.col]
  }

  const detail = (id: number, now: number): CreatureDetail | null => {
    const body = bodies.find((b) => b.id === id)
    return body ? describe(body, bodies, objects, now) : null
  }

  return { bodies, objects, step, detail }
}

function makeBody(species: Species, n: number, index: number, at: [number, number], next: Random): Body {
  // The first third are founders, old enough to be the parents of the rest.
  const child = n >= COUNTS[species] / 3
  const fertile = OLD_YEARS[species] - ADULT_YEARS[species]
  const ageYears = child ? next() * fertile * 0.7 : ADULT_YEARS[species] + fertile * (0.7 + next() * 0.45)
  const share = ageYears / ADULT_YEARS[species]
  const stage = share < 0.15 ? 0 : share < 1 ? 1 : ageYears < OLD_YEARS[species] ? 2 : 3
  const female = n % 2 === 1
  const holds = species === 2 && stage > 1 && n % 3 !== 2
  const firstOfSpecies = index - n
  const family = Math.floor(next() * Math.floor(COUNTS[species] / 6)) * 2
  return {
    id: 1000 + index, row: at[0], col: at[1], species, female, stage,
    heading: Math.floor(next() * 8), move: STAY, hand: NOTHING, sound: 0,
    flags: (female && stage === 2 && n % 5 === 1 ? 1 : 0) | (n % 17 === 9 ? 2 : 0) | (n % 13 === 6 ? 4 : 0) | (holds ? 8 : 0),
    energy: 0.4 + next() * 0.5, water: 0.5 + next() * 0.45, warmth: 37, tired: next() * 0.4,
    bodySize: [0.45, 0.6, 0.6][species] * clamp(0.35 + 0.65 * share),
    heldLook: holds ? [1, 0, 3, 2][n % 4] : 255,
    heldId: holds ? 5000 + n : null,
    generation: child ? 2 : 1,
    ageYears,
    mother: child ? 1000 + firstOfSpecies + family + 1 : -1,
    father: child ? 1000 + firstOfSpecies + family : -1,
    goal: at, busy: Math.floor(next() * 30), thirst: 0.25 + next() * 0.2,
  }
}

function describe(body: Body, bodies: Body[], objects: GroundObject[], now: number): CreatureDetail {
  const own = random(body.id)
  const { sunHeight } = momentAt(now)
  const offspring = bodies.filter((b) => b.mother === body.id || b.father === body.id)
  const injury = body.flags & 4 ? 0.34 : 0.02
  const illness = body.flags & 2 ? 0.41 : 0
  return {
    type: 'creature', id: body.id, species: body.species, female: body.female, ageYears: body.ageYears,
    stage: body.stage, generation: body.generation, mother: body.mother, father: body.father,
    children: offspring.map((b) => b.id), alive: true,
    needs: [1 - body.energy, 1 - body.water, smooth(0.3, -0.6, sunHeight) * 0.4, injury, body.tired,
      0.3 + 0.2 * Math.sin(now / 90 + body.id), offspring.length > 0 ? 0.12 : 0.45],
    energy: body.energy, water: body.water, warmth: body.warmth, tired: body.tired,
    injury, illness, pregnant: body.flags & 1 ? 0.45 : 0, milk: body.female && offspring.length > 0 ? 1.8 : 0,
    move: body.move, hand: body.hand, sound: body.sound,
    held: body.heldId === null ? null : makeThing(body, objects),
    traits: Array.from({ length: 18 }, () => 0.15 + own() * 0.7),
    learnedShare: clamp(0.04 + body.ageYears / 160), surprise: 0.25 * Math.sin(now / 23 + body.id),
  }
}

function makeThing(body: Body, objects: GroundObject[]): Thing {
  const own = random(body.id + 1)
  const worked = body.id % 3 === 0
  return {
    id: body.heldId ?? -1, maker: worked ? body.id : -1,
    parents: worked ? [objects[0].id, objects[1].id] : [-1, -1], depth: worked ? 2 : 0,
    bornStep: 3 * STEPS_PER_YEAR - 400, mass: 0.4 + own(), length: 0.2 + own() * 1.2,
    hardness: own(), brittleness: own(), sharpness: worked ? 0.7 : 0.1, flexibility: own() * 0.5,
    burnability: own(), wetness: 0.1, wear: own() * 0.4,
    origin: Array.from({ length: 6 }, (_, i) => (i === body.heldLook ? 0.85 : 0.03)),
  }
}

function makeObjects(land: DemoLand, camp: [number, number], next: Random): GroundObject[] {
  return Array.from({ length: 90 }, (_, n) => {
    const [row, col] = n < 40 ? scatter(land, camp, 9, next) : dryPlace(land, next)
    const look = n < 40 ? n % 6 : Math.floor(next() * 2.4)
    return {
      id: 6000 + n, row, col, look, depth: n < 40 ? Math.floor(next() * 3) : 0,
      sharpness: n % 4 === 0 ? 0.8 : next() * 0.3, length: look === 1 ? 0.8 + next() * 1.6 : 0.15 + next() * 0.5,
      mass: 0.2 + next() * 3,
    }
  })
}

const dry = (land: DemoLand, row: number, col: number) =>
  row > 1 && col > 1 && row < SIZE - 2 && col < SIZE - 2 && land.water[row * SIZE + col] < WET

function besideWater(land: DemoLand, row: number, col: number): boolean {
  return STEPS.some(([r, c]) => land.water[(row + r) * SIZE + col + c] >= WET)
}

function dryPlace(land: DemoLand, next: Random): [number, number] {
  for (let tries = 0; tries < 400; tries++) {
    const row = 8 + Math.floor(next() * (SIZE - 16))
    const col = 8 + Math.floor(next() * (SIZE - 16))
    const i = row * SIZE + col
    if (dry(land, row, col) && land.grass[i] > 0.25 && land.height[i] < 14) return [row, col]
  }
  return nearest(land, land.lake, (i) => land.water[i] < WET)
}

function scatter(land: DemoLand, around: [number, number], reach: number, next: Random): [number, number] {
  for (let tries = 0; tries < 40; tries++) {
    const row = Math.round(around[0] + (next() - 0.5) * 2 * reach)
    const col = Math.round(around[1] + (next() - 0.5) * 2 * reach)
    if (dry(land, row, col)) return [row, col]
  }
  return around
}

function nearest(land: DemoLand, from: [number, number], wanted: (i: number) => boolean): [number, number] {
  let best: [number, number] = from
  let least = Infinity
  for (let i = 0; i < land.water.length; i++) {
    const row = Math.floor(i / SIZE)
    const col = i % SIZE
    const away = Math.hypot(row - from[0], col - from[1])
    if (away < least && wanted(i)) {
      least = away
      best = [row, col]
    }
  }
  return best
}
