// The wire format of docs/API.md. Both sides must change together.

export type Species = 0 | 1 | 2

export interface Layout {
  senses: string[]
  groups: [name: string, start: number, length: number][]
  outputs: string[]
  moves: string[]
  hands: string[]
  sounds: string[]
  drives: string[]
  traits: string[]
  origins: string[]
  causes: string[]
  species: string[]
  hidden: number[]
  stepsPerDay: number
  daysPerYear: number
  adultYears: number[]
}

export type Weather = 'clear' | 'cloud' | 'rain' | 'snow' | 'storm' | 'drought' | 'cold snap'
export type Season = 'spring' | 'summer' | 'autumn' | 'winter'

export interface Status {
  type: 'status'
  run: string
  kind: RunKind
  world: number
  worlds: number
  step: number
  size: number
  speed: number
  paused: boolean
  copy: boolean
  sampled: boolean
  stepsPerSecond: number
  device: string
  message: string | null
  population: [number, number, number]
  season: Season
  day: number
  year: number
  clock: number
  air: number
  weather: Weather
}

export interface Thing {
  id: number
  maker: number
  parents: [number, number]
  depth: number
  bornStep: number
  mass: number
  length: number
  hardness: number
  brittleness: number
  sharpness: number
  flexibility: number
  burnability: number
  wetness: number
  wear: number
  origin: number[]
}

export interface CreatureDetail {
  type: 'creature'
  id: number
  species: Species
  female: boolean
  ageYears: number
  stage: 0 | 1 | 2 | 3
  generation: number
  mother: number
  father: number
  children: number[]
  alive: boolean
  needs: number[]
  energy: number
  water: number
  warmth: number
  tired: number
  injury: number
  illness: number
  pregnant: number
  milk: number
  move: number
  hand: number
  sound: number
  held: Thing | null
  traits: number[]
  learnedShare: number
  surprise: number
}

export interface NeuronLink { kind: 'sense' | 'action'; index: number; r: number }
export interface NeuronLinks { type: 'neurons'; id: number; samples: number; links: NeuronLink[][] }

export type EventKind = 'birth' | 'death' | 'attack' | 'made' | 'first' | 'weather' | 'fire'
export interface WorldEvent {
  type?: 'event'
  n: number
  step: number
  world: number
  kind: EventKind
  id: number
  other: number
  row: number
  col: number
  text: string
  data: Record<string, unknown>
}

export type RunKind = 'demo' | 'ancestors' | 'real' | 'lab'
export interface RunInfo {
  id: string
  kind: RunKind
  created: string
  step: number
  worlds: number
  size: number
  status: string
  species: string[]
  note: string
}

export interface History {
  step: number[]
  grazer: number[]
  predator: number[]
  human: number[]
  air: number[]
  rain: number[]
  fires: number[]
}

export interface Relative {
  id: number
  mother: number
  father: number
  generation: number
  female: boolean
  bornStep: number
  diedStep: number | null
  cause: string | null
  brain: [number, number, number]
}

export interface Discovery {
  id: number
  firstStep: number
  maker: number
  makerSpecies: Species
  label: string
  props: Record<string, number>
  origin: number[]
  depth: number
  made: number
  users: number
  uses: number
  meanGain: number
  outlivedMaker: boolean
}

export interface WorldSummary {
  world: number
  alive: [number, number, number]
  generation: number
  lastStep: number
  extinctStep: number | null
  curve: number[]
}

export interface GateResult {
  gate: number
  title: string
  question: string
  measure: string
  passMark: string
  result: number | null
  control: number | null
  interval: [number, number] | null
  seeds: number
  passed: boolean | null
  ranAt: string | null
  note: string
}

// ---- binary frames, decoded ----
export interface LandFrame { size: number; step: number; min: number; max: number; height: Uint16Array }

export const LAYERS = ['water', 'grass', 'bush', 'fruit', 'tree', 'litter', 'snow', 'fire', 'ash', 'cloud', 'rain', 'soil', 'air'] as const
export type Layer = (typeof LAYERS)[number]
export interface FieldsFrame {
  size: number
  step: number
  sunHeight: number
  sunDirection: number
  wind: [row: number, col: number]
  layers: Record<Layer, Uint8Array>
}

export interface Creature {
  id: number
  row: number
  col: number
  species: Species
  female: boolean
  heading: number
  move: number
  hand: number
  sound: number
  stage: 0 | 1 | 2 | 3
  flags: number
  energy: number      // 0..1, as the next three
  water: number
  warmth: number      // degrees C
  tired: number
  bodySize: number
  heldLook: number    // 255 = nothing
  generation: number
  heldId: number | null
  ageYears: number
}
export interface CreaturesFrame { step: number; at: number; list: Creature[] }  // at = performance.now()

export interface GroundObject {
  id: number; row: number; col: number; look: number; depth: number; sharpness: number; length: number; mass: number
}

export interface BrainFrame { id: number; step: number; inputs: Float32Array; hidden: Float32Array; outputs: Float32Array }
export interface WeightsFrame {
  id: number
  inputs: number
  hidden: number
  outputs: number
  bornSenses: Float32Array
  bornRecurrent: Float32Array
  bornActions: Float32Array
  learnedRecurrent: Float32Array
  learnedActions: Float32Array
}

export type Command =
  | { cmd: 'watch'; run: string; world: number }
  | { cmd: 'moment'; step: number | null }
  | { cmd: 'select'; id: number | null }
  | { cmd: 'speed'; value: 0 | 4 | 20 | 100 }
  | { cmd: 'pause'; value: boolean }
