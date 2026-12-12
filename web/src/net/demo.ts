// ?demo=1: an invented world, so the whole page can be seen without the engine. Nothing here is a result.
// It feeds the store the same frames the server would, and obeys the same five commands.
import { useStore } from '../store'
import type { EventQuery, Health, Moment } from './api'
import { addEvent, store } from './connect'
import { makeBrain } from './demo/brain'
import type { DemoBrain } from './demo/brain'
import { SIZE, makeLand } from './demo/land'
import type { DemoLand } from './demo/land'
import { LAYOUT } from './demo/layout'
import { makeLife } from './demo/life'
import type { DemoLife } from './demo/life'
import * as records from './demo/records'
import { Sky, momentAt } from './demo/weather'
import type {
  Command, Creature, Discovery, GateResult, History, LandFrame, Layout, Relative, RunInfo, WorldEvent, WorldSummary,
} from './types'

export const demoLayout = (): Layout => LAYOUT
export const demoHealth = (): Health =>
  ({ ok: true, device: 'made-up data', run: 'demo-island', step: records.START_STEP })
export const demoRuns = (): RunInfo[] => records.runs()
export const demoHistory = (): History => records.history()
export const demoMoments = (): Moment[] => records.moments()
export const demoFamily = (species: string): Relative[] => records.family(
  species, (watched?.life.bodies ?? []).filter((b) => LAYOUT.species[b.species] === species),
)
export const demoDiscoveries = (): Discovery[] => records.discoveries()
export const demoWorlds = (): WorldSummary[] => records.worlds(4)
export const demoLab = (): GateResult[] => records.lab()

export function demoEvents({ after = 0, limit = 200, kinds = [], newest = false }: EventQuery): WorldEvent[] {
  const found = records.pastEvents(0).filter((e) => e.n > after && (kinds.length === 0 || kinds.includes(e.kind)))
  return newest ? found.slice(-limit).reverse() : found.slice(0, limit)
}

const TICK_MS = 50
const STEPS_PER_TICK = { 20: 1, 100: 5, 0: 24 }     // at 4 steps/s one step takes five ticks
const SLOW_TICKS = 5

interface Scene { world: number; step: number; land: DemoLand; life: DemoLife; sky: Sky }

// The scene on screen, so the family page names the same creatures the map shows.
let watched: Scene | null = null

function makeScene(world: number, step: number, run: string): Scene {
  const seed = 2026 + world * 101 + (run === 'demo-island' ? 0 : 5000)
  const land = makeLand(seed)
  return { world, step, land, life: makeLife(land, seed + (step % 9973)), sky: new Sky(land, seed) }
}

function landFrame({ height }: DemoLand, step: number): LandFrame {
  const min = height.reduce((a, b) => Math.min(a, b))
  const max = height.reduce((a, b) => Math.max(a, b))
  const scale = 65535 / (max - min)
  return { size: SIZE, step, min, max, height: Uint16Array.from(height, (h) => Math.round((h - min) * scale)) }
}

export function startDemo(): () => void {
  let run = 'demo-island'
  let live = makeScene(0, records.START_STEP, run)
  let shown = live                   // `live`, or a copy of an older moment
  let speed: 0 | 4 | 20 | 100 = 4
  let paused = false
  let brain: DemoBrain | null = null
  let eventCount = records.PAST_EVENTS
  let tick = 0

  const find = (id: number | null): Creature | undefined => shown.life.bodies.find((b) => b.id === id)

  const sendCreatures = () => {
    const { step, life } = shown
    store({ kind: 'creatures', creatures: { step, at: performance.now(), list: life.bodies.map((b) => ({ ...b })) } })
    const chosen = brain && find(brain.weights.id)
    if (brain && chosen) {
      store({ kind: 'brain', brain: brain.think(chosen, step, Math.max(0, momentAt(step).sunHeight)) })
    }
  }

  const sendStatus = () => {
    const { step, world, life } = shown
    const { season, day, year, clock, air, weather } = momentAt(step)
    const count = (species: number) => life.bodies.filter((b) => b.species === species).length
    useStore.getState().set({
      status: {
        type: 'status', run, kind: run === 'demo-island' ? 'demo' : 'ancestors', world, worlds: 4, step, size: SIZE,
        speed, paused, copy: shown !== live, sampled: false,
        stepsPerSecond: paused ? 0 : speed === 0 ? 480 : speed, device: 'made-up data',
        message: 'This world is made up. No engine is running.',
        population: [count(0), count(1), count(2)], season, day, year, clock, air, weather,
      },
    })
  }

  const sendDetail = () => {
    const { selected, set } = useStore.getState()
    if (selected !== null) set({ detail: shown.life.detail(selected, shown.step) })
  }

  const sendFields = () => store({ kind: 'fields', fields: shown.sky.fields(shown.step) })

  const sendAll = () => {
    store({ kind: 'land', land: landFrame(shown.land, shown.step) })
    store({ kind: 'objects', objects: shown.life.objects })
    sendFields()
    sendStatus()
    sendCreatures()
    sendDetail()
  }

  const choose = (id: number | null) => {
    const creature = find(id)
    brain = creature ? makeBrain(creature) : null
    if (!brain) return
    store({ kind: 'weights', weights: brain.weights })
    useStore.getState().set({ neurons: brain.links })
    sendDetail()
  }

  const enter = (scene: Scene) => {
    shown = scene
    watched = scene
    brain = null
    useStore.getState().set({ previous: null, events: records.pastEvents(scene.world).slice(-100) })
    useStore.getState().select(null)
    sendAll()
  }

  const send = (command: Command) => {
    switch (command.cmd) {
      case 'watch':
        run = command.run
        live = makeScene(command.world, records.START_STEP, run)
        return enter(live)
      case 'moment':
        return enter(command.step === null ? live : makeScene(live.world, command.step, run))
      case 'select':
        return choose(command.id)
      case 'speed':
        speed = command.value
        return sendStatus()
      case 'pause':
        paused = command.value
        return sendStatus()
    }
  }

  const stepsNow = () => {
    if (paused) return 0
    return speed === 4 ? (tick % SLOW_TICKS === 0 ? 1 : 0) : STEPS_PER_TICK[speed]
  }

  const onTick = () => {
    tick++
    const steps = stepsNow()
    for (let i = 0; i < steps; i++) shown.life.step(++shown.step)
    if (steps > 0) sendCreatures()
    if (tick % 10 !== 0) return
    sendStatus()
    sendDetail()
    if (paused) return
    sendFields()
    if (tick % 80 === 0) addEvent(records.makeEvent(++eventCount, shown.step, shown.world))
  }

  useStore.getState().set({ connection: 'demo', layout: LAYOUT, send })
  enter(shown)
  const timer = setInterval(onTick, TICK_MS)

  return () => {
    clearInterval(timer)
    watched = null
    if (useStore.getState().send === send) useStore.getState().set({ send: () => {} })
  }
}
