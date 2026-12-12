// Where everything in the brain view stands. Pure sums: the canvas, the labels and the pointer all
// read the same places, so they cannot disagree.
import type { Layout } from '../net/types'
import { capital } from '../ui/words'
import type { Node } from './links'
import { DIRECTIONS, RINGS, sightIndex, sightOf, type Sight } from './order'

export interface Point { x: number; y: number }
export interface Label extends Point { key: string; text: string; heading: boolean }
export interface Rosette extends Point { radii: [hole: number, near: number, far: number]; sight: Sight }

export interface Scene {
  width: number
  height: number
  detailed: boolean
  rosette: Rosette | null
  senses: Point[]           // by sense number. All channels of one direction share a point
  neurons: Point[]          // by neuron number
  actions: Point[]          // by output number, where connections arrive
  bars: { x: number; width: number }
  neuronSize: number
  cellSize: number
  labels: Label[]
}

const WIDE = 1000
const PITCH = 10            // from one small sense cell to the next

export function makeScene(layout: Layout, order: number[], width: number): Scene {
  const detailed = width >= WIDE
  const left = placeSenses(layout, detailed)
  const right = placeActions(layout, detailed, width)
  const height = Math.max(left.height, right.height)
  const from = left.width + (detailed ? 64 : 20)
  const to = right.left - (detailed ? 64 : 20)

  const columns = order.length > 32 ? 4 : 2
  const rows = Math.ceil(order.length / columns)
  const neurons: Point[] = []
  order.forEach((neuron, place) => {
    const column = place % columns
    // Odd rows move half a step aside, so connections do not hide behind a neighbour.
    const shift = Math.floor(place / columns) % 2 === 0 ? 0 : 0.5
    neurons[neuron] = {
      x: from + ((column + shift) / (columns - 0.5)) * (to - from),
      y: ((Math.floor(place / columns) + 0.5) / rows) * height,
    }
  })

  return {
    width, height, detailed, neurons,
    rosette: left.rosette, senses: left.senses, actions: right.actions, bars: right.bars,
    neuronSize: detailed ? 9 : 5.5, cellSize: detailed ? 10 : 8,
    labels: [...left.labels, ...right.labels],
  }
}

function placeSenses(layout: Layout, detailed: boolean) {
  const senses: Point[] = []
  const labels: Label[] = []
  const columnWidth = detailed ? 144 : 112
  const sight = sightOf(layout)
  const far = detailed ? 104 : 54
  const rosette: Rosette | null = sight && {
    x: detailed ? columnWidth - 16 : columnWidth / 2, y: far + 24, radii: [far * 0.2, far * 0.58, far], sight,
  }
  if (rosette) {
    labels.push({ key: 'sight', text: 'Sight', x: 0, y: 8, heading: true })
    for (let i = 0; i < rosette.sight.length; i++) senses[rosette.sight.start + i] = sectorCentre(rosette, i)
  }

  const below = rosette ? rosette.y + far + 12 : 0
  const bottoms = detailed ? [below, below, 0] : [below]
  for (const [name, start, length] of layout.groups) {
    if (name === 'sight') continue
    const column = bottoms.indexOf(Math.min(...bottoms))
    const x = column * columnWidth
    const y = bottoms[column]
    labels.push({ key: name, text: capital(name), x, y: y + 8, heading: true })
    const across = detailed ? 1 : 11
    const step = detailed ? 18 : PITCH + 2
    for (let i = 0; i < length; i++) {
      const point = { x: x + 5 + (i % across) * PITCH, y: y + 26 + Math.floor(i / across) * step }
      senses[start + i] = point
      if (detailed) {
        labels.push({ key: `sense ${start + i}`, text: shortSense(layout.senses[start + i]), x: x + 18, y: point.y, heading: false })
      }
    }
    bottoms[column] = y + 26 + Math.ceil(length / across) * step + (detailed ? 8 : 4)
  }
  return { senses, labels, rosette, width: bottoms.length * columnWidth, height: Math.max(...bottoms) }
}

function sectorCentre({ x, y, radii, sight }: Rosette, offset: number): Point {
  const slot = Math.floor(offset / sight.channels.length)
  const ring = slot % RINGS
  const angle = sectorAngle(Math.floor(slot / RINGS))
  const away = (radii[ring] + radii[ring + 1]) / 2
  return { x: x + Math.cos(angle) * away, y: y + Math.sin(angle) * away }
}

/** Ahead points up, then clockwise. */
export const sectorAngle = (direction: number) => (direction / DIRECTIONS) * 2 * Math.PI - Math.PI / 2

function placeActions(layout: Layout, detailed: boolean, width: number) {
  const left = width - (detailed ? 228 : 108)
  const row = detailed ? 24 : 18
  const actions: Point[] = []
  const labels: Label[] = []
  let y = 8
  let output = 0
  for (const [heading, names] of [['Move', layout.moves], ['Hands', layout.hands], ['Sound', layout.sounds]] as const) {
    labels.push({ key: heading, text: heading, x: left, y, heading: true })
    y += row
    for (const name of names) {
      labels.push({ key: `${heading} ${name}`, text: name, x: left, y, heading: false })
      actions[output++] = { x: left - 12, y }
      y += row
    }
    y += 8
  }
  labels.push({ key: 'future', text: 'Expected future', x: left, y, heading: true })
  y += row
  actions[output] = { x: left - 12, y }
  return {
    actions, labels, left, height: y + row / 2,
    bars: detailed ? { x: width - 124, width: 80 } : { x: width - 44, width: 44 },
  }
}

/** The name without its group, which is written above it. */
export const shortSense = (name: string) => name.replace(/^(held|underfoot|nearest|second): |^(hears|smells) /, '')

/** What lies under the pointer, if anything does. In the rosette `channelAt` picks the kind of sight. */
export function nodeAt(scene: Scene, x: number, y: number, channelAt: (direction: number, ring: number) => number): Node | null {
  const near = (points: Point[], reach: number) =>
    points.findIndex((p) => Math.abs(p.x - x) <= reach && Math.abs(p.y - y) <= reach)
  const neuron = near(scene.neurons, scene.neuronSize + 4)
  if (neuron >= 0) return { kind: 'neuron', index: neuron }
  const action = scene.actions.findIndex((p) => x >= p.x - 4 && Math.abs(p.y - y) <= 9)
  if (action >= 0) return { kind: 'action', index: action }
  const { rosette } = scene
  const away = rosette ? Math.hypot(x - rosette.x, y - rosette.y) : Infinity
  if (rosette && away <= rosette.radii[2]) {
    if (away < rosette.radii[0]) return null
    const ring = away < rosette.radii[1] ? 0 : 1
    const turn = Math.atan2(y - rosette.y, x - rosette.x) + Math.PI / 2 + Math.PI / DIRECTIONS
    const direction = Math.floor(((turn / (2 * Math.PI)) * DIRECTIONS + DIRECTIONS) % DIRECTIONS)
    return { kind: 'sense', index: sightIndex(rosette.sight, direction, ring, channelAt(direction, ring)) }
  }
  const sense = near(scene.senses, PITCH / 2)
  return sense >= 0 ? { kind: 'sense', index: sense } : null
}
