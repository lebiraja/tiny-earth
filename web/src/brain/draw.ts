// Canvas drawing for the brain view. Connections change every two seconds, activity many times a
// second, so they live on two canvases and are drawn separately.
import type { BrainFrame } from '../net/types'
import type { Inks } from '../ui/canvas'
import type { Link } from './links'
import { RINGS, sightIndex } from './order'
import { sectorAngle, type Point, type Rosette, type Scene } from './scene'

/** -1 shows, for every direction, whichever kind of sight is strongest there. */
export type Channel = number

export function drawLinks(pen: CanvasRenderingContext2D, scene: Scene, links: Link[], inks: Inks, close: boolean) {
  const most = Math.max(1e-6, ...links.map((l) => Math.abs(l.weight)))
  for (const link of links) {
    const share = Math.abs(link.weight) / most
    const [a, b] = ends(scene, link)
    pen.strokeStyle = link.weight > 0 ? inks.for : inks.against
    // Colour is not the only sign: quieting connections are dashed.
    pen.setLineDash(link.weight > 0 ? [] : [4, 3])
    pen.globalAlpha = close ? 0.25 + 0.75 * share : 0.15 + 0.6 * share
    pen.lineWidth = 0.6 + 2.4 * share
    pen.beginPath()
    pen.moveTo(a.x, a.y)
    if (link.kind === 'between') {
      const lift = 24 + Math.abs(a.y - b.y) * 0.2
      pen.quadraticCurveTo((a.x + b.x) / 2 + lift, (a.y + b.y) / 2, b.x, b.y)
    } else {
      const bend = (b.x - a.x) / 2
      pen.bezierCurveTo(a.x + bend, a.y, b.x - bend, b.y, b.x, b.y)
    }
    pen.stroke()
  }
  pen.setLineDash([])
  pen.globalAlpha = 1
}

function ends(scene: Scene, { kind, from, to }: Link): [Point, Point] {
  if (kind === 'sense') return [scene.senses[from], scene.neurons[to]]
  if (kind === 'between') return [scene.neurons[from], scene.neurons[to]]
  return [scene.neurons[from], scene.actions[to]]
}

export interface Live {
  brain: BrainFrame | null
  chosen: number[]          // output numbers of what it chose, move, hand and sound
  channel: Channel
  focus: number | null      // a neuron
}

/** Positive values fill a cell, negative ones leave it as a ring: readable without colour too. */
function cell(pen: CanvasRenderingContext2D, inks: Inks, x: number, y: number, size: number, value: number) {
  const v = Math.max(-1, Math.min(1, value))
  pen.fillStyle = inks.sunk
  pen.fillRect(x - size / 2, y - size / 2, size, size)
  if (Math.abs(v) < 0.02) return
  const inner = size * (0.35 + 0.65 * Math.abs(v))
  if (v > 0) {
    pen.fillStyle = inks.for
    pen.fillRect(x - inner / 2, y - inner / 2, inner, inner)
  } else {
    pen.strokeStyle = inks.against
    pen.lineWidth = 1.5
    pen.strokeRect(x - inner / 2 + 0.75, y - inner / 2 + 0.75, inner - 1.5, inner - 1.5)
  }
}

export function drawLive(pen: CanvasRenderingContext2D, scene: Scene, live: Live, inks: Inks) {
  const { brain } = live
  if (scene.rosette) drawRosette(pen, scene.rosette, brain?.inputs ?? null, live.channel, inks)

  const skip = new Set<number>()
  if (scene.rosette) for (let i = 0; i < scene.rosette.sight.length; i++) skip.add(scene.rosette.sight.start + i)
  scene.senses.forEach((p, i) => {
    if (!skip.has(i)) cell(pen, inks, p.x, p.y, scene.cellSize, brain?.inputs[i] ?? 0)
  })

  scene.neurons.forEach((p, i) => {
    const v = Math.max(-1, Math.min(1, brain?.hidden[i] ?? 0))
    const r = scene.neuronSize
    pen.beginPath()
    pen.arc(p.x, p.y, r, 0, 2 * Math.PI)
    pen.fillStyle = inks.sheet
    pen.fill()
    pen.strokeStyle = i === live.focus ? inks.rust : inks.line
    pen.lineWidth = i === live.focus ? 2.5 : 1
    pen.stroke()
    if (Math.abs(v) < 0.02) return
    pen.beginPath()
    pen.arc(p.x, p.y, Math.max(1.5, (r - 1.5) * Math.abs(v)), 0, 2 * Math.PI)
    if (v > 0) {
      pen.fillStyle = inks.for
      pen.fill()
    } else {
      pen.strokeStyle = inks.against
      pen.lineWidth = 1.5
      pen.stroke()
    }
  })

  const { bars } = scene
  const future = scene.actions.length - 1
  scene.actions.forEach((p, i) => {
    const v = brain?.outputs[i] ?? 0
    const y = p.y - 3
    pen.fillStyle = inks.sunk
    pen.fillRect(bars.x, y, bars.width, 6)
    pen.fillStyle = i === future ? (v >= 0 ? inks.for : inks.against) : inks['ink-2']
    if (i === future) {
      // From the middle: right is better than now, left worse.
      const half = bars.width / 2
      const reach = Math.max(-1, Math.min(1, v)) * half
      pen.fillRect(bars.x + half + Math.min(0, reach), y, Math.abs(reach), 6)
      pen.fillStyle = inks.ink
      pen.fillRect(bars.x + half - 0.5, y - 2, 1, 10)
    } else {
      pen.fillRect(bars.x, y, bars.width * Math.max(0, Math.min(1, v)), 6)
    }
    if (live.chosen.includes(i)) {
      pen.fillStyle = inks.rust
      pen.beginPath()
      pen.moveTo(p.x + 2, p.y - 5)
      pen.lineTo(p.x + 8, p.y)
      pen.lineTo(p.x + 2, p.y + 5)
      pen.fill()
    }
  })
}

/** The strongest kind of sight in one direction and ring, by size of signal. */
export function strongestChannel(rosette: Rosette, inputs: Float32Array | null, direction: number, ring: number): number {
  let best = 0
  for (let c = 1; c < rosette.sight.channels.length; c++) {
    const value = (i: number) => Math.abs(inputs?.[sightIndex(rosette.sight, direction, ring, i)] ?? 0)
    if (value(c) > value(best)) best = c
  }
  return best
}

function drawRosette(pen: CanvasRenderingContext2D, rosette: Rosette, inputs: Float32Array | null, channel: Channel, inks: Inks) {
  const { x, y, radii } = rosette
  const half = Math.PI / 8
  for (let direction = 0; direction < 8; direction++) {
    const angle = sectorAngle(direction)
    for (let ring = 0; ring < RINGS; ring++) {
      const c = channel >= 0 ? channel : strongestChannel(rosette, inputs, direction, ring)
      const v = Math.max(-1, Math.min(1, inputs?.[sightIndex(rosette.sight, direction, ring, c)] ?? 0))
      pen.beginPath()
      pen.arc(x, y, radii[ring + 1], angle - half, angle + half)
      pen.arc(x, y, radii[ring], angle + half, angle - half, true)
      pen.closePath()
      pen.fillStyle = inks.sunk
      pen.fill()
      pen.strokeStyle = inks.sheet
      pen.lineWidth = 1.5
      pen.stroke()
      if (Math.abs(v) >= 0.02) {
        pen.globalAlpha = 0.2 + 0.8 * Math.abs(v)
        if (v > 0) {
          pen.fillStyle = inks.for
          pen.fill()
        } else {
          pen.strokeStyle = inks.against
          pen.lineWidth = 2
          pen.stroke()
        }
        pen.globalAlpha = 1
      }
    }
  }
  // The creature in the middle, facing up.
  pen.fillStyle = inks.ink
  pen.beginPath()
  pen.moveTo(x, y - radii[0] * 0.8)
  pen.lineTo(x + radii[0] * 0.55, y + radii[0] * 0.5)
  pen.lineTo(x - radii[0] * 0.55, y + radii[0] * 0.5)
  pen.fill()
}
