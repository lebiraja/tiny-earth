// Small painted trees and bushes, dabbed onto a canvas once. The canvas stores how to paint (leaf or wood,
// light or dark, ink or not), see palette.plantInk. The shader adds the colour of the season.
import { CanvasTexture, LinearFilter, LinearMipmapLinearFilter } from 'three'
import { plantInk } from './palette'

type Random = () => number

export const GLYPH_COLUMNS = 4
export const GLYPH_ROWS = 2
/** Positions in the atlas, left to right, top to bottom. Shaders use the same numbers. */
export const GLYPH = { pine: 0, round: 1, tall: 2, bareTree: 3, bush: 4, wideBush: 5, bareBush: 6, berries: 7 } as const
const TILE = 160

type Pen = CanvasRenderingContext2D
const INK = plantInk(0, 0.2, 1)
const leaf = (light: number) => plantInk(1, light, 0)
const wood = (light: number) => plantInk(0, light, 0)

function dab(pen: Pen, x: number, y: number, rx: number, ry: number, lean: number) {
  pen.beginPath()
  pen.ellipse(x, y, rx, ry, lean, 0, 2 * Math.PI)
  pen.fill()
}

function stroke(pen: Pen, path: string, colour: string, width: number) {
  pen.strokeStyle = colour
  pen.lineWidth = width
  pen.stroke(new Path2D(path))
}

function trunk(pen: Pen, path: string, width: number) {
  stroke(pen, path, INK, width + 3)
  stroke(pen, path, wood(0.55), width)
}

/** A mass of leaves: an inked, uneven edge, then dabs from dark (low, right) to light (high, left). */
function crown(pen: Pen, next: Random, x: number, y: number, rx: number, ry: number, dabs: number) {
  const lumps = Array.from({ length: 13 }, (_, i) => {
    const turn = (i / 13) * 2 * Math.PI
    const reach = 0.74 + next() * 0.2
    return [x + Math.cos(turn) * rx * reach, y + Math.sin(turn) * ry * reach, rx * (0.26 + next() * 0.1)]
  })
  pen.fillStyle = INK
  for (const [cx, cy, r] of lumps) dab(pen, cx, cy, r + 1.8, r + 1.8, 0)
  pen.fillStyle = leaf(0.3)
  for (const [cx, cy, r] of lumps) dab(pen, cx, cy, r, r, 0)
  dab(pen, x, y, rx * 0.92, ry * 0.92, 0)
  for (let i = 0; i < dabs; i++) {
    const turn = next() * 2 * Math.PI
    const reach = Math.sqrt(next()) * 0.92
    const dx = Math.cos(turn) * reach
    const dy = Math.sin(turn) * reach
    const light = 0.5 - dx * 0.22 - dy * 0.36 + (next() - 0.5) * 0.2
    pen.globalAlpha = 0.75
    pen.fillStyle = leaf(Math.min(0.95, Math.max(0.15, light)))
    dab(pen, x + dx * rx, y + dy * ry, 2.6 + next() * 3.2, 1.8 + next() * 1.6, -0.6 + next() * 0.5)
  }
  pen.globalAlpha = 1
}

function pine(pen: Pen, next: Random) {
  trunk(pen, 'M50 94 L50 70', 5)
  const tiers: [y: number, half: number][] = [[82, 27], [66, 23], [50, 18], [35, 13], [21, 8]]
  for (const [y, half] of tiers) {
    const top = y - half * 1.15 - 4
    const edge = new Path2D(
      `M50 ${top} L${50 + half} ${y - 1} Q${50 + half * 0.6} ${y + 1} ${50 + half * 0.45} ${y - 3} `
      + `Q50 ${y + 5} ${50 - half * 0.45} ${y - 3} Q${50 - half * 0.6} ${y + 1} ${50 - half} ${y - 1} Z`)
    pen.strokeStyle = INK
    pen.lineWidth = 3.2
    pen.stroke(edge)
    pen.fillStyle = leaf(0.36)
    pen.fill(edge)
    for (let i = 0; i < 9; i++) {
      const down = 0.25 + next() * 0.7
      const side = next() * 2 - 1
      const x = 50 + side * half * down * 0.85
      const lit = 0.5 - side * 0.28 + (next() - 0.5) * 0.15
      stroke(pen, `M${x} ${top + (y - top) * down} l${side * 4} 4.5`, leaf(lit), 2)
    }
  }
}

function bareTree(pen: Pen) {
  const branches = ['M50 94 L50 52 L46 22', 'M50 66 L30 40 L24 24', 'M50 58 L70 36 L78 22', 'M49 46 L60 26 L60 12', 'M38 50 L22 44', 'M62 45 L80 42']
  branches.forEach((path, i) => stroke(pen, path, INK, i === 0 ? 8 : 5))
  branches.forEach((path, i) => stroke(pen, path, wood(0.6), i === 0 ? 5 : 2.4))
}

function bareBush(pen: Pen) {
  const twigs = ['M50 92 L36 66 L28 56', 'M50 92 L48 60 L54 48', 'M50 92 L66 66 L76 58', 'M42 78 L26 72', 'M58 78 L74 74']
  twigs.forEach((path) => stroke(pen, path, INK, 4.6))
  twigs.forEach((path) => stroke(pen, path, wood(0.62), 2.2))
}

function berries(pen: Pen, next: Random) {
  for (let i = 0; i < 13; i++) {
    const turn = i * 2.4
    const reach = Math.sqrt((i + 0.5) / 13) * 0.82
    const x = 50 + Math.cos(turn) * 30 * reach + (next() - 0.5) * 4
    const y = 71 + Math.sin(turn) * 17 * reach
    pen.fillStyle = INK
    dab(pen, x, y, 4.4, 4.4, 0)
    pen.fillStyle = leaf(0.55)
    dab(pen, x, y, 3.2, 3.2, 0)
    pen.fillStyle = leaf(1)
    dab(pen, x - 1, y - 1, 1, 1, 0)
  }
}

export function makeGlyphAtlas(): CanvasTexture {
  const canvas = document.createElement('canvas')
  canvas.width = GLYPH_COLUMNS * TILE
  canvas.height = GLYPH_ROWS * TILE
  const pen = canvas.getContext('2d')
  if (!pen) throw new Error('This browser cannot draw on a canvas')
  let seed = 11
  const next: Random = () => (seed = (seed * 16807) % 2147483647) / 2147483647
  pen.lineCap = 'round'
  pen.lineJoin = 'round'

  const draw: Record<keyof typeof GLYPH, () => void> = {
    pine: () => pine(pen, next),
    round: () => {
      trunk(pen, 'M50 94 L50 62 M50 74 L62 60', 6)
      crown(pen, next, 50, 40, 34, 30, 130)
    },
    tall: () => {
      trunk(pen, 'M50 94 L49 50', 4.5)
      crown(pen, next, 50, 38, 22, 33, 110)
    },
    bareTree: () => bareTree(pen),
    bush: () => crown(pen, next, 50, 72, 27, 18, 70),
    wideBush: () => {
      crown(pen, next, 36, 76, 21, 14, 45)
      crown(pen, next, 61, 72, 26, 18, 60)
    },
    bareBush: () => bareBush(pen),
    berries: () => berries(pen, next),
  }
  for (const name of Object.keys(GLYPH) as (keyof typeof GLYPH)[]) {
    const place = GLYPH[name]
    pen.save()
    pen.translate((place % GLYPH_COLUMNS) * TILE, Math.floor(place / GLYPH_COLUMNS) * TILE)
    pen.scale(TILE / 100, TILE / 100)
    draw[name]()
    pen.restore()
  }

  const texture = new CanvasTexture(canvas)
  texture.flipY = false
  texture.generateMipmaps = true
  texture.minFilter = LinearMipmapLinearFilter
  texture.magFilter = LinearFilter
  return texture
}
