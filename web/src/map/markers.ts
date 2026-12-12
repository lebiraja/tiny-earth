// Draws the figures and loose things, once into a texture atlas for the map and on request for a panel.
import { CanvasTexture, LinearFilter, LinearMipmapLinearFilter } from 'three'
import type { Species } from '../net/types'
import { BUILDS, POSES, figure, handAt, poseOf } from './figures'
import type { Build, Paint, Part, Pose } from './figures'
import { FIGURES, SIGNS, THINGS } from './palette'

export const COLUMNS = POSES.length
export const THING_ROW = 3 * BUILDS.length          // blunt things, then hurt and expecting
export const SHARP_ROW = THING_ROW + 1              // sharp things, then ill and asleep
export const ROWS = SHARP_ROW + 1
const TILE = 192
const INK_WIDTH = 4.5

// Figures may reach a little outside their 100 x 100 box, so a tile shows 125 units from (-12.5, -15).
export const BOX = 125
export const BOX_X = -12.5
export const BOX_Y = -15
export const FEET = 94

const KINDS = ['grazer', 'predator', 'human'] as const

export const buildOf = (female: boolean, stage: number): Build => (stage < 2 ? 'young' : female ? 'female' : 'male')
export const figureRow = (species: number, build: Build) => species * BUILDS.length + BUILDS.indexOf(build)

type Pen = CanvasRenderingContext2D

function withTurn(pen: Pen, part: Part, draw: () => void) {
  pen.save()
  if (part.turn) {
    const [degrees, x, y] = part.turn
    pen.translate(x, y)
    pen.rotate((degrees * Math.PI) / 180)
    pen.translate(-x, -y)
  }
  draw()
  pen.restore()
}

function roundPen(pen: Pen) {
  pen.lineCap = 'round'
  pen.lineJoin = 'round'
}

function drawFigure(pen: Pen, species: Species, pose: Pose, build: Build) {
  const { parts, marks, spots } = figure(species, pose, build)
  const paints: Record<Paint, string> = FIGURES[KINDS[species]]
  const drawn = parts.map((part) => ({ part, path: new Path2D(part.path) }))
  roundPen(pen)

  // Ink first and wider, so that all parts together get one outline.
  pen.strokeStyle = SIGNS.ink
  for (const { part, path } of drawn) {
    withTurn(pen, part, () => {
      pen.lineWidth = (part.width ?? 0) + INK_WIDTH
      pen.stroke(path)
    })
  }
  for (const { part, path } of drawn) {
    withTurn(pen, part, () => {
      pen.strokeStyle = pen.fillStyle = paints[part.paint]
      pen.lineWidth = part.width ?? 0
      if (part.width) pen.stroke(path)
      else pen.fill(path)
    })
  }
  drawWash(pen)
  strokeAll(pen, spots, paints.belly, 4)
  strokeAll(pen, marks, SIGNS.ink, 2.4)
}

/** A thin glaze of shadow from below, only where paint already is. */
function drawWash(pen: Pen) {
  pen.save()
  pen.globalCompositeOperation = 'source-atop'
  pen.fillStyle = SIGNS.ink
  for (const [y, strength] of [[58, 0.07], [66, 0.08], [78, 0.06]]) {
    pen.globalAlpha = strength
    pen.beginPath()
    pen.ellipse(40, y + 45, 95, 45, -0.08, 0, 2 * Math.PI)
    pen.fill()
  }
  pen.restore()
}

function strokeAll(pen: Pen, paths: string[], colour: string, width: number) {
  pen.strokeStyle = colour
  pen.lineWidth = width
  for (const path of paths) pen.stroke(new Path2D(path))
}

// ---- loose things, lying along x in a box of 100 x 100 around (50, 50) ----
interface Shape { fills: string[]; lines: string[]; width: number; marks: string[] }
const shape = (fills: string[], lines: string[], width: number, marks: string[]): Shape => ({ fills, lines, width, marks })

const BLUNT: Shape[] = [
  shape(['M16 58 C15 40 34 28 54 30 C74 31 87 45 83 60 C78 73 30 75 16 58 Z'], [], 0, ['M34 44 C42 38 52 38 60 41']),
  shape([], ['M12 56 C36 50 60 52 88 44', 'M54 51 L66 36'], 11, ['M26 54 L44 51']),
  shape([], ['M14 46 C34 36 60 58 86 42', 'M14 54 C36 46 58 66 88 52', 'M18 62 C40 56 58 72 84 62'], 4, ['M48 40 L54 70']),
  shape([], ['M22 56 L78 46', 'M20 49 L21 62', 'M79 39 L80 53'], 11, []),
  shape(['M18 40 C28 30 40 38 52 32 C66 28 82 32 84 44 C78 54 88 64 76 70 C60 66 44 76 28 70 C16 64 24 52 18 40 Z'], [], 0, ['M36 48 L46 46', 'M54 58 L66 56']),
  shape(['M22 54 C20 36 42 28 60 34 C78 38 84 52 74 62 C60 74 26 74 22 54 Z'], ['M74 60 L90 72'], 7, ['M40 46 C50 42 60 46 62 54']),
]
const SHARP: Shape[] = [
  shape(['M6 54 L32 34 L62 35 L95 54 L60 63 L28 65 Z'], [], 0, ['M32 34 L44 50 L28 65', 'M62 35 L44 50 L95 54']),
  shape(['M62 41 L97 44 L66 55 Z'], ['M10 58 L64 48'], 10, ['M22 56 L48 51']),
  BLUNT[2],
  shape(['M52 42 L96 40 L72 49 L86 54 L54 57 Z'], ['M20 56 L56 49', 'M18 49 L19 62'], 11, []),
  shape(['M10 52 L34 34 L50 42 L70 30 L92 50 L68 58 L58 72 L38 62 Z'], [], 0, ['M36 48 L46 48']),
  BLUNT[5],
]

function drawThing(pen: Pen, look: number, sharp: boolean) {
  const { fills, lines, width, marks } = (sharp ? SHARP : BLUNT)[look]
  const areas = fills.map((path) => new Path2D(path))
  const strokes = lines.map((path) => new Path2D(path))
  roundPen(pen)
  pen.strokeStyle = SIGNS.ink
  pen.lineWidth = 9
  areas.forEach((path) => pen.stroke(path))
  pen.lineWidth = width + 9
  strokes.forEach((path) => pen.stroke(path))
  pen.strokeStyle = pen.fillStyle = THINGS[look]
  pen.lineWidth = width
  strokes.forEach((path) => pen.stroke(path))
  areas.forEach((path) => pen.fill(path))
  pen.globalAlpha = 0.65
  strokeAll(pen, marks, SIGNS.ink, 3.5)
  pen.globalAlpha = 1
}

// ---- small signs above a head: an ink-edged disc with one mark in it ----
type Sign = { colour: string; path: string; filled: boolean }
const HURT: Sign = { colour: SIGNS.hurt, path: 'M50 24 L57 42 L76 38 L62 52 L72 70 L52 61 L38 76 L40 56 L24 48 L43 43 Z', filled: true }
const EXPECTING: Sign = { colour: SIGNS.expecting, path: 'M34 50 a16 16 0 1 0 32 0 a16 16 0 1 0 -32 0 M50 50 h.1', filled: false }
const ILL: Sign = { colour: SIGNS.ill, path: 'M28 44 q11 -12 22 0 t22 0 M28 60 q11 -12 22 0 t22 0', filled: false }
const ASLEEP: Sign = { colour: SIGNS.ink, path: 'M36 34 H64 L36 66 H64', filled: false }

function drawSign(pen: Pen, { colour, path, filled }: Sign) {
  roundPen(pen)
  pen.beginPath()
  pen.arc(50, 50, 42, 0, 2 * Math.PI)
  pen.fillStyle = SIGNS.sheet
  pen.fill()
  pen.strokeStyle = SIGNS.ink
  pen.lineWidth = 5
  pen.stroke()
  const mark = new Path2D(path)
  pen.strokeStyle = pen.fillStyle = colour
  pen.lineWidth = filled ? 2 : 8
  if (filled) pen.fill(mark)
  pen.stroke(mark)
}

function inTile(pen: Pen, column: number, row: number, origin: [number, number, number], draw: () => void) {
  const [x, y, box] = origin
  pen.save()
  pen.beginPath()
  pen.rect(column * TILE, row * TILE, TILE, TILE)
  pen.clip()
  pen.translate(column * TILE, row * TILE)
  pen.scale(TILE / box, TILE / box)
  pen.translate(-x, -y)
  draw()
  pen.restore()
}

/** All figures (a row per species and build, a column per pose), things and signs in one texture. */
export function makeMarkerAtlas(): CanvasTexture {
  const canvas = document.createElement('canvas')
  canvas.width = COLUMNS * TILE
  canvas.height = ROWS * TILE
  const pen = canvas.getContext('2d')
  if (!pen) throw new Error('This browser cannot draw on a canvas')

  for (const species of [0, 1, 2] as const) {
    for (const build of BUILDS) {
      POSES.forEach((pose, column) => {
        inTile(pen, column, figureRow(species, build), [BOX_X, BOX_Y, BOX], () => drawFigure(pen, species, pose, build))
      })
    }
  }
  const square: [number, number, number] = [-2, -2, 104]
  THINGS.forEach((_, look) => {
    inTile(pen, look, THING_ROW, square, () => drawThing(pen, look, false))
    inTile(pen, look, SHARP_ROW, square, () => drawThing(pen, look, true))
  })
  const signs: [Sign, number, number][] = [
    [HURT, 6, THING_ROW], [EXPECTING, 7, THING_ROW], [ILL, 6, SHARP_ROW], [ASLEEP, 7, SHARP_ROW],
  ]
  for (const [sign, column, row] of signs) inTile(pen, column, row, square, () => drawSign(pen, sign))

  const texture = new CanvasTexture(canvas)
  texture.flipY = false
  texture.generateMipmaps = true
  texture.minFilter = LinearMipmapLinearFilter
  texture.magFilter = LinearFilter
  texture.anisotropy = 4
  return texture
}

export interface PortraitOf {
  species: Species
  female: boolean
  stage: 0 | 1 | 2 | 3
  hand: number
  heldLook: number | null       // position in layout.ORIGINS, null or 255 for empty hands
}

/** The same figure as on the map, filling `canvas`. Uses the size the canvas has on the page. */
export function drawPortrait(canvas: HTMLCanvasElement, { species, female, stage, hand, heldLook }: PortraitOf): void {
  const pen = canvas.getContext('2d')
  if (!pen) return
  const ratio = window.devicePixelRatio || 1
  if (canvas.clientWidth > 0) {
    canvas.width = Math.round(canvas.clientWidth * ratio)
    canvas.height = Math.round(canvas.clientHeight * ratio)
  }
  const side = Math.min(canvas.width, canvas.height)
  const look = heldLook !== null && heldLook < THINGS.length ? heldLook : null
  const pose = poseOf(0, hand, look !== null, false, false)
  const size = (stage === 0 ? 0.66 : stage === 1 ? 0.82 : 1) * (side / BOX)

  pen.setTransform(1, 0, 0, 1, 0, 0)
  pen.clearRect(0, 0, canvas.width, canvas.height)
  pen.translate(canvas.width / 2, canvas.height - ((BOX + BOX_Y - FEET) * side) / BOX)
  pen.scale(size, size)
  pen.translate(-50, -FEET)

  drawFigure(pen, species, pose, buildOf(female, stage))
  if (look !== null) {
    const [x, y] = handAt(species, pose)
    pen.translate(x, y)
    pen.scale(0.34, 0.34)
    pen.translate(-50, -50)
    drawThing(pen, look, false)
  }
}
