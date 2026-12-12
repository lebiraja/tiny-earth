// Creature instances for the GPU, shared by the flat and the tilted view. Frames are read when they arrive;
// every animation frame only glides positions and picks poses, writing into arrays made once.
import { DynamicDrawUsage, InstancedBufferAttribute } from 'three'
import type { BufferGeometry } from 'three'
import type { Creature, CreaturesFrame } from '../net/types'
import { POSES, poseOf, handAt } from './figures'
import type { Pose } from './figures'
import { glide, jumped, progress } from './glide'
import { buildOf, figureRow } from './markers'

/** Figure height in cells per 100 drawing units, by species, then by stage. */
const SIZE = [2.1, 2.0, 2.5]
const STAGE_SIZE = [0.5, 0.72, 1, 0.96]
const STRIDE_MS = 170
const POSE_COLUMN = Object.fromEntries(POSES.map((pose, i) => [pose, i])) as Record<Pose, number>

export class Crowd {
  count = 0
  capacity = 0
  // Per creature of the current frame.
  private list: Creature[] = []
  private fromRow = new Float32Array(0)
  private fromCol = new Float32Array(0)
  private facing = new Float32Array(0)
  private moving = new Uint8Array(0)
  private order = new Uint32Array(0)
  private slots = new Uint32Array(0)               // where each creature is in the drawing order
  x = new Float32Array(0)                          // where each is drawn now, cells (column)
  y = new Float32Array(0)                          // (row)
  size = new Float32Array(0)
  private previousAt = 0
  private currentAt = 0
  private glides = false
  private facings = new Map<number, number>()
  private nextFacings = new Map<number, number>()
  private previousIndex = new Map<number, number>()
  private geometries = new Set<BufferGeometry>()

  // x, y (cells), facing (1 right, -1 left), size (cells per 100 units)
  place = new InstancedBufferAttribute(new Float32Array(0), 4)
  // pose column, figure row, sound (0 silent), selected (0 / 1)
  look = new InstancedBufferAttribute(new Float32Array(0), 4)
  // held look (-1 none), hand x, hand y (drawing units), stage
  held = new InstancedBufferAttribute(new Float32Array(0), 4)
  // flags, species, asleep, drawn as a 3D model (0 / 1)
  state = new InstancedBufferAttribute(new Float32Array(0), 4)

  constructor() {
    this.grow(512)
  }

  /** Lets a geometry draw the crowd. It gets the new buffers whenever they have to grow. */
  bind(geometry: BufferGeometry) {
    this.geometries.add(geometry)
    this.attach(geometry)
  }

  unbind(geometry: BufferGeometry) {
    this.geometries.delete(geometry)
  }

  private attach(geometry: BufferGeometry) {
    geometry.setAttribute('aPlace', this.place)
    geometry.setAttribute('aLook', this.look)
    geometry.setAttribute('aHeld', this.held)
    geometry.setAttribute('aState', this.state)
  }

  private grow(capacity: number) {
    this.capacity = capacity
    this.fromRow = new Float32Array(capacity)
    this.fromCol = new Float32Array(capacity)
    this.facing = new Float32Array(capacity)
    this.moving = new Uint8Array(capacity)
    this.order = new Uint32Array(capacity)
    this.slots = new Uint32Array(capacity)
    this.x = new Float32Array(capacity)
    this.y = new Float32Array(capacity)
    this.size = new Float32Array(capacity)
    const make = () => new InstancedBufferAttribute(new Float32Array(capacity * 4), 4).setUsage(DynamicDrawUsage)
    this.place = make()
    this.look = make()
    this.held = make()
    this.state = make()
    this.geometries.forEach((geometry) => this.attach(geometry))
  }

  /** Reads a new frame. Runs at most 20 times a second, so it may sort and use maps. */
  load(previous: CreaturesFrame | null, current: CreaturesFrame | null) {
    const list = current?.list ?? []
    if (list.length > this.capacity) this.grow(Math.ceil(list.length * 1.5))
    this.list = list
    this.count = list.length
    this.previousIndex.clear()
    previous?.list.forEach((c, i) => this.previousIndex.set(c.id, i))
    this.nextFacings.clear()

    for (let i = 0; i < list.length; i++) {
      const c = list[i]
      const before = previous?.list[this.previousIndex.get(c.id) ?? -1]
      const keep = before !== undefined && !jumped(before.row, before.col, c.row, c.col)
      this.fromRow[i] = keep ? before.row : c.row
      this.fromCol[i] = keep ? before.col : c.col
      this.moving[i] = keep && (before.row !== c.row || before.col !== c.col) ? 1 : 0
      // Side views can only face left or right; heading north or south keeps the last side.
      const side = c.heading >= 1 && c.heading <= 3 ? 1 : c.heading >= 5 ? -1 : (this.facings.get(c.id) ?? (c.id % 2 ? 1 : -1))
      this.facing[i] = side
      this.nextFacings.set(c.id, side)
      this.size[i] = SIZE[c.species] * STAGE_SIZE[c.stage] * (0.88 + 0.24 * c.bodySize)
      this.order[i] = i
    }
    ;[this.facings, this.nextFacings] = [this.nextFacings, this.facings]
    // Northern ones first, so figures further south overlap them.
    this.order.subarray(0, list.length).sort((a, b) => list[a].row - list[b].row || list[a].id - list[b].id)
    this.glides = previous !== null && current !== null
    this.previousAt = previous?.at ?? 0
    this.currentAt = current?.at ?? 0
  }

  /** Glides and poses everyone for this moment. Called every animation frame. */
  update(now: number, selected: number | null) {
    const t = this.glides ? progress(this.previousAt, this.currentAt, now) : 1
    const place = this.place.array as Float32Array
    const look = this.look.array as Float32Array
    const held = this.held.array as Float32Array
    const state = this.state.array as Float32Array

    for (let k = 0; k < this.count; k++) {
      const i = this.order[k]
      const c = this.list[i]
      this.slots[i] = k
      // Each one stands a little off the centre of its cell, always the same way, so pairs do not hide.
      const x = glide(this.fromCol[i], c.col, t) + 0.5 + (((c.id * 37) % 11) / 11 - 0.5) * 0.5
      const y = glide(this.fromRow[i], c.row, t) + 0.5 + (((c.id * 53) % 7) / 7 - 0.5) * 0.4
      this.x[i] = x
      this.y[i] = y
      const holding = c.heldLook < 6
      const stride = Math.floor(now / STRIDE_MS + (c.id % 5) * 0.4) % 2 === 0
      const pose = poseOf(c.move, c.hand, holding, this.moving[i] === 1 && t < 1, stride)
      const [handX, handY] = handAt(c.species, pose)
      const o = k * 4
      place[o] = x
      place[o + 1] = y
      place[o + 2] = this.facing[i]
      place[o + 3] = this.size[i]
      look[o] = POSE_COLUMN[pose]
      look[o + 1] = figureRow(c.species, buildOf(c.female, c.stage))
      look[o + 2] = c.sound
      look[o + 3] = c.id === selected ? 1 : 0
      held[o] = holding ? c.heldLook : -1
      held[o + 1] = handX
      held[o + 2] = handY
      held[o + 3] = c.stage
      state[o] = c.flags
      state[o + 1] = c.species
      state[o + 2] = c.move === 5 ? 1 : 0
      state[o + 3] = 0
    }
    this.place.needsUpdate = true
    this.look.needsUpdate = true
    this.held.needsUpdate = true
    this.state.needsUpdate = true
  }

  /** Index in the current frame of the creature with this id, or -1. */
  find(id: number | null): number {
    if (id === null) return -1
    for (let i = 0; i < this.count; i++) if (this.list[i].id === id) return i
    return -1
  }

  idAt(index: number): number {
    return this.list[index].id
  }

  at(index: number): Creature {
    return this.list[index]
  }

  /** The pose column (see figures.POSES) chosen for this creature by the last `update`. */
  poseAt(index: number): number {
    return (this.look.array as Float32Array)[this.slots[index] * 4]
  }

  /** Hides the figure of one creature, because the 3D view draws it as a model. Call after `update`. */
  hide(index: number) {
    ;(this.state.array as Float32Array)[this.slots[index] * 4 + 3] = 1
  }

  /** The creature whose body is nearest to (col, row), within `reach` cells, or null. */
  pick(col: number, row: number, reach: number): number | null {
    let best: number | null = null
    let least = reach
    for (let i = 0; i < this.count; i++) {
      // The body is above the feet.
      const away = Math.hypot(this.x[i] - col, this.y[i] - this.size[i] * 0.4 - row)
      if (away < least) {
        least = away
        best = this.idAt(i)
      }
    }
    return best
  }
}
