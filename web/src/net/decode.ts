// Turns the binary frames of docs/API.md into the types of types.ts. Little-endian throughout.
import { LAYERS } from './types'
import type {
  BrainFrame, Creature, CreaturesFrame, FieldsFrame, GroundObject, LandFrame, Layer, Species, WeightsFrame,
} from './types'

export const VERSION = 1
export const HEAD_BYTES = 16
export const CREATURE_BYTES = 32
export const OBJECT_BYTES = 16
const NO_OBJECT = 0xffffffff

export type Frame =
  | { kind: 'land'; land: LandFrame }
  | { kind: 'fields'; fields: FieldsFrame }
  | { kind: 'creatures'; creatures: CreaturesFrame }
  | { kind: 'objects'; objects: GroundObject[] }
  | { kind: 'brain'; brain: BrainFrame }
  | { kind: 'weights'; weights: WeightsFrame }

/** Reads one frame. Returns null for a kind this page does not know, so the server may add some. */
export function decode(buffer: ArrayBuffer, at: number): Frame | null {
  const view = new DataView(buffer)
  const kind = view.getUint8(0)
  const version = view.getUint8(1)
  if (version !== VERSION) throw new Error(`The server sends frame version ${version}, this page reads ${VERSION}`)
  const size = view.getUint16(2, true)
  const step = view.getUint32(4, true)
  const count = view.getUint32(8, true)
  switch (kind) {
    case 1: return { kind: 'land', land: readLand(view, size, step) }
    case 2: return { kind: 'fields', fields: readFields(view, size, step, count) }
    case 3: return { kind: 'creatures', creatures: { step, at, list: readCreatures(view, count) } }
    case 4: return { kind: 'objects', objects: readObjects(view, count) }
    case 5: return { kind: 'brain', brain: readBrain(view, step) }
    case 6: return { kind: 'weights', weights: readWeights(view) }
    default: return null
  }
}

function readLand(view: DataView<ArrayBuffer>, size: number, step: number): LandFrame {
  const start = HEAD_BYTES + 8
  return {
    size,
    step,
    min: view.getFloat32(HEAD_BYTES, true),
    max: view.getFloat32(HEAD_BYTES + 4, true),
    height: new Uint16Array(view.buffer.slice(start, start + size * size * 2)),
  }
}

function readFields(view: DataView<ArrayBuffer>, size: number, step: number, count: number): FieldsFrame {
  const cells = size * size
  const start = HEAD_BYTES + 16
  const layers = {} as Record<Layer, Uint8Array>
  LAYERS.forEach((name, i) => {
    layers[name] = i < count ? new Uint8Array(view.buffer, start + i * cells, cells) : new Uint8Array(cells)
  })
  return {
    size,
    step,
    sunHeight: view.getFloat32(HEAD_BYTES, true),
    sunDirection: view.getFloat32(HEAD_BYTES + 4, true),
    wind: [view.getFloat32(HEAD_BYTES + 8, true), view.getFloat32(HEAD_BYTES + 12, true)],
    layers,
  }
}

function readCreatures(view: DataView<ArrayBuffer>, count: number): Creature[] {
  const list: Creature[] = []
  for (let i = 0; i < count; i++) {
    const o = HEAD_BYTES + i * CREATURE_BYTES
    const heldId = view.getUint32(o + 24, true)
    list.push({
      id: view.getUint32(o, true),
      row: view.getUint16(o + 4, true),
      col: view.getUint16(o + 6, true),
      species: view.getUint8(o + 8) as Species,
      female: view.getUint8(o + 9) === 1,
      heading: view.getUint8(o + 10),
      move: view.getUint8(o + 11),
      hand: view.getUint8(o + 12),
      sound: view.getUint8(o + 13),
      stage: view.getUint8(o + 14) as Creature['stage'],
      flags: view.getUint8(o + 15),
      energy: view.getUint8(o + 16) / 255,
      water: view.getUint8(o + 17) / 255,
      warmth: 30 + (view.getUint8(o + 18) / 255) * 14,
      tired: view.getUint8(o + 19) / 255,
      bodySize: view.getUint8(o + 20) / 255,
      heldLook: view.getUint8(o + 21),
      generation: view.getUint16(o + 22, true),
      heldId: heldId === NO_OBJECT ? null : heldId,
      ageYears: view.getFloat32(o + 28, true),
    })
  }
  return list
}

function readObjects(view: DataView<ArrayBuffer>, count: number): GroundObject[] {
  const list: GroundObject[] = []
  for (let i = 0; i < count; i++) {
    const o = HEAD_BYTES + i * OBJECT_BYTES
    list.push({
      id: view.getUint32(o, true),
      row: view.getUint16(o + 4, true),
      col: view.getUint16(o + 6, true),
      look: view.getUint8(o + 8),
      depth: view.getUint8(o + 9),
      sharpness: view.getUint8(o + 10) / 255,
      length: (view.getUint8(o + 11) / 255) * 4,
      mass: view.getFloat32(o + 12, true),
    })
  }
  return list
}

// Brain and weight frames share this head: id u32, inputs u16, hidden u16, outputs u16, pad u16.
function readBrainHead(view: DataView<ArrayBuffer>) {
  return {
    id: view.getUint32(HEAD_BYTES, true),
    inputs: view.getUint16(HEAD_BYTES + 4, true),
    hidden: view.getUint16(HEAD_BYTES + 6, true),
    outputs: view.getUint16(HEAD_BYTES + 8, true),
  }
}

/** Hands out one run of floats after another, copied so that alignment never matters. */
function floatReader(buffer: ArrayBuffer, start: number): (length: number) => Float32Array {
  let offset = start
  return (length) => {
    const part = new Float32Array(buffer.slice(offset, offset + length * 4))
    offset += length * 4
    return part
  }
}

function readBrain(view: DataView<ArrayBuffer>, step: number): BrainFrame {
  const { id, inputs, hidden, outputs } = readBrainHead(view)
  const floats = floatReader(view.buffer, HEAD_BYTES + 12)
  return { id, step, inputs: floats(inputs), hidden: floats(hidden), outputs: floats(outputs) }
}

function readWeights(view: DataView<ArrayBuffer>): WeightsFrame {
  const { id, inputs, hidden, outputs } = readBrainHead(view)
  const floats = floatReader(view.buffer, HEAD_BYTES + 12)
  return {
    id, inputs, hidden, outputs,
    bornSenses: floats(hidden * inputs),
    bornRecurrent: floats(hidden * hidden),
    bornActions: floats(outputs * hidden),
    learnedRecurrent: floats(hidden * hidden),
    learnedActions: floats(outputs * hidden),
  }
}
