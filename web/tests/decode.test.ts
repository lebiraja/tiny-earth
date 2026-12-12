import { describe, expect, it } from 'vitest'
import { CREATURE_BYTES, HEAD_BYTES, OBJECT_BYTES, decode } from '../src/net/decode'

function frame(kind: number, size: number, step: number, count: number, body: number, version = 1) {
  const buffer = new ArrayBuffer(HEAD_BYTES + body)
  const view = new DataView(buffer)
  view.setUint8(0, kind)
  view.setUint8(1, version)
  view.setUint16(2, size, true)
  view.setUint32(4, step, true)
  view.setUint32(8, count, true)
  return { buffer, view }
}

describe('decoding binary frames', () => {
  it('reads land as heights between min and max', () => {
    const { buffer, view } = frame(1, 2, 77, 0, 8 + 8)
    view.setFloat32(16, -5, true)
    view.setFloat32(20, 30, true)
    ;[0, 65535, 1000, 2].forEach((h, i) => view.setUint16(24 + i * 2, h, true))
    const result = decode(buffer, 0)
    if (result?.kind !== 'land') throw new Error('expected land')
    expect(result.land).toMatchObject({ size: 2, step: 77, min: -5, max: 30 })
    expect([...result.land.height]).toEqual([0, 65535, 1000, 2])
  })

  it('reads fields with the sun and wind, and fills missing layers with zeros', () => {
    const cells = 4
    const { buffer, view } = frame(2, 2, 5, 2, 16 + 2 * cells)
    view.setFloat32(16, 0.5, true)
    view.setFloat32(20, Math.PI, true)
    view.setFloat32(24, -1, true)
    view.setFloat32(28, 2, true)
    for (let i = 0; i < 2 * cells; i++) view.setUint8(32 + i, i + 1)
    const result = decode(buffer, 0)
    if (result?.kind !== 'fields') throw new Error('expected fields')
    const { fields } = result
    expect(fields.sunHeight).toBe(0.5)
    expect(fields.sunDirection).toBeCloseTo(Math.PI, 5)
    expect(fields.wind).toEqual([-1, 2])
    expect([...fields.layers.water]).toEqual([1, 2, 3, 4])
    expect([...fields.layers.grass]).toEqual([5, 6, 7, 8])
    expect([...fields.layers.air]).toEqual([0, 0, 0, 0])
  })

  it('reads every field of a creature record at its offset', () => {
    const { buffer, view } = frame(3, 128, 9, 2, 2 * CREATURE_BYTES)
    const o = HEAD_BYTES + CREATURE_BYTES
    view.setUint32(o, 4242, true)
    view.setUint16(o + 4, 17, true)
    view.setUint16(o + 6, 99, true)
    ;[2, 1, 6, 1, 5, 3, 2, 1 | 8, 255, 0, 255, 51, 128, 3].forEach((v, i) => view.setUint8(o + 8 + i, v))
    view.setUint16(o + 22, 7, true)
    view.setUint32(o + 24, 321, true)
    view.setFloat32(o + 28, 31.5, true)
    view.setUint32(HEAD_BYTES + 24, 0xffffffff, true)
    const result = decode(buffer, 1234)
    if (result?.kind !== 'creatures') throw new Error('expected creatures')
    const { creatures } = result
    expect(creatures.step).toBe(9)
    expect(creatures.at).toBe(1234)
    expect(creatures.list[0].heldId).toBeNull()
    expect(creatures.list[1]).toEqual({
      id: 4242, row: 17, col: 99, species: 2, female: true, heading: 6, move: 1, hand: 5, sound: 3, stage: 2,
      flags: 9, energy: 1, water: 0, warmth: 44, tired: 0.2, bodySize: 128 / 255, heldLook: 3, generation: 7,
      heldId: 321, ageYears: 31.5,
    })
  })

  it('reads objects lying on the ground', () => {
    const { buffer, view } = frame(4, 128, 1, 1, OBJECT_BYTES)
    view.setUint32(16, 8, true)
    view.setUint16(20, 3, true)
    view.setUint16(22, 4, true)
    ;[1, 2, 255, 255].forEach((v, i) => view.setUint8(24 + i, v))
    view.setFloat32(28, 1.25, true)
    const result = decode(buffer, 0)
    if (result?.kind !== 'objects') throw new Error('expected objects')
    expect(result.objects).toEqual([{ id: 8, row: 3, col: 4, look: 1, depth: 2, sharpness: 1, length: 4, mass: 1.25 }])
  })

  it('reads brain activity in order: inputs, hidden, outputs', () => {
    const { buffer, view } = frame(5, 128, 3, 0, 12 + 4 * (2 + 3 + 1))
    view.setUint32(16, 17, true)
    view.setUint16(20, 2, true)
    view.setUint16(22, 3, true)
    view.setUint16(24, 1, true)
    ;[0.5, -0.5, 1, 2, 3, 0.25].forEach((v, i) => view.setFloat32(28 + i * 4, v, true))
    const result = decode(buffer, 0)
    if (result?.kind !== 'brain') throw new Error('expected brain')
    expect(result.brain.id).toBe(17)
    expect([...result.brain.inputs]).toEqual([0.5, -0.5])
    expect([...result.brain.hidden]).toEqual([1, 2, 3])
    expect([...result.brain.outputs]).toEqual([0.25])
  })

  it('reads the five weight matrices one after another', () => {
    const [inputs, hidden, outputs] = [2, 1, 3]
    const sizes = [hidden * inputs, hidden * hidden, outputs * hidden, hidden * hidden, outputs * hidden]
    const total = sizes.reduce((a, b) => a + b)
    const { buffer, view } = frame(6, 128, 3, 0, 12 + 4 * total)
    view.setUint32(16, 5, true)
    view.setUint16(20, inputs, true)
    view.setUint16(22, hidden, true)
    view.setUint16(24, outputs, true)
    for (let i = 0; i < total; i++) view.setFloat32(28 + i * 4, i, true)
    const result = decode(buffer, 0)
    if (result?.kind !== 'weights') throw new Error('expected weights')
    const { weights } = result
    expect([...weights.bornSenses]).toEqual([0, 1])
    expect([...weights.bornRecurrent]).toEqual([2])
    expect([...weights.bornActions]).toEqual([3, 4, 5])
    expect([...weights.learnedRecurrent]).toEqual([6])
    expect([...weights.learnedActions]).toEqual([7, 8, 9])
  })

  it('keeps decoded arrays separate from the buffer they came in', () => {
    const { buffer, view } = frame(5, 128, 3, 0, 12 + 4)
    view.setUint16(20, 1, true)
    view.setFloat32(28, 2, true)
    const result = decode(buffer, 0)
    if (result?.kind !== 'brain') throw new Error('expected brain')
    view.setFloat32(28, 9, true)
    expect(result.brain.inputs[0]).toBe(2)
  })

  it('ignores kinds it does not know and refuses other versions', () => {
    expect(decode(frame(42, 1, 0, 0, 0).buffer, 0)).toBeNull()
    expect(() => decode(frame(1, 1, 0, 0, 8, 2).buffer, 0)).toThrow(/version 2/)
  })
})
