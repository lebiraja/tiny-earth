// The made-up island of the demo: height, rivers, a lake, soil and plants, all from one seed.

export const SIZE = 128
const CELLS = SIZE * SIZE

export type Random = () => number
export type Noise = (x: number, y: number) => number

/** Seeded random numbers, 0..1 (mulberry32). */
export function random(seed: number): Random {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

/** Smooth noise, 0..1, repeating every 256 units. */
export function noise(seed: number): Noise {
  const next = random(seed)
  const table = Float32Array.from({ length: 65536 }, next)
  const at = (x: number, y: number) => table[((y & 255) << 8) | (x & 255)]
  return (x, y) => {
    const x0 = Math.floor(x)
    const y0 = Math.floor(y)
    const u = smooth(0, 1, x - x0)
    const v = smooth(0, 1, y - y0)
    const top = at(x0, y0) * (1 - u) + at(x0 + 1, y0) * u
    const low = at(x0, y0 + 1) * (1 - u) + at(x0 + 1, y0 + 1) * u
    return top * (1 - v) + low * v
  }
}

/** Noise in layers, each half the size and half the strength of the one before. 0..1. */
export function layered(source: Noise, x: number, y: number, layers = 5): number {
  let sum = 0
  let weight = 0
  for (let i = 0, size = 1, share = 1; i < layers; i++, size *= 2, share /= 2) {
    sum += source(x * size + i * 37, y * size + i * 17) * share
    weight += share
  }
  return sum / weight
}

export const clamp = (x: number, low = 0, high = 1) => Math.min(high, Math.max(low, x))

export function smooth(from: number, to: number, x: number): number {
  const t = clamp((x - from) / (to - from))
  return t * t * (3 - 2 * t)
}

export interface DemoLand {
  height: Float32Array    // metres of rock, the sea floor is below 0
  water: Float32Array     // metres
  soil: Float32Array      // 0..1, as the plants below
  grass: Float32Array
  bush: Float32Array
  tree: Float32Array
  litter: Float32Array
  lake: [row: number, col: number]
}

export function makeLand(seed: number): DemoLand {
  const ground = noise(seed)
  const patches = noise(seed + 1)
  const height = new Float32Array(CELLS)
  const water = new Float32Array(CELLS)
  const lake: [number, number] = [62, 70]

  for (let row = 0; row < SIZE; row++) {
    for (let col = 0; col < SIZE; col++) {
      const y = row / SIZE
      const x = col / SIZE
      const coast = layered(ground, x * 5 + 9, y * 5 + 4, 4) - 0.5
      const fromMiddle = Math.hypot((x - 0.5) * 1.05, y - 0.5) + coast * 0.3
      const island = 1 - smooth(0.26, 0.52, fromMiddle)
      const hills = layered(ground, x * 4, y * 4) ** 1.6
      const ridge = Math.exp(-(((x - 0.34) / 0.16) ** 2) - ((y - 0.3) / 0.17) ** 2)
      height[row * SIZE + col] = island * (2 + hills * 17 + ridge * 19) - (1 - island) * 5
    }
  }

  carveLake(height, water, lake, ground)
  carveRiver(height, water, [[36, 48], [44, 58], [52, 62], [58, 68]], 0.9, ground)
  carveRiver(height, water, [[66, 74], [76, 78], [86, 90], [97, 92], [112, 101], [126, 108]], 1.5, ground)
  for (let i = 0; i < CELLS; i++) water[i] = Math.max(water[i], clamp(-height[i], 0, 2))

  const near = blur(water.map((depth) => (depth > 0.1 ? 1 : 0)), 5)
  const soil = new Float32Array(CELLS)
  const grass = new Float32Array(CELLS)
  const bush = new Float32Array(CELLS)
  const tree = new Float32Array(CELLS)
  const litter = new Float32Array(CELLS)
  for (let i = 0; i < CELLS; i++) {
    const x = (i % SIZE) / SIZE
    const y = Math.floor(i / SIZE) / SIZE
    const dry = water[i] < 0.08 ? 1 : 0
    const high = smooth(13, 25, height[i])
    const wood = layered(patches, x * 9, y * 9, 4)
    const meadow = layered(patches, x * 14 + 50, y * 14 + 50, 3)
    soil[i] = clamp(0.24 + near[i] * 0.9 + (wood - 0.5) * 0.7 - high * 0.25)
    const beach = smooth(0.2, 1.1, height[i])
    tree[i] = dry * beach * (1 - high) * smooth(0.5, 0.66, wood + soil[i] * 0.08)
    bush[i] = dry * beach * (1 - high) * smooth(0.52, 0.72, meadow + soil[i] * 0.06) * (1 - tree[i] * 0.7)
    grass[i] = dry * beach * (1 - high * 0.85) * clamp(0.25 + soil[i] * 0.8 + (meadow - 0.5)) * (1 - tree[i] * 0.55)
    litter[i] = clamp(tree[i] * 0.45 + bush[i] * 0.15)
  }
  return { height, water, soil, grass, bush, tree, litter, lake }
}

function carveLake(height: Float32Array, water: Float32Array, [row, col]: [number, number], edge: Noise) {
  for (let r = row - 16; r <= row + 16; r++) {
    for (let c = col - 16; c <= col + 16; c++) {
      const i = r * SIZE + c
      const away = Math.hypot((r - row) / 8, (c - col) / 11) + (edge(r / 5, c / 5) - 0.5) * 0.5
      const inside = 1 - smooth(0.55, 1.15, away)
      height[i] = height[i] * (1 - inside) + 3.2 * inside
      water[i] = Math.max(water[i], (1 - smooth(0.25, 0.95, away)) * 1.7)
    }
  }
}

/** Cuts a channel along a chain of [row, col] points, bent a little by noise. */
function carveRiver(
  height: Float32Array, water: Float32Array, points: [number, number][], width: number, bend: Noise,
) {
  for (let p = 1; p < points.length; p++) {
    const [r0, c0] = points[p - 1]
    const [r1, c1] = points[p]
    const parts = Math.ceil(Math.hypot(r1 - r0, c1 - c0) * 3)
    for (let k = 0; k <= parts; k++) {
      const t = k / parts
      const sway = Math.sin(Math.PI * t) * 5
      const r = r0 + (r1 - r0) * t + (bend(r0 + t * 2, c0) - 0.5) * sway
      const c = c0 + (c1 - c0) * t + (bend(c0, r0 + t * 2) - 0.5) * sway
      stamp(height, water, r, c, width)
    }
  }
}

function stamp(height: Float32Array, water: Float32Array, row: number, col: number, width: number) {
  const reach = Math.ceil(width + 2)
  for (let r = Math.round(row) - reach; r <= Math.round(row) + reach; r++) {
    for (let c = Math.round(col) - reach; c <= Math.round(col) + reach; c++) {
      if (r < 0 || c < 0 || r >= SIZE || c >= SIZE) continue
      const i = r * SIZE + c
      const away = Math.hypot(r - row, c - col)
      const depth = (1 - smooth(width * 0.4, width + 0.6, away)) * 0.75
      if (depth <= water[i]) continue
      height[i] -= depth - water[i]
      water[i] = depth
    }
  }
}

/** Box blur, twice in each direction, which is close to a soft round one. */
function blur(source: Float32Array, reach: number): Float32Array {
  let from = source
  for (const stride of [1, SIZE, 1, SIZE]) {
    const to = new Float32Array(CELLS)
    const across = stride === 1 ? SIZE : 1
    for (let line = 0; line < SIZE; line++) {
      for (let k = 0; k < SIZE; k++) {
        let sum = 0
        for (let d = -reach; d <= reach; d++) sum += from[line * across + clamp(k + d, 0, SIZE - 1) * stride]
        to[line * across + k * stride] = sum / (2 * reach + 1)
      }
    }
    from = to
  }
  return from
}
