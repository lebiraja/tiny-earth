// Sun, seasons, wind, cloud, rain, snow and one wandering fire for the demo.
import { LAYERS } from '../types'
import type { FieldsFrame, Layer, Season, Weather } from '../types'
import { SIZE, clamp, layered, noise, smooth } from './land'
import type { DemoLand } from './land'

export const STEPS_PER_DAY = 240
export const DAYS_PER_YEAR = 12
export const STEPS_PER_YEAR = STEPS_PER_DAY * DAYS_PER_YEAR
const SEASONS: Season[] = ['spring', 'summer', 'autumn', 'winter']
const LATITUDE = 0.82
const TILT = 0.41

export interface Moment {
  season: Season
  day: number          // of the year, 1..12
  year: number         // 0 = the first year
  clock: number
  sunHeight: number
  sunDirection: number
  air: number
  cover: number        // 0..1 how cloudy
  rain: number         // 0..1 how much of the cloud rains
  wind: [number, number]
  weather: Weather
}

export function momentAt(step: number): Moment {
  const days = step / STEPS_PER_DAY
  const clock = (days % 1) * 24
  const yearShare = (step % STEPS_PER_YEAR) / STEPS_PER_YEAR
  // Midsummer is in the middle of the second season.
  const warmth = Math.cos(2 * Math.PI * (yearShare - 0.375))

  const lean = TILT * warmth
  const turn = ((clock - 12) / 12) * Math.PI
  const sunHeight = Math.sin(LATITUDE) * Math.sin(lean) + Math.cos(LATITUDE) * Math.cos(lean) * Math.cos(turn)
  const east = -Math.cos(lean) * Math.sin(turn)
  const north = Math.sin(lean) * Math.cos(LATITUDE) - Math.cos(lean) * Math.sin(LATITUDE) * Math.cos(turn)

  const cover = clamp(0.42 + 0.34 * Math.sin(days * 2.1 + 0.6) + 0.18 * Math.sin(days * 5.3))
  const rain = smooth(0.58, 0.82, cover)
  const air = 9 + 12 * warmth + 5 * sunHeight - 3 * rain
  const windTurn = 0.7 + Math.sin(days * 0.9) * 0.8
  const blow = 0.5 + cover * 0.9
  return {
    season: SEASONS[Math.floor(yearShare * 4)],
    day: Math.floor(yearShare * DAYS_PER_YEAR) + 1,
    year: Math.floor(step / STEPS_PER_YEAR),
    clock, sunHeight, air, cover, rain,
    sunDirection: (Math.atan2(east, north) + 2 * Math.PI) % (2 * Math.PI),
    wind: [Math.sin(windTurn) * blow * 0.5, Math.cos(windTurn) * blow],
    weather: rain > 0.75 && air > 4 ? 'storm' : rain > 0.15 ? (air < 1 ? 'snow' : 'rain') : cover > 0.5 ? 'cloud' : 'clear',
  }
}

/** Writes one layer as bytes. `full` is the value that becomes 255. */
function bytes(values: Float32Array, full = 1): Uint8Array {
  return Uint8Array.from(values, (value) => Math.round(clamp(value / full) * 255))
}

export class Sky {
  private readonly land: DemoLand
  private readonly still: Pick<Record<Layer, Uint8Array>, 'water' | 'litter'>
  private readonly clouds: ReturnType<typeof noise>
  private readonly fireAt: [number, number]

  constructor(land: DemoLand, seed: number) {
    this.land = land
    this.still = { water: bytes(land.water, 2), litter: bytes(land.litter) }
    this.clouds = noise(seed + 7)
    this.fireAt = driestWood(land)
  }

  fields(step: number): FieldsFrame {
    const now = momentAt(step)
    const { land } = this
    const layers = { ...this.still } as Record<Layer, Uint8Array>
    for (const name of LAYERS) layers[name] ??= new Uint8Array(SIZE * SIZE)

    const days = step / STEPS_PER_DAY
    const yearShare = (step % STEPS_PER_YEAR) / STEPS_PER_YEAR
    const growth = 0.55 + 0.45 * Math.cos(2 * Math.PI * (yearShare - 0.36))
    const ripe = smooth(0.3, 0.45, yearShare) * (1 - smooth(0.68, 0.78, yearShare))
    const cold = smooth(4, -4, now.air)
    // One fire a year, in late summer. It eats outwards for a day and leaves ash until winter.
    const burning = clamp((yearShare - 0.43) / 0.09)
    const ashLeft = burning * (1 - smooth(0.6, 0.8, yearShare))

    for (let row = 0, i = 0; row < SIZE; row++) {
      for (let col = 0; col < SIZE; col++, i++) {
        const cloud = smooth(0.62 - now.cover * 0.42, 0.82 - now.cover * 0.3,
          layered(this.clouds, col / 34 - days * 2.4, row / 34 - days * 1.1, 3))
        const rain = now.rain * smooth(0.45, 0.95, cloud)
        const reach = burning * 11
        const away = Math.hypot(row - this.fireAt[0], col - this.fireAt[1])
          + (this.clouds(col / 3, row / 3) - 0.5) * 5
        const fuel = land.water[i] > 0.05 ? 0 : clamp(land.tree[i] + land.grass[i])
        const burnt = fuel > 0 && away < reach ? ashLeft : 0
        const alive = 1 - burnt
        const snow = cold * clamp(0.75 + land.height[i] / 40)
        const alight = burning > 0 && burning < 1 && Math.abs(away - reach) < 1.3

        layers.grass[i] = land.grass[i] * growth * alive * 255
        layers.bush[i] = land.bush[i] * alive * 255
        layers.fruit[i] = land.bush[i] * ripe * alive * 230
        layers.tree[i] = land.tree[i] * alive * 255
        layers.snow[i] = clamp(snow) * 255
        layers.fire[i] = alight ? fuel * 240 : 0
        layers.ash[i] = burnt * 210
        layers.cloud[i] = cloud * 255
        layers.rain[i] = rain * 255
        layers.soil[i] = clamp(land.soil[i] + rain * 0.25) * 255
        layers.air[i] = clamp((now.air - Math.max(0, land.height[i]) * 0.12 + 30) / 80) * 255
      }
    }
    return { size: SIZE, step, sunHeight: now.sunHeight, sunDirection: now.sunDirection, wind: now.wind, layers }
  }
}

function driestWood(land: DemoLand): [number, number] {
  let best = 0
  let score = -Infinity
  for (let i = 0; i < land.tree.length; i++) {
    const s = land.tree[i] - land.soil[i] * 0.5 + (land.height[i] > 5 ? 0.2 : 0)
    if (s > score) {
      score = s
      best = i
    }
  }
  return [Math.floor(best / SIZE), best % SIZE]
}
