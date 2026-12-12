// What the shaders know about the world: land and fields as textures, and the sun, season and wind as
// uniforms that ease towards each new frame. Shared by the flat and the tilted view.
import {
  DataTexture, DataUtils, HalfFloatType, LinearFilter, LinearMipmapLinearFilter, RGBAFormat, Vector2, Vector3,
  Vector4,
} from 'three'
import type { IUniform } from 'three'
import type { FieldsFrame, LandFrame, Layer, Status } from '../net/types'
import { LEAVES, rgb } from './palette'
import type { Season } from './palette'

const SEASONS: Season[] = ['spring', 'summer', 'autumn', 'winter']
const FIELD_BLEND_MS = 500
const MOST_DRIFT_PER_SECOND = 3      // cells; clouds should drift, not race, at full speed

// Which layers go into which texture, as RGBA. `air` is used as one number, see `cold`.
const GROUND_LAYERS: Layer[] = ['water', 'soil', 'snow', 'grass']
const WEATHER_LAYERS: Layer[] = ['ash', 'fire', 'cloud', 'rain']
const PLANT_LAYERS: Layer[] = ['tree', 'bush', 'fruit', 'litter']

function makeTexture(size: number, mipmaps: boolean): DataTexture {
  const texture = new DataTexture(new Uint8Array(size * size * 4), size, size, RGBAFormat)
  texture.magFilter = LinearFilter
  texture.minFilter = mipmaps ? LinearMipmapLinearFilter : LinearFilter
  texture.generateMipmaps = mipmaps
  texture.needsUpdate = true
  return texture
}

/** Copies four layers into one RGBA texture. Returns whether anything changed. */
function pack(texture: DataTexture, layers: Record<Layer, Uint8Array>, names: Layer[]): boolean {
  const data = texture.image.data as Uint8Array
  let changed = false
  names.forEach((name, channel) => {
    const layer = layers[name]
    for (let i = 0; i < layer.length; i++) {
      const at = i * 4 + channel
      if (data[at] === layer[i]) continue
      data[at] = layer[i]
      changed = true
    }
  })
  return changed
}

export type Uniforms = Record<string, IUniform>

export class World {
  size = 0
  land: DataTexture | null = null
  heights: Float32Array = new Float32Array(0)       // metres, for the tilted view and the camera
  private ground: DataTexture | null = null
  private weather: [DataTexture, DataTexture] | null = null
  private plants: DataTexture | null = null
  private fieldsAt = -Infinity
  private sunTarget = new Vector3(0.5, 0.5, 0.6)
  private seasonTarget = new Vector4(0, 1, 0, 0)
  private windTarget = new Vector2()
  private stepsPerSecond = 4
  private airTarget = 15

  readonly uniforms = {
    uLand: { value: null as DataTexture | null },
    uGround: { value: null as DataTexture | null },
    uWeather: { value: null as DataTexture | null },
    uWeatherBefore: { value: null as DataTexture | null },
    uPlants: { value: null as DataTexture | null },
    uSize: { value: 1 },
    uBlend: { value: 1 },
    uRange: { value: new Vector3(0, 1, 2) },       // lowest, highest, metres between contour lines
    uSun: { value: new Vector4(0.5, 0.5, 0.6, 1) }, // towards the sun on the map (col, row), sine of its height, daylight
    uSeason: { value: new Vector4(0, 1, 0, 0) },
    uLeafA: { value: new Vector3() },
    uLeafB: { value: new Vector3() },
    uPine: { value: new Vector3() },
    uBush: { value: new Vector3() },
    uBare: { value: 0 },
    uCold: { value: 0 },
    uGlow: { value: 0 },
    uRain: { value: 0 },
    uWind: { value: new Vector2() },
    uDrift: { value: new Vector2() },
    uTime: { value: 0 },
    uMotion: { value: 1 },
  } satisfies Uniforms

  setLand({ size, min, max, height }: LandFrame) {
    if (size !== this.size) this.resize(size)
    const range = Math.max(max - min, 1e-3)
    this.heights = Float32Array.from(height, (h) => min + (h / 65535) * range)
    const land = this.land as DataTexture
    const data = land.image.data as Uint16Array
    const at = (row: number, col: number) =>
      this.heights[Math.min(size - 1, Math.max(0, row)) * size + Math.min(size - 1, Math.max(0, col))]
    for (let row = 0; row < size; row++) {
      for (let col = 0; col < size; col++) {
        const h = at(row, col)
        const around = at(row - 1, col) + at(row + 1, col) + at(row, col - 1) + at(row, col + 1)
        const i = (row * size + col) * 4
        data[i] = DataUtils.toHalfFloat(h)
        data[i + 1] = DataUtils.toHalfFloat((at(row, col + 1) - at(row, col - 1)) / 2)
        data[i + 2] = DataUtils.toHalfFloat((at(row + 1, col) - at(row - 1, col)) / 2)
        data[i + 3] = DataUtils.toHalfFloat(around / 4 - h)     // > 0 in hollows and valleys
      }
    }
    land.needsUpdate = true
    const step = [0.5, 1, 2, 2.5, 5, 10, 20, 25, 50].find((s) => range / s <= 14) ?? 100
    this.uniforms.uRange.value.set(min, max, step)
  }

  setFields(fields: FieldsFrame, now: number) {
    if (fields.size !== this.size || !this.ground || !this.weather || !this.plants) return
    const { layers } = fields
    if (pack(this.ground, layers, GROUND_LAYERS)) this.ground.needsUpdate = true
    if (pack(this.plants, layers, PLANT_LAYERS)) this.plants.needsUpdate = true
    const [before, after] = this.weather
    pack(before, layers, WEATHER_LAYERS)
    before.needsUpdate = true
    this.weather = [after, before]
    this.uniforms.uWeatherBefore.value = after
    this.uniforms.uWeather.value = before
    this.fieldsAt = now

    let fire = 0
    let rain = 0
    let air = 0
    for (let i = 0; i < layers.fire.length; i++) {
      fire = Math.max(fire, layers.fire[i])
      rain = Math.max(rain, layers.rain[i])
      air += layers.air[i]
    }
    this.uniforms.uGlow.value = fire > 0 ? 1 : 0
    this.uniforms.uRain.value = rain / 255
    this.airTarget = -30 + (air / layers.air.length / 255) * 80
    const toward = Math.sqrt(Math.max(0, 1 - fields.sunHeight ** 2))
    this.sunTarget.set(Math.sin(fields.sunDirection) * toward, -Math.cos(fields.sunDirection) * toward, fields.sunHeight)
    this.windTarget.set(fields.wind[1], fields.wind[0])
  }

  setStatus(status: Status) {
    this.seasonTarget.set(0, 0, 0, 0).setComponent(SEASONS.indexOf(status.season), 1)
    this.stepsPerSecond = status.paused ? 0 : status.stepsPerSecond
    this.airTarget = status.air
  }

  /** Eases everything towards its newest value. No allocation: this runs every frame. */
  tick(now: number, seconds: number, moving: boolean) {
    const u = this.uniforms
    const ease = 1 - Math.exp(-seconds * 2.5)
    const slow = 1 - Math.exp(-seconds * 0.6)
    u.uBlend.value = Math.min(1, (now - this.fieldsAt) / FIELD_BLEND_MS)
    u.uTime.value = moving ? now / 1000 : 0
    u.uMotion.value = moving ? 1 : 0

    const sun = u.uSun.value
    sun.x += (this.sunTarget.x - sun.x) * ease
    sun.y += (this.sunTarget.y - sun.y) * ease
    sun.z += (this.sunTarget.z - sun.z) * ease
    sun.w = smooth(-0.1, 0.22, sun.z)

    u.uSeason.value.lerp(this.seasonTarget, slow)
    u.uCold.value += (smooth(3, -5, this.airTarget) - u.uCold.value) * ease
    u.uWind.value.lerp(this.windTarget, ease)
    const drift = Math.min(MOST_DRIFT_PER_SECOND, u.uWind.value.length() * Math.max(this.stepsPerSecond, 1))
    const length = u.uWind.value.length() || 1
    u.uDrift.value.x -= (u.uWind.value.x / length) * drift * seconds
    u.uDrift.value.y -= (u.uWind.value.y / length) * drift * seconds
    this.mixLeaves()
  }

  private mixLeaves() {
    const u = this.uniforms
    const weights = u.uSeason.value
    u.uLeafA.value.set(0, 0, 0)
    u.uLeafB.value.set(0, 0, 0)
    u.uPine.value.set(0, 0, 0)
    u.uBush.value.set(0, 0, 0)
    u.uBare.value = 0
    for (let i = 0; i < SEASONS.length; i++) {
      const share = weights.getComponent(i)
      const leaves = LEAVES[SEASONS[i]]
      addColour(u.uLeafA.value, leaves.broad[0], share)
      addColour(u.uLeafB.value, leaves.broad[1], share)
      addColour(u.uPine.value, leaves.pine, share)
      addColour(u.uBush.value, leaves.bush, share)
      u.uBare.value += leaves.bare * share
    }
  }

  private resize(size: number) {
    this.dispose()
    this.size = size
    const land = new DataTexture(new Uint16Array(size * size * 4), size, size, RGBAFormat, HalfFloatType)
    land.magFilter = land.minFilter = LinearFilter
    this.land = land
    this.ground = makeTexture(size, false)
    this.plants = makeTexture(size, false)
    this.weather = [makeTexture(size, true), makeTexture(size, true)]
    const u = this.uniforms
    u.uSize.value = size
    u.uLand.value = land
    u.uGround.value = this.ground
    u.uPlants.value = this.plants
    u.uWeather.value = this.weather[0]
    u.uWeatherBefore.value = this.weather[1]
  }

  dispose() {
    this.land?.dispose()
    this.ground?.dispose()
    this.plants?.dispose()
    this.weather?.forEach((texture) => texture.dispose())
  }
}

// Season colours come from hex strings; cache them as numbers once.
const COLOURS = new Map<string, [number, number, number]>()
function addColour(target: Vector3, hex: string, share: number) {
  let colour = COLOURS.get(hex)
  if (!colour) {
    colour = rgb(hex)
    COLOURS.set(hex, colour)
  }
  target.x += colour[0] * share
  target.y += colour[1] * share
  target.z += colour[2] * share
}

export function smooth(from: number, to: number, x: number): number {
  const t = Math.min(1, Math.max(0, (x - from) / (to - from)))
  return t * t * (3 - 2 * t)
}
