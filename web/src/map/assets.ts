// The 3D assets of docs/assets.md. The manifest and every file in it may be missing: each request then
// answers null, and the caller draws its plain fallback instead.
import { LinearSRGBColorSpace, RepeatWrapping, SRGBColorSpace, TextureLoader } from 'three'
import type { DataTexture, Texture, WebGLRenderer } from 'three'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'
import type { GLTF } from 'three/examples/jsm/loaders/GLTFLoader.js'
import { HDRLoader } from 'three/examples/jsm/loaders/HDRLoader.js'
import { KTX2Loader } from 'three/examples/jsm/loaders/KTX2Loader.js'
import { MeshoptDecoder } from 'three/examples/jsm/libs/meshopt_decoder.module.js'

const ROOT = '/assets/'

export type Clip = 'idle' | 'walk' | 'run' | 'eat' | 'sleep' | 'hit' | 'die' | 'carry' | 'pick'
export type Body = 'grazer' | 'predator' | 'human_female' | 'human_male'
export type GroundKind = 'grass' | 'dirt' | 'rock' | 'sand' | 'snow' | 'mud'
export type PlantKind = 'tree' | 'bush' | 'berry_bush' | 'grass'
export type Origin = 'stone' | 'wood' | 'fibre' | 'bone' | 'hide' | 'meat'

export interface CreatureAsset {
  file: string
  height: number          // metres
  facing: number          // radians that turn the model to face +Z
  child: string | null
  clips: Partial<Record<Clip, string | null>>
}
export interface ModelAsset { file: string; height: number }
export interface GroundAsset { color?: string; normal?: string; rough?: string }

export interface Manifest {
  creatures: Partial<Record<Body, CreatureAsset>>
  plants: Partial<Record<PlantKind, ModelAsset[]>>
  rocks: ModelAsset[]
  objects: Partial<Record<Origin, string>>
  ground: Partial<Record<GroundKind, GroundAsset>>
  water: { normal?: string }
  sky: { hdri?: string }
}

const EMPTY: Manifest = { creatures: {}, plants: {}, rocks: [], objects: {}, ground: {}, water: {}, sky: {} }

// ---- reading the manifest, which comes from outside the code and is checked here ----
type Loose = Record<string, unknown>
const isObject = (x: unknown): x is Loose => typeof x === 'object' && x !== null && !Array.isArray(x)
const text = (x: unknown): string | undefined => (typeof x === 'string' && x.length > 0 ? x : undefined)
const number = (x: unknown, fallback: number): number => (typeof x === 'number' && Number.isFinite(x) ? x : fallback)

function model(x: unknown): ModelAsset | null {
  if (!isObject(x)) return null
  const file = text(x.file)
  return file ? { file, height: number(x.height, 1) } : null
}

function models(x: unknown): ModelAsset[] {
  return Array.isArray(x) ? x.map(model).filter((m): m is ModelAsset => m !== null) : []
}

function creature(x: unknown): CreatureAsset | undefined {
  if (!isObject(x)) return undefined
  const file = text(x.file)
  if (!file) return undefined
  const clips: Partial<Record<Clip, string>> = {}
  if (isObject(x.clips)) {
    for (const [name, value] of Object.entries(x.clips)) {
      const clip = text(value)
      if (clip) clips[name as Clip] = clip
    }
  }
  return { file, height: number(x.height, 1), facing: number(x.facing, 0), child: text(x.child) ?? null, clips }
}

function pick<K extends string, V>(x: unknown, keys: readonly K[], read: (v: unknown) => V | undefined) {
  const found: Partial<Record<K, V>> = {}
  if (!isObject(x)) return found
  for (const key of keys) {
    const value = read(x[key])
    if (value !== undefined) found[key] = value
  }
  return found
}

export function readManifest(raw: unknown): Manifest {
  if (!isObject(raw) || raw.version !== 1) return EMPTY
  const ground = (x: unknown): GroundAsset | undefined =>
    isObject(x) ? { color: text(x.color), normal: text(x.normal), rough: text(x.rough) } : undefined
  return {
    creatures: pick(raw.creatures, ['grazer', 'predator', 'human_female', 'human_male'], creature),
    plants: pick(raw.plants, ['tree', 'bush', 'berry_bush', 'grass'], (x) => {
      const list = models(x)
      return list.length > 0 ? list : undefined
    }),
    rocks: models(raw.rocks),
    objects: pick(raw.objects, ['stone', 'wood', 'fibre', 'bone', 'hide', 'meat'], text),
    ground: pick(raw.ground, ['grass', 'dirt', 'rock', 'sand', 'snow', 'mud'], ground),
    water: { normal: isObject(raw.water) ? text(raw.water.normal) : undefined },
    sky: { hdri: isObject(raw.sky) ? text(raw.sky.hdri) : undefined },
  }
}

/** Loads files named by the manifest, each once. Failures are remembered as null and never thrown. */
export class Library {
  manifest: Manifest = EMPTY
  private readonly gltf = new GLTFLoader()
  private readonly ktx2: KTX2Loader
  private readonly images = new TextureLoader()
  private readonly hdr = new HDRLoader()
  private readonly models = new Map<string, Promise<GLTF | null>>()
  private readonly textures = new Map<string, Promise<Texture | null>>()
  private readonly owned: { dispose: () => void }[] = []

  constructor(renderer: WebGLRenderer) {
    // KTX2 textures need the Basis transcoder next to the assets; without it only those files fail.
    this.ktx2 = new KTX2Loader().setTranscoderPath(`${ROOT}basis/`).detectSupport(renderer)
    this.gltf.setKTX2Loader(this.ktx2).setMeshoptDecoder(MeshoptDecoder)
  }

  async open(signal: AbortSignal): Promise<Manifest> {
    try {
      const answer = await fetch(`${ROOT}manifest.json`, { signal })
      this.manifest = answer.ok ? readManifest(await answer.json()) : EMPTY
    } catch {
      this.manifest = EMPTY
    }
    return this.manifest
  }

  model(file: string | undefined | null): Promise<GLTF | null> {
    if (!file) return Promise.resolve(null)
    let found = this.models.get(file)
    if (!found) {
      found = this.gltf.loadAsync(ROOT + file).then((gltf) => {
        gltf.scene.traverse((part) => {
          if ('geometry' in part && 'material' in part) this.owned.push(part.geometry as { dispose: () => void })
        })
        return gltf
      }, () => null)
      this.models.set(file, found)
    }
    return found
  }

  /** A repeating surface texture. Colour maps are sRGB, normal and roughness maps linear. */
  texture(file: string | undefined, colour: boolean): Promise<Texture | null> {
    if (!file) return Promise.resolve(null)
    const key = `${file}|${colour}`
    let found = this.textures.get(key)
    if (!found) {
      found = this.images.loadAsync(ROOT + file).then((texture) => {
        texture.wrapS = texture.wrapT = RepeatWrapping
        texture.colorSpace = colour ? SRGBColorSpace : LinearSRGBColorSpace
        texture.anisotropy = 8
        this.owned.push(texture)
        return texture
      }, () => null)
      this.textures.set(key, found)
    }
    return found
  }

  async sky(file: string | undefined): Promise<DataTexture | null> {
    if (!file) return null
    try {
      const texture = await this.hdr.loadAsync(ROOT + file)
      this.owned.push(texture)
      return texture
    } catch {
      return null
    }
  }

  dispose() {
    this.owned.forEach((thing) => thing.dispose())
    this.ktx2.dispose()
  }
}
