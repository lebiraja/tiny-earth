// Trees, bushes and rocks of the 3D view, instanced. Placed by the same rule as the flat glyphs, from the
// plant layers. Models come from the manifest; until they arrive, simple shapes in plain colours stand in.
import {
  Box3, Color, ConeGeometry, CylinderGeometry, DodecahedronGeometry, DynamicDrawUsage, Group, IcosahedronGeometry,
  InstancedMesh, Matrix4, Mesh, MeshStandardMaterial, Quaternion, Vector3,
} from 'three'
import type { BufferGeometry, Material } from 'three'
import type { FieldsFrame } from '../net/types'
import type { Library, ModelAsset } from './assets'
import { PLAIN } from './palette'
import type { World } from './world'

type Kind = 'tree' | 'bush' | 'berry' | 'rock'
const MOST: Record<Kind, number> = { tree: 30000, bush: 20000, berry: 8000, rock: 3000 }
const CELLS_PER_METRE = 0.5
const LEAFY = /leaf|leaves|foliage|needle|crown|canopy|bush/i

interface Part { geometry: BufferGeometry; material: Material }
interface Variant { meshes: InstancedMesh[]; count: number }

// The formula of `hash` in shaders/common.ts, so a tree stands about where its flat glyph does.
function hash(x: number, y: number): number {
  let px = (x * 123.34) % 1
  let py = (y * 456.21) % 1
  px = px < 0 ? px + 1 : px
  py = py < 0 ? py + 1 : py
  const d = px * (px + 45.32) + py * (py + 45.32)
  px += d
  py += d
  const r = (px * py) % 1
  return r < 0 ? r + 1 : r
}

function smooth(from: number, to: number, x: number): number {
  const t = Math.min(1, Math.max(0, (x - from) / (to - from)))
  return t * t * (3 - 2 * t)
}

/** Geometry is always our own (made here or cloned from a model), so the variant disposes it. */
function variant(parts: Part[], most: number): Variant {
  const meshes = parts.map(({ geometry, material }) => {
    const mesh = new InstancedMesh(geometry, material, most)
    mesh.instanceMatrix.setUsage(DynamicDrawUsage)
    mesh.castShadow = true
    mesh.receiveShadow = true
    mesh.frustumCulled = false
    mesh.count = 0
    return mesh
  })
  return { meshes, count: 0 }
}

/** One model as instanceable parts: its meshes baked together, standing on y = 0, scaled to its height. */
function partsOf(scene: Group, asset: ModelAsset): Part[] {
  scene.updateMatrixWorld(true)
  const parts: Part[] = []
  scene.traverse((node) => {
    if (!(node instanceof Mesh) || 'isSkinnedMesh' in node) return
    const geometry = (node.geometry as BufferGeometry).clone().applyMatrix4(node.matrixWorld)
    const material = Array.isArray(node.material) ? node.material[0] : node.material
    parts.push({ geometry, material: material as Material })
  })
  const box = new Box3()
  parts.forEach(({ geometry }) => {
    geometry.computeBoundingBox()
    if (geometry.boundingBox) box.union(geometry.boundingBox)
  })
  const height = Math.max(box.max.y - box.min.y, 1e-3)
  const scale = (asset.height * CELLS_PER_METRE) / height
  const centre = box.getCenter(new Vector3())
  parts.forEach(({ geometry }) => geometry.translate(-centre.x, -box.min.y, -centre.z).scale(scale, scale, scale))
  return parts
}

export class Flora {
  readonly group = new Group()
  private readonly world: World
  private readonly lift: number
  private kinds: Record<Kind, Variant[]>
  private readonly leaves: MeshStandardMaterial[] = []
  private readonly modelLeaves: MeshStandardMaterial[] = []
  private readonly plainMaterials: Material[] = []
  private readonly matrix = new Matrix4()
  private readonly turn = new Quaternion()
  private readonly place = new Vector3()
  private readonly scale = new Vector3()
  private readonly up = new Vector3(0, 1, 0)
  private readonly tint = new Color()
  private lastFields: FieldsFrame | null = null
  private rocksFor: Float32Array | null = null

  constructor(world: World, lift: number) {
    this.world = world
    this.lift = lift
    const material = (hex: string) => {
      const made = new MeshStandardMaterial({ color: hex, roughness: 0.85, flatShading: true })
      this.plainMaterials.push(made)
      return made
    }
    const bark = material(PLAIN.bark)
    const leaf = material(PLAIN.leaf)
    const needle = material(PLAIN.needle)
    const stone = material(PLAIN.stone)
    this.leaves.push(leaf)
    this.kinds = {
      tree: [
        variant([
          { geometry: new CylinderGeometry(0.12, 0.18, 1.2, 5).translate(0, 0.6, 0), material: bark },
          { geometry: new IcosahedronGeometry(0.9, 0).scale(1, 1.1, 1).translate(0, 1.9, 0), material: leaf },
        ], MOST.tree),
        variant([
          { geometry: new CylinderGeometry(0.1, 0.14, 0.8, 5).translate(0, 0.4, 0), material: bark },
          { geometry: new ConeGeometry(0.75, 2.4, 6).translate(0, 2.0, 0), material: needle },
        ], MOST.tree),
      ],
      bush: [variant([{ geometry: new IcosahedronGeometry(0.55, 0).scale(1, 0.7, 1).translate(0, 0.35, 0), material: leaf }], MOST.bush)],
      berry: [],
      rock: [variant([{ geometry: new DodecahedronGeometry(0.35, 0).scale(1, 0.6, 1), material: stone }], MOST.rock)],
    }
    this.show()
  }

  /** Puts the models of the manifest in place of the plain shapes, kind by kind, as they load. */
  async dress(library: Library) {
    const { plants, rocks } = library.manifest
    const load = async (kind: Kind, assets: ModelAsset[] | undefined) => {
      if (!assets || assets.length === 0) return
      const most = Math.ceil(MOST[kind] / assets.length)
      const loaded = await Promise.all(assets.map(async (asset) => {
        const gltf = await library.model(asset.file)
        return gltf ? variant(partsOf(gltf.scene, asset), most) : null
      }))
      const found = loaded.filter((v): v is Variant => v !== null)
      if (found.length === 0) return
      for (const v of found) {
        for (const mesh of v.meshes) {
          const material = mesh.material
          if (material instanceof MeshStandardMaterial && (LEAFY.test(material.name) || material.alphaTest > 0)) {
            this.modelLeaves.push(material)
          }
        }
      }
      this.retire(this.kinds[kind])
      this.kinds[kind] = found
      this.show()
      this.lastFields = null
      this.rocksFor = null
    }
    await Promise.all([
      load('tree', plants.tree), load('bush', plants.bush), load('berry', plants.berry_bush), load('rock', rocks),
    ])
  }

  private show() {
    this.group.clear()
    for (const list of Object.values(this.kinds)) for (const v of list) this.group.add(...v.meshes)
  }

  private retire(list: Variant[]) {
    for (const v of list) {
      for (const mesh of v.meshes) {
        mesh.geometry.dispose()
        mesh.dispose()
      }
    }
  }

  /** Places plants from a fields frame, and rocks once for each land. */
  update(fields: FieldsFrame | null) {
    const { size, heights } = this.world
    if (size === 0) return
    if (heights !== this.rocksFor) this.placeRocks()
    if (!fields || fields === this.lastFields || fields.size !== size) return
    this.lastFields = fields
    this.begin(['tree', 'bush', 'berry'])
    const { layers } = fields
    const berries = this.kinds.berry.length > 0
    for (let row = 0; row < size; row++) {
      for (let col = 0; col < size; col++) {
        const i = row * size + col
        const tree = layers.tree[i] / 255
        const bush = layers.bush[i] / 255
        if (tree < 0.08 && bush < 0.06) continue
        for (let slot = 0; slot < 3; slot++) {
          const r1 = hash(col + slot * 7.31, row + slot * 7.31)
          const r2 = hash(col * 1.7 + slot * 3.1 + 5, row * 1.7 + slot * 3.1 + 5)
          const isTree = slot < 2
          const amount = isTree ? tree : bush
          const need = slot === 0 ? 0.08 + r1 * 0.3 : slot === 1 ? 0.45 + r1 * 0.4 : 0.06 + r1 * 0.35
          const grown = smooth(need, need + 0.2, amount)
          if (grown <= 0) continue
          const kind: Kind = isTree ? 'tree' : berries && layers.fruit[i] > 40 ? 'berry' : 'bush'
          const x = col + 0.5 + (hash(col + slot, row + slot) - 0.5) * 0.6
          const z = row + 0.5 + (hash(col * 2.3 + slot, row * 2.3 + slot) - 0.5) * 0.6
          this.put(kind, r2, x, heights[i] * this.lift - 0.05, z, (0.6 + 0.55 * amount) * (0.4 + 0.6 * grown), r1)
        }
      }
    }
    this.finish(['tree', 'bush', 'berry'])
  }

  private placeRocks() {
    const { size, heights } = this.world
    this.rocksFor = heights
    this.begin(['rock'])
    const low = this.world.uniforms.uRange.value.x
    const span = Math.max(this.world.uniforms.uRange.value.y - low, 1)
    for (let row = 1; row < size - 1; row++) {
      for (let col = 1; col < size - 1; col++) {
        const i = row * size + col
        if (heights[i] < 0.3) continue
        const steep = Math.abs(heights[i + 1] - heights[i - 1]) + Math.abs(heights[i + size] - heights[i - size])
        const chance = 0.004 + smooth(0.8, 2.5, steep) * 0.08 + smooth(0.7, 0.95, (heights[i] - low) / span) * 0.05
        const r = hash(col + 0.31, row + 0.77)
        if (r > chance) continue
        const x = col + hash(col + 2.1, row) * 0.9
        const z = row + hash(col, row + 2.1) * 0.9
        this.put('rock', r / chance, x, heights[i] * this.lift - 0.08, z, 0.6 + (r / chance) * 1.4, r * 37)
      }
    }
    this.finish(['rock'])
  }

  private begin(kinds: Kind[]) {
    for (const kind of kinds) for (const v of this.kinds[kind]) v.count = 0
  }

  private put(kind: Kind, choice: number, x: number, y: number, z: number, size: number, angle: number) {
    const list = this.kinds[kind]
    if (list.length === 0) return
    const v = list[Math.min(list.length - 1, Math.floor(choice * list.length))]
    if (v.count >= v.meshes[0].instanceMatrix.count) return
    this.place.set(x, y, z)
    this.turn.setFromAxisAngle(this.up, angle * Math.PI * 2)
    this.scale.setScalar(size)
    this.matrix.compose(this.place, this.turn, this.scale)
    for (const mesh of v.meshes) mesh.setMatrixAt(v.count, this.matrix)
    v.count++
  }

  private finish(kinds: Kind[]) {
    for (const kind of kinds) {
      for (const v of this.kinds[kind]) {
        for (const mesh of v.meshes) {
          mesh.count = v.count
          mesh.instanceMatrix.needsUpdate = true
        }
      }
    }
  }

  /** Leaves follow the season: the plain ones take its colour, model leaves a light tint of it. */
  season() {
    const u = this.world.uniforms
    const leaf = u.uLeafA.value
    this.tint.setRGB(leaf.x, leaf.y, leaf.z, 'srgb')
    for (const material of this.leaves) material.color.copy(this.tint)
    const turning = u.uSeason.value.z * 0.6 + u.uSeason.value.w * 0.4
    for (const material of this.modelLeaves) {
      material.color.setRGB(1, 1, 1).lerp(this.tint, turning).multiplyScalar(1 + turning * 0.4)
    }
  }

  dispose() {
    for (const list of Object.values(this.kinds)) this.retire(list)
    this.plainMaterials.forEach((material) => material.dispose())
  }
}
