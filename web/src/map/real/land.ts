// The 3D land and water as real meshes, so they cast and take shadows. Heights come from the LAND frame,
// the water surface from the FIELDS frame. Missing ground textures become plain colours.
import {
  BufferAttribute, BufferGeometry, Color, DataTexture, Mesh, MeshStandardMaterial, RepeatWrapping, SRGBColorSpace,
} from 'three'
import type { IUniform, Texture } from 'three'
import type { FieldsFrame } from '../../net/types'
import type { GroundKind, Library } from '../assets'
import { PLAIN } from '../palette'
import {
  LAND_COLOUR, LAND_EMISSIVE, LAND_FRAGMENT_HEAD, LAND_NORMAL, LAND_ROUGHNESS, LAND_VERTEX_BODY, LAND_VERTEX_HEAD,
  WATER_ALPHA, WATER_FRAGMENT_HEAD, WATER_VERTEX_BODY, WATER_VERTEX_HEAD,
} from '../shaders/tilted'
import type { World } from '../world'

const KINDS: GroundKind[] = ['grass', 'dirt', 'rock', 'sand', 'snow', 'mud']
const UNIFORM_OF: Record<GroundKind, string> = {
  grass: 'uGrass', dirt: 'uDirt', rock: 'uRock', sand: 'uSand', snow: 'uSnow', mud: 'uMud',
}

/** A one-pixel texture, so a missing file still gives the shader something to read. */
function pixel(r: number, g: number, b: number, colour: boolean): DataTexture {
  const texture = new DataTexture(new Uint8Array([r, g, b, 255]), 1, 1)
  texture.wrapS = texture.wrapT = RepeatWrapping
  if (colour) texture.colorSpace = SRGBColorSpace
  texture.needsUpdate = true
  return texture
}

function plain(hex: string): DataTexture {
  const n = parseInt(hex.slice(1), 16)
  return pixel(n >> 16, (n >> 8) & 255, n & 255, true)
}

/** A grid with a vertex at the middle of every cell. x is the column, z the row. */
function grid(size: number): BufferGeometry {
  const geometry = new BufferGeometry()
  const position = new Float32Array(size * size * 3)
  const uv = new Float32Array(size * size * 2)
  for (let row = 0, i = 0; row < size; row++) {
    for (let col = 0; col < size; col++, i++) {
      position[i * 3] = col + 0.5
      position[i * 3 + 2] = row + 0.5
      uv[i * 2] = (col + 0.5) / 4
      uv[i * 2 + 1] = (row + 0.5) / 4
    }
  }
  const index: number[] = []
  for (let row = 0; row < size - 1; row++) {
    for (let col = 0; col < size - 1; col++) {
      const a = row * size + col
      index.push(a, a + size, a + 1, a + 1, a + size, a + size + 1)
    }
  }
  geometry.setIndex(index)
  geometry.setAttribute('position', new BufferAttribute(position, 3))
  geometry.setAttribute('uv', new BufferAttribute(uv, 2))
  return geometry
}

export class Land {
  readonly ground: Mesh<BufferGeometry, MeshStandardMaterial>
  readonly water: Mesh<BufferGeometry, MeshStandardMaterial>
  private readonly world: World
  private readonly lift: number
  private readonly uniforms: Record<string, IUniform>
  private readonly fallbacks: Texture[] = []
  private size = 0
  private heightsShown: Float32Array | null = null

  constructor(world: World, lift: number) {
    this.world = world
    this.lift = lift
    this.uniforms = {
      ...world.uniforms,
      uMetresPerUnit: { value: 1 / lift },
      uShallow: { value: new Color(PLAIN.shallow) },
      uSoftNormal: { value: this.keep(pixel(128, 128, 255, false)) },
      uRockNormal: { value: this.keep(pixel(128, 128, 255, false)) },
    }
    for (const kind of KINDS) this.uniforms[UNIFORM_OF[kind]] = { value: this.keep(plain(PLAIN[kind])) }

    const groundMaterial = new MeshStandardMaterial({ color: 0xffffff, roughness: 0.9, metalness: 0 })
    groundMaterial.onBeforeCompile = (shader) => {
      Object.assign(shader.uniforms, this.uniforms)
      shader.vertexShader = shader.vertexShader
        .replace('#include <common>', `#include <common>\n${LAND_VERTEX_HEAD}`)
        .replace('#include <begin_vertex>', `#include <begin_vertex>\n${LAND_VERTEX_BODY}`)
      shader.fragmentShader = shader.fragmentShader
        .replace('#include <common>', `#include <common>\n${LAND_FRAGMENT_HEAD}`)
        .replace('#include <map_fragment>', LAND_COLOUR)
        .replace('#include <roughnessmap_fragment>', LAND_ROUGHNESS)
        .replace('#include <normal_fragment_maps>', LAND_NORMAL)
        .replace('#include <emissivemap_fragment>', LAND_EMISSIVE)
    }
    this.ground = new Mesh(new BufferGeometry(), groundMaterial)
    this.ground.receiveShadow = true
    this.ground.castShadow = true

    const waterMaterial = new MeshStandardMaterial({
      color: new Color(PLAIN.water), roughness: 0.08, metalness: 0, transparent: true, depthWrite: false,
    })
    waterMaterial.onBeforeCompile = (shader) => {
      Object.assign(shader.uniforms, this.uniforms)
      shader.vertexShader = shader.vertexShader
        .replace('#include <common>', `#include <common>\n${WATER_VERTEX_HEAD}`)
        .replace('#include <begin_vertex>', `#include <begin_vertex>\n${WATER_VERTEX_BODY}`)
      shader.fragmentShader = shader.fragmentShader
        .replace('#include <common>', `#include <common>\n${WATER_FRAGMENT_HEAD}`)
        .replace('#include <alphatest_fragment>', `${WATER_ALPHA}\n#include <alphatest_fragment>`)
    }
    this.water = new Mesh(new BufferGeometry(), waterMaterial)
    this.water.receiveShadow = true
    this.water.renderOrder = 1
    for (const mesh of [this.ground, this.water]) mesh.frustumCulled = false
  }

  /** Swaps in the ground and water textures once they have loaded. */
  async dress(library: Library) {
    const { ground, water } = library.manifest
    await Promise.all(KINDS.map(async (kind) => {
      const texture = await library.texture(ground[kind]?.color, true)
      if (texture) this.uniforms[UNIFORM_OF[kind]].value = texture
    }))
    const soft = await library.texture(ground.grass?.normal ?? ground.dirt?.normal, false)
    const rock = await library.texture(ground.rock?.normal, false)
    if (soft) this.uniforms.uSoftNormal.value = soft
    if (rock) this.uniforms.uRockNormal.value = rock
    const ripples = await library.texture(water.normal, false)
    if (ripples) {
      this.water.material.normalMap = ripples
      this.water.material.normalScale.set(0.35, 0.35)
      this.water.material.needsUpdate = true
    }
  }

  /** Rebuilds the meshes when the land changes, and moves the water surface with each fields frame. */
  update(fields: FieldsFrame | null, seconds: number) {
    const { size, heights } = this.world
    if (size === 0) return
    if (size !== this.size) {
      this.size = size
      this.ground.geometry.dispose()
      this.water.geometry.dispose()
      this.ground.geometry = grid(size)
      this.water.geometry = grid(size)
      this.heightsShown = null
    }
    if (heights !== this.heightsShown) {
      this.heightsShown = heights
      const position = this.ground.geometry.getAttribute('position') as BufferAttribute
      for (let i = 0; i < size * size; i++) position.setY(i, heights[i] * this.lift)
      position.needsUpdate = true
      this.ground.geometry.computeVertexNormals()
      this.ground.geometry.computeBoundingSphere()
      this.placeWater(fields)
    }
    const ripples = this.water.material.normalMap
    if (ripples) ripples.offset.set(ripples.offset.x + seconds * 0.01, ripples.offset.y + seconds * 0.006)
  }

  placeWater(fields: FieldsFrame | null) {
    const { size, heights } = this.world
    if (!fields || fields.size !== size || this.size !== size) return
    const position = this.water.geometry.getAttribute('position') as BufferAttribute
    const depth = fields.layers.water
    for (let i = 0; i < size * size; i++) {
      const metres = (depth[i] / 255) * 2
      position.setY(i, (heights[i] + (metres > 0.05 ? metres : -0.3)) * this.lift + 0.01)
    }
    position.needsUpdate = true
    this.water.geometry.computeVertexNormals()
  }

  /** Height of the ground at a point, in world units, from the nearest cell. */
  heightAt(col: number, row: number): number {
    const { size, heights } = this.world
    if (size === 0) return 0
    const c = Math.min(size - 1, Math.max(0, Math.floor(col)))
    const r = Math.min(size - 1, Math.max(0, Math.floor(row)))
    return heights[r * size + c] * this.lift
  }

  private keep(texture: Texture): Texture {
    this.fallbacks.push(texture)
    return texture
  }

  dispose() {
    for (const mesh of [this.ground, this.water]) {
      mesh.geometry.dispose()
      mesh.material.dispose()
    }
    this.fallbacks.forEach((texture) => texture.dispose())
  }
}
