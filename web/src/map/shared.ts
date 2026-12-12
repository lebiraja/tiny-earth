// What both views draw from: world textures, the crowd, the atlases and the things on the ground.
import {
  BufferAttribute, BufferGeometry, DoubleSide, InstancedBufferAttribute, InstancedBufferGeometry, NormalBlending,
  ShaderMaterial,
} from 'three'
import type { CanvasTexture } from 'three'
import type { GroundObject } from '../net/types'
import { Crowd } from './crowd'
import { makeGlyphAtlas } from './glyphs'
import { makeMarkerAtlas } from './markers'
import { CREATURE_FRAGMENT, CREATURE_VERTEX, THING_FRAGMENT, THING_VERTEX } from './shaders/sprites'
import { World } from './world'

/** A square from (0, 0) to (1, 1), the corners of every instanced quad. */
export function makeQuad(): BufferGeometry {
  const quad = new BufferGeometry()
  quad.setAttribute('position', new BufferAttribute(new Float32Array([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0]), 3))
  quad.setIndex([0, 1, 2, 0, 2, 3])
  return quad
}

export function instancedQuad(): InstancedBufferGeometry {
  const quad = makeQuad()
  const geometry = new InstancedBufferGeometry()
  geometry.setIndex(quad.index)
  geometry.setAttribute('position', quad.getAttribute('position'))
  geometry.instanceCount = 0
  return geometry
}

/** Premultiplied colour over what is already drawn. */
export function spriteMaterial(
  vertexShader: string, fragmentShader: string, uniforms: ShaderMaterial['uniforms'], tilted: boolean,
): ShaderMaterial {
  return new ShaderMaterial({
    vertexShader, fragmentShader, uniforms,
    defines: tilted ? { TILTED: '' } : {},
    transparent: true,
    premultipliedAlpha: true,
    blending: NormalBlending,
    depthWrite: false,
    depthTest: tilted,
    side: DoubleSide,
  })
}

export class Things {
  readonly geometry = instancedQuad()
  private capacity = 0
  private thing = new InstancedBufferAttribute(new Float32Array(0), 4)
  private shape = new InstancedBufferAttribute(new Float32Array(0), 2)

  load(list: GroundObject[]) {
    if (list.length > this.capacity) {
      this.capacity = Math.ceil(list.length * 1.5) + 16
      this.thing = new InstancedBufferAttribute(new Float32Array(this.capacity * 4), 4)
      this.shape = new InstancedBufferAttribute(new Float32Array(this.capacity * 2), 2)
      this.geometry.setAttribute('aThing', this.thing)
      this.geometry.setAttribute('aShape', this.shape)
    }
    const thing = this.thing.array as Float32Array
    const shape = this.shape.array as Float32Array
    list.forEach((o, i) => {
      // Spread within the cell and turned by id, the same way every time.
      thing.set([o.col + 0.25 + ((o.id * 29) % 10) / 20, o.row + 0.25 + ((o.id * 17) % 10) / 20, Math.min(o.look, 5),
        o.sharpness > 0.5 ? 1 : 0], i * 4)
      shape[i * 2] = Math.max(0.35, o.length / 2)
      shape[i * 2 + 1] = ((o.id * 2.39996) % Math.PI) - Math.PI / 2
    })
    this.thing.needsUpdate = true
    this.shape.needsUpdate = true
    this.geometry.instanceCount = list.length
  }

  dispose() {
    this.geometry.dispose()
  }
}

export class Shared {
  readonly world = new World()
  readonly crowd = new Crowd()
  readonly things = new Things()
  readonly markers: CanvasTexture = makeMarkerAtlas()
  readonly glyphs: CanvasTexture = makeGlyphAtlas()
  readonly viewHeight = { value: 1 }
  readonly lift = { value: 0.5 }

  creatureMaterial(tilted: boolean): ShaderMaterial {
    return spriteMaterial(CREATURE_VERTEX, CREATURE_FRAGMENT, this.spriteUniforms(), tilted)
  }

  thingMaterial(tilted: boolean): ShaderMaterial {
    return spriteMaterial(THING_VERTEX, THING_FRAGMENT, this.spriteUniforms(), tilted)
  }

  private spriteUniforms(): ShaderMaterial['uniforms'] {
    return { ...this.world.uniforms, uMarkers: { value: this.markers }, uViewHeight: this.viewHeight, uLift: this.lift }
  }

  dispose() {
    this.world.dispose()
    this.things.dispose()
    this.markers.dispose()
    this.glyphs.dispose()
  }
}
