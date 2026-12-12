// Animated models for the creatures nearest the camera. Each one is a SkeletonUtils clone (geometry and
// materials shared) with its own mixer. The rest, and everyone while models are missing, stay figures.
import { AnimationMixer, Box3, Group, LoopOnce, LoopRepeat, Mesh, MeshBasicMaterial, RingGeometry } from 'three'
import type { AnimationAction, AnimationClip, Camera, Object3D } from 'three'
import { clone } from 'three/examples/jsm/utils/SkeletonUtils.js'
import type { Body, Clip, CreatureAsset, Library } from '../assets'
import type { Crowd } from '../crowd'
import { POSES } from '../figures'
import { GROUND } from '../palette'
import type { Land } from './land'

const MOST_MODELS = 150
const FAR = 90                    // cells; farther ones stay figures
const CHOOSE_EVERY = 12           // frames between choosing who gets a model
const DYING_SECONDS = 4
const GRACE_SECONDS = 0.6
const CELLS_PER_METRE = 0.5
const STAGE_SCALE = [0.4, 0.65, 1, 0.97]
const TURN_PER_SECOND = 6
// layout.HEADINGS as (row, column) steps; a model faces +z, which is +row.
const HEADINGS: [number, number][] = [[-1, 0], [-1, 1], [0, 1], [1, 1], [1, 0], [1, -1], [0, -1], [-1, -1]]
const YAW = HEADINGS.map(([row, col]) => Math.atan2(col, row))
// When a model lacks a clip, the nearest one that it has.
const NEAREST: Record<Clip, Clip[]> = {
  idle: ['idle', 'walk'], walk: ['walk', 'run', 'idle'], run: ['run', 'walk', 'idle'], eat: ['eat', 'pick', 'idle'],
  sleep: ['sleep', 'die', 'idle'], hit: ['hit', 'idle'], die: ['die', 'sleep', 'idle'], carry: ['carry', 'walk', 'idle'],
  pick: ['pick', 'eat', 'idle'],
}
const ONCE: Clip[] = ['sleep', 'die']
const POSE_CLIP: Record<(typeof POSES)[number], Clip> = {
  stand: 'idle', walkA: 'walk', walkB: 'walk', sleep: 'sleep', eat: 'eat', hit: 'hit', carryA: 'carry', carryB: 'idle',
}

interface Breed { asset: CreatureAsset; scene: Object3D; clips: AnimationClip[]; scale: number; pool: Actor[] }
interface Actor {
  id: number
  breed: Breed
  root: Group
  mixer: AnimationMixer
  action: AnimationAction | null
  clip: Clip | null
  yaw: number
  dying: number
  seen: number                    // the frame it was last in the crowd
  missing: number                 // seconds since then
}

export class Herd {
  readonly group = new Group()
  private readonly crowd: Crowd
  private readonly land: Land
  private readonly breeds = new Map<string, Breed>()
  private readonly actors = new Map<number, Actor>()
  private readonly deaths = new Set<number>()
  private chosen = new Set<number>()
  private frame = 0
  private readonly ring: Mesh<RingGeometry, MeshBasicMaterial>

  constructor(crowd: Crowd, land: Land) {
    this.crowd = crowd
    this.land = land
    this.ring = new Mesh(new RingGeometry(0.42, 0.52, 48).rotateX(-Math.PI / 2),
      new MeshBasicMaterial({ color: GROUND.rust, depthWrite: false, transparent: true, opacity: 0.9, fog: false }))
    this.ring.renderOrder = 2
    this.group.add(this.ring)
  }

  async dress(library: Library) {
    const { creatures } = library.manifest
    const bodies = Object.entries(creatures) as [Body, CreatureAsset][]
    await Promise.all(bodies.flatMap(([body, asset]) => [
      this.loadBreed(library, body, asset, asset.file),
      asset.child ? this.loadBreed(library, `${body}:child`, asset, asset.child) : Promise.resolve(),
    ]))
  }

  private async loadBreed(library: Library, key: string, asset: CreatureAsset, file: string) {
    const gltf = await library.model(file)
    if (!gltf) return
    const box = new Box3().setFromObject(gltf.scene)
    const height = Math.max(box.max.y - box.min.y, 1e-3)
    this.breeds.set(key, { asset, scene: gltf.scene, clips: gltf.animations, scale: (asset.height * CELLS_PER_METRE) / height, pool: [] })
  }

  /** A creature that died: if it has a model, it plays its death before it goes. */
  noteDeath(id: number) {
    this.deaths.add(id)
  }

  update(seconds: number, camera: Camera, selected: number | null) {
    this.frame++
    if (this.breeds.size === 0) {
      this.ring.visible = false
      return
    }
    if (this.frame % CHOOSE_EVERY === 1) this.choose(camera)
    const { crowd } = this
    this.ring.visible = false
    for (let i = 0; i < crowd.count; i++) {
      const id = crowd.idAt(i)
      if (!this.chosen.has(id)) continue
      const actor = this.actors.get(id) ?? this.acquire(i)
      if (!actor) continue
      this.drive(actor, i, seconds)
      crowd.hide(i)
      if (id === selected) {
        this.ring.visible = true
        this.ring.position.copy(actor.root.position)
        this.ring.position.y += 0.04
        this.ring.scale.setScalar(crowd.size[i] * 0.7)
      }
    }
    for (const actor of this.actors.values()) {
      if (actor.seen === this.frame) continue
      actor.missing += seconds
      // The death event may come a moment after the body has left the creature frames.
      if (actor.dying === 0 && this.deaths.has(actor.id)) {
        actor.dying = DYING_SECONDS
        this.play(actor, 'die')
      }
      if (actor.dying > 0) {
        actor.dying -= seconds
        actor.mixer.update(seconds)
        if (actor.dying > 0) continue
      } else if (actor.missing < GRACE_SECONDS) {
        continue
      }
      this.release(actor)
    }
  }

  /** The nearest creatures that have a model get one, up to MOST_MODELS. */
  private choose(camera: Camera) {
    const { crowd } = this
    const near: [number, number][] = []
    for (let i = 0; i < crowd.count; i++) {
      const away = Math.hypot(crowd.x[i] - camera.position.x, crowd.y[i] - camera.position.z)
      if (away < FAR && this.breedOf(i)) near.push([away, crowd.idAt(i)])
    }
    near.sort((a, b) => a[0] - b[0])
    this.chosen = new Set(near.slice(0, MOST_MODELS).map(([, id]) => id))
  }

  private breedOf(i: number): Breed | undefined {
    const c = this.crowd.at(i)
    const bodies: Body[] = c.species === 0 ? ['grazer'] : c.species === 1 ? ['predator']
      : c.female ? ['human_female', 'human_male'] : ['human_male', 'human_female']
    for (const body of bodies) {
      const breed = (c.stage < 2 ? this.breeds.get(`${body}:child`) : undefined) ?? this.breeds.get(body)
      if (breed) return breed
    }
    return undefined
  }

  private acquire(i: number): Actor | null {
    const breed = this.breedOf(i)
    if (!breed) return null
    const actor = breed.pool.pop() ?? this.makeActor(breed)
    actor.id = this.crowd.idAt(i)
    actor.dying = 0
    actor.clip = null
    actor.yaw = YAW[this.crowd.at(i).heading] ?? 0
    this.actors.set(actor.id, actor)
    this.group.add(actor.root)
    return actor
  }

  private makeActor(breed: Breed): Actor {
    const model = clone(breed.scene)
    model.rotation.y = breed.asset.facing
    model.traverse((node) => {
      if (node instanceof Mesh) {
        node.castShadow = true
        node.frustumCulled = false
      }
    })
    const root = new Group()
    root.add(model)
    return { id: -1, breed, root, mixer: new AnimationMixer(model), action: null, clip: null, yaw: 0, dying: 0, seen: 0, missing: 0 }
  }

  private release(actor: Actor) {
    actor.mixer.stopAllAction()
    actor.action = null
    this.group.remove(actor.root)
    this.actors.delete(actor.id)
    this.deaths.delete(actor.id)
    actor.breed.pool.push(actor)
  }

  private drive(actor: Actor, i: number, seconds: number) {
    const { crowd } = this
    const c = crowd.at(i)
    const x = crowd.x[i]
    const z = crowd.y[i]
    actor.seen = this.frame
    actor.missing = 0
    actor.root.position.set(x, this.land.heightAt(x, z), z)
    actor.root.scale.setScalar(actor.breed.scale * STAGE_SCALE[c.stage])
    const wanted = YAW[c.heading] ?? actor.yaw
    const turn = Math.atan2(Math.sin(wanted - actor.yaw), Math.cos(wanted - actor.yaw))
    actor.yaw += turn * (1 - Math.exp(-seconds * TURN_PER_SECOND))
    actor.root.rotation.y = actor.yaw
    const pose = POSES[crowd.poseAt(i)] ?? 'stand'
    this.play(actor, c.species !== 2 && pose === 'carryA' ? 'walk' : POSE_CLIP[pose])
    actor.mixer.update(seconds)
  }

  private play(actor: Actor, wanted: Clip) {
    if (actor.clip === wanted) return
    const { asset, clips } = actor.breed
    let found: AnimationClip | undefined
    for (const name of NEAREST[wanted]) {
      const title = asset.clips[name]
      found = title ? clips.find((clip) => clip.name === title) : undefined
      if (found) break
    }
    found ??= clips[0]
    actor.clip = wanted
    if (!found) return
    const next = actor.mixer.clipAction(found)
    if (next === actor.action) return
    next.reset()
    next.setLoop(ONCE.includes(wanted) ? LoopOnce : LoopRepeat, Infinity)
    next.clampWhenFinished = true
    next.fadeIn(0.25).play()
    actor.action?.fadeOut(0.25)
    actor.action = next
  }

  dispose() {
    for (const actor of this.actors.values()) actor.mixer.stopAllAction()
    this.ring.geometry.dispose()
    this.ring.material.dispose()
  }
}
