// The 3D view, the main way to watch: textured land and water, sky and sun, trees and rocks, and animated
// creatures near the camera. Loaded only when first asked for. Everything it reads from /assets may be
// missing; it then shows plain colours and the painted figures.
import { ACESFilmicToneMapping, Mesh, NoToneMapping, PCFSoftShadowMap, PerspectiveCamera, Scene, Vector3 } from 'three'
import type { ShaderMaterial, WebGLRenderer } from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { useStore } from '../store'
import type { FieldsFrame } from '../net/types'
import { Library } from './assets'
import { Daylight } from './real/daylight'
import { Herd } from './real/herd'
import { Land } from './real/land'
import { instancedQuad } from './shared'
import type { Shared } from './shared'
import { Flora } from './trees3d'
import type { MapView } from './view'

const LIFT = 0.5                  // world units per metre: a cell is 2 m, so this is true scale
const PICK_PIXELS = 22
const FOLLOW_DISTANCE = 9         // cells behind the followed creature
const FOLLOW_HEIGHT = 2.4         // cells above it
const SWING_SECONDS = 1.2

export class TiltedView implements MapView {
  readonly drags = false
  readonly maxPixelRatio = 1.5
  private readonly scene = new Scene()
  private readonly camera = new PerspectiveCamera(45, 1, 0.3, 3000)
  private readonly controls: OrbitControls
  private readonly renderer: WebGLRenderer
  private readonly shared: Shared
  private readonly library: Library
  private readonly land: Land
  private readonly flora: Flora
  private readonly daylight: Daylight
  private readonly herd: Herd
  private readonly creatureGeometry = instancedQuad()
  private readonly creatureMaterial: ShaderMaterial
  private readonly thingMaterial: ShaderMaterial
  private readonly loading = new AbortController()
  private readonly point = new Vector3()
  private readonly shift = new Vector3()
  private readonly behind = new Vector3()
  private size = 0
  private width = 1
  private height = 1
  private fieldsShown: FieldsFrame | null = null
  private lastEvent = Infinity
  private followedLastFrame = false
  private swing = 0

  constructor(shared: Shared, renderer: WebGLRenderer) {
    this.shared = shared
    this.renderer = renderer
    shared.lift.value = LIFT
    const { world, crowd, things } = shared

    this.land = new Land(world, LIFT)
    this.flora = new Flora(world, LIFT)
    this.daylight = new Daylight(renderer, this.scene)
    this.herd = new Herd(crowd, this.land)
    crowd.bind(this.creatureGeometry)
    this.creatureMaterial = shared.creatureMaterial(true)
    this.thingMaterial = shared.thingMaterial(true)
    const figures = new Mesh(this.creatureGeometry, this.creatureMaterial)
    const loose = new Mesh(things.geometry, this.thingMaterial)
    figures.renderOrder = 3
    loose.renderOrder = 2
    for (const mesh of [figures, loose]) mesh.frustumCulled = false
    this.scene.add(this.land.ground, this.land.water, this.flora.group, this.herd.group, figures, loose)

    this.controls = new OrbitControls(this.camera, renderer.domElement)
    this.controls.enableDamping = true
    this.controls.dampingFactor = 0.08
    this.controls.minPolarAngle = 0.1
    this.controls.maxPolarAngle = 1.5
    this.controls.screenSpacePanning = false
    this.controls.zoomToCursor = true
    this.controls.enabled = false

    this.library = new Library(renderer)
    void this.library.open(this.loading.signal).then(() => {
      if (this.loading.signal.aborted) return
      void this.land.dress(this.library)
      void this.flora.dress(this.library)
      void this.daylight.dress(this.library)
      void this.herd.dress(this.library)
    })
  }

  private setWorld(size: number) {
    this.size = size
    this.controls.minDistance = 1.5
    this.controls.maxDistance = size * 1.6
    this.controls.cursor.set(size / 2, 0, size / 2)
    this.controls.maxTargetRadius = size * 0.6
    this.whole()
  }

  resize(width: number, height: number) {
    this.width = width
    this.height = height
    this.camera.aspect = width / height
    this.camera.updateProjectionMatrix()
  }

  activate(on: boolean) {
    this.controls.enabled = on
    this.renderer.shadowMap.enabled = on
    this.renderer.shadowMap.type = PCFSoftShadowMap
    this.renderer.toneMapping = on ? ACESFilmicToneMapping : NoToneMapping
  }

  render(renderer: WebGLRenderer, now: number, seconds: number) {
    const { world } = this.shared
    if (world.size === 0) return
    if (world.size !== this.size) this.setWorld(world.size)
    const { fields, selected, follow, events } = useStore.getState()

    this.land.update(fields, seconds)
    if (fields !== this.fieldsShown) {
      this.fieldsShown = fields
      this.land.placeWater(fields)
    }
    this.flora.update(fields)
    this.flora.season()
    this.noteDeaths(events)
    if (!follow) this.followedLastFrame = false

    this.controls.update()
    const ground = this.land.heightAt(this.camera.position.x, this.camera.position.z) + 0.8
    if (this.camera.position.y < ground) this.camera.position.y = ground
    this.shared.viewHeight.value = this.height
    this.daylight.update(world, this.controls.target, world.uniforms.uRain.value, now)
    this.herd.update(seconds, this.camera, selected)
    this.creatureGeometry.instanceCount = this.shared.crowd.count
    renderer.render(this.scene, this.camera)
  }

  /** Deaths among the newest events, so the herd can play them. Only events newer than the last look. */
  private noteDeaths(events: { n: number; kind: string; id: number }[]) {
    const newest = events.length > 0 ? events[events.length - 1].n : 0
    if (this.lastEvent === Infinity) this.lastEvent = newest
    for (let k = events.length - 1; k >= 0 && events[k].n > this.lastEvent; k--) {
      if (events[k].kind === 'death') this.herd.noteDeath(events[k].id)
    }
    this.lastEvent = newest
  }

  zoom(factor: number) {
    const { camera, controls } = this
    this.shift.subVectors(camera.position, controls.target)
    const distance = Math.min(controls.maxDistance, Math.max(controls.minDistance, this.shift.length() / factor))
    camera.position.copy(controls.target).add(this.shift.setLength(distance))
  }

  whole() {
    const middle = this.size / 2
    this.controls.target.set(middle, this.land.heightAt(middle, middle), middle)
    this.camera.position.set(middle, this.size * 0.55, middle + this.size * 0.8)
  }

  /**
   * Keeps the followed creature at the centre. When following starts, the camera swings down behind it to
   * about eye height; after that the viewer may orbit around it freely.
   */
  follow(col: number, row: number) {
    const { camera, controls, shared } = this
    this.point.set(col, this.land.heightAt(col, row) + 0.6, row)
    if (!this.followedLastFrame) {
      this.followedLastFrame = true
      this.swing = SWING_SECONDS
    }
    this.shift.subVectors(this.point, controls.target)
    controls.target.add(this.shift)
    camera.position.add(this.shift)
    if (this.swing <= 0) return
    const index = shared.crowd.find(useStore.getState().selected)
    const heading = index >= 0 ? shared.crowd.at(index).heading : 4
    const angle = (heading * Math.PI) / 4
    this.behind.set(-Math.sin(angle) * FOLLOW_DISTANCE, FOLLOW_HEIGHT, Math.cos(angle) * FOLLOW_DISTANCE).add(this.point)
    camera.position.lerp(this.behind, 0.08)
    this.swing -= 1 / 60
  }

  /** Slides over the land, in the direction the camera faces. */
  pan(dx: number, dy: number) {
    const { camera, controls } = this
    const perPixel = camera.position.distanceTo(controls.target) / this.height
    const turn = controls.getAzimuthalAngle()
    const right = -dx * perPixel
    const forward = dy * perPixel
    this.shift.set(
      right * Math.cos(turn) - forward * Math.sin(turn),
      0,
      -right * Math.sin(turn) - forward * Math.cos(turn),
    )
    controls.target.add(this.shift)
    camera.position.add(this.shift)
  }

  pick(x: number, y: number): number | null {
    const { crowd } = this.shared
    let best: number | null = null
    let least = PICK_PIXELS
    for (let i = 0; i < crowd.count; i++) {
      const col = crowd.x[i]
      const row = crowd.y[i]
      this.point.set(col, this.land.heightAt(col, row) + crowd.size[i] * 0.4, row).project(this.camera)
      if (this.point.z > 1) continue
      const away = Math.hypot((this.point.x * 0.5 + 0.5) * this.width - x, (0.5 - this.point.y * 0.5) * this.height - y)
      if (away < least) {
        least = away
        best = crowd.idAt(i)
      }
    }
    return best
  }

  dispose() {
    this.loading.abort()
    this.activate(false)
    this.controls.dispose()
    this.shared.crowd.unbind(this.creatureGeometry)
    this.creatureGeometry.dispose()
    this.creatureMaterial.dispose()
    this.thingMaterial.dispose()
    this.herd.dispose()
    this.flora.dispose()
    this.land.dispose()
    this.daylight.dispose()
    this.library.dispose()
  }
}
