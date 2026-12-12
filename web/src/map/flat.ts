// The flat map: painted ground, plant glyphs, things, figures and rain, seen straight from above.
import { Color, Mesh, OrthographicCamera, PlaneGeometry, Scene, ShaderMaterial, Vector2, Vector3 } from 'three'
import type { WebGLRenderer } from 'three'
import { FlatCamera } from './camera'
import { GROUND } from './palette'
import { instancedQuad, makeQuad, spriteMaterial } from './shared'
import type { Shared } from './shared'
import { GROUND_FRAGMENT, GROUND_VERTEX, PLANT_FRAGMENT, PLANT_VERTEX, RAIN_FRAGMENT, RAIN_VERTEX } from './shaders/flat'
import type { MapView } from './view'

const PAPER = new Color(GROUND.paper)
const PICK_PIXELS = 16
const PLANTS_FROM_PIXELS = 7       // plant glyphs are drawn from this zoom on, see PLANT_VERTEX

export class FlatView implements MapView {
  readonly drags = true
  readonly maxPixelRatio = 2
  readonly camera = new FlatCamera()
  private readonly scene = new Scene()
  private readonly view = new OrthographicCamera(-1, 1, 1, -1, 0.1, 100)
  private readonly shared: Shared
  private readonly pixel = { value: 1 }
  private readonly origin = { value: new Vector2() }
  private readonly span = { value: 1 }
  private readonly rainView = { value: new Vector3() }
  private readonly screen = { value: new Vector2(1, 1) }
  private readonly ground: Mesh<PlaneGeometry, ShaderMaterial>
  private readonly plants: Mesh
  private readonly plantGeometry = instancedQuad()
  private readonly creatureGeometry = instancedQuad()
  private readonly rain: Mesh
  private readonly owned: { dispose: () => void }[] = []

  constructor(shared: Shared) {
    this.shared = shared
    const { world, crowd, things, glyphs } = shared
    const u = world.uniforms

    this.ground = new Mesh(new PlaneGeometry(1, 1), new ShaderMaterial({
      vertexShader: GROUND_VERTEX, fragmentShader: GROUND_FRAGMENT,
      uniforms: { ...u, uPixel: this.pixel }, transparent: true, premultipliedAlpha: true, depthTest: false,
    }))
    this.ground.renderOrder = 0

    const { plantGeometry, creatureGeometry } = this
    this.plants = new Mesh(plantGeometry, spriteMaterial(PLANT_VERTEX, PLANT_FRAGMENT,
      { ...u, uGlyphs: { value: glyphs }, uOrigin: this.origin, uSpan: this.span, uPixel: this.pixel }, false))
    this.plants.renderOrder = 1

    const thingMaterial = shared.thingMaterial(false)
    const thingMesh = new Mesh(things.geometry, thingMaterial)
    thingMesh.renderOrder = 2

    crowd.bind(creatureGeometry)
    const creatureMaterial = shared.creatureMaterial(false)
    const creatures = new Mesh(creatureGeometry, creatureMaterial)
    creatures.renderOrder = 3

    const rainGeometry = makeQuad()
    this.rain = new Mesh(rainGeometry, spriteMaterial(RAIN_VERTEX, RAIN_FRAGMENT,
      { ...u, uView: this.rainView, uScreen: this.screen }, false))
    this.rain.renderOrder = 4

    for (const mesh of [this.ground, this.plants, thingMesh, creatures, this.rain]) {
      mesh.frustumCulled = false
      this.scene.add(mesh)
    }
    this.owned.push(
      this.ground.geometry, this.ground.material, plantGeometry, this.plants.material as ShaderMaterial,
      thingMaterial, creatureMaterial, rainGeometry, this.rain.material as ShaderMaterial,
      { dispose: () => { crowd.unbind(creatureGeometry); creatureGeometry.dispose() } },
    )
  }

  resize(width: number, height: number) {
    this.camera.resize(width, height)
    this.screen.value.set(width, height)
  }

  render(renderer: WebGLRenderer, _now: number, seconds: number) {
    const { camera, shared } = this
    const { size } = shared.world
    if (size === 0) return
    camera.setWorld(size)
    camera.step(seconds)
    camera.apply(this.view)

    this.ground.scale.set(size * 3, size * 3, 1)
    this.ground.position.set(size / 2, -size / 2, 0)
    this.pixel.value = camera.scale
    shared.viewHeight.value = camera.height

    // Plants: one instance per slot of every cell in view, plus a margin for crowns that reach in.
    const [left, top] = camera.toCell(0, 0)
    const [right, bottom] = camera.toCell(camera.width, camera.height)
    const firstCol = Math.max(0, Math.floor(left) - 2)
    const firstRow = Math.max(0, Math.floor(top) - 1)
    const cols = Math.min(size, Math.ceil(right) + 2) - firstCol
    const rows = Math.min(size, Math.ceil(bottom) + 3) - firstRow
    this.origin.value.set(firstCol, firstRow)
    this.span.value = Math.max(1, cols)
    this.plants.visible = camera.scale > PLANTS_FROM_PIXELS && cols > 0 && rows > 0
    this.plantGeometry.instanceCount = Math.max(0, cols * rows * 3)

    this.rainView.value.set(left, top, camera.scale)
    this.rain.visible = shared.world.uniforms.uRain.value > 0.02

    this.creatureGeometry.instanceCount = shared.crowd.count
    renderer.setClearColor(PAPER)
    renderer.render(this.scene, this.view)
  }

  zoom(factor: number, x?: number, y?: number) {
    this.camera.zoomAt(factor, x, y)
  }

  whole() {
    this.camera.whole()
  }

  follow(col: number, row: number) {
    this.camera.lookAt(col, row)
  }

  pan(dx: number, dy: number) {
    this.camera.panBy(dx, dy)
  }

  activate() {}

  pick(x: number, y: number): number | null {
    const [col, row] = this.camera.toCell(x, y)
    return this.shared.crowd.pick(col, row, PICK_PIXELS / this.camera.scale + 0.3)
  }

  dispose() {
    this.owned.forEach((thing) => thing.dispose())
  }
}
