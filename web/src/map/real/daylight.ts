// Sun, moon, sky light, sky, fog and reflections for the 3D view, all following the world's sun.
// An HDRI from the manifest gives the reflections and background; without it a computed sky does.
import {
  Color, DirectionalLight, EquirectangularReflectionMapping, Fog, HemisphereLight, MathUtils, Object3D,
  PMREMGenerator, Scene, Vector3,
} from 'three'
import type { Texture, WebGLRenderer, WebGLRenderTarget } from 'three'
import { Sky } from 'three/examples/jsm/objects/Sky.js'
import type { Library } from '../assets'
import { LIGHT, SKY } from '../palette'
import type { World } from '../world'

const SHADOW_REACH = 45          // cells around the point the camera looks at
const SKY_REDRAW_RADIANS = 0.03

type SkyUniforms = { sunPosition: { value: Vector3 }; turbidity: { value: number }; rayleigh: { value: number };
  cloudCoverage?: { value: number }; time?: { value: number } }

export class Daylight {
  readonly sun = new DirectionalLight()
  readonly sky = new HemisphereLight()
  private readonly target = new Object3D()
  private readonly pmrem: PMREMGenerator
  private readonly scene: Scene
  private computed: Sky | null = null
  private readonly skyScene = new Scene()
  private environment: WebGLRenderTarget | null = null
  private hdri: Texture | null = null
  private readonly toward = new Vector3()
  private readonly drawnToward = new Vector3(0, -1, 0)
  private readonly colours = {
    sunHigh: new Color(LIGHT.sunHigh), sunLow: new Color(LIGHT.sunLow), moon: new Color(LIGHT.moon),
    skyDay: new Color(LIGHT.skyDay), skyNight: new Color(LIGHT.skyNight),
    groundDay: new Color(LIGHT.groundDay), groundNight: new Color(LIGHT.groundNight),
    fogDay: new Color(SKY.day), fogDusk: new Color(SKY.dusk), fogNight: new Color(SKY.night),
  }
  private readonly fog = new Fog(SKY.day, 60, 320)

  constructor(renderer: WebGLRenderer, scene: Scene) {
    this.scene = scene
    this.pmrem = new PMREMGenerator(renderer)
    this.sun.target = this.target
    this.sun.castShadow = true
    this.sun.shadow.mapSize.set(2048, 2048)
    this.sun.shadow.bias = -0.0004
    this.sun.shadow.normalBias = 0.04
    this.sun.shadow.radius = 4
    const shadow = this.sun.shadow.camera
    shadow.left = shadow.bottom = -SHADOW_REACH
    shadow.right = shadow.top = SHADOW_REACH
    shadow.near = 1
    shadow.far = 400
    scene.add(this.sun, this.target, this.sky)
    scene.fog = this.fog
  }

  async dress(library: Library) {
    const hdri = await library.sky(library.manifest.sky.hdri)
    if (!hdri) return this.useComputedSky()
    hdri.mapping = EquirectangularReflectionMapping
    this.hdri = hdri
    this.environment = this.pmrem.fromEquirectangular(hdri)
    this.scene.environment = this.environment.texture
    this.scene.background = hdri
  }

  useComputedSky() {
    const sky = new Sky()
    sky.scale.setScalar(4000)
    this.computed = sky
    this.scene.add(sky)
  }

  /** Follows the sun of `world` and keeps the shadow over the point the camera looks at. */
  update(world: World, focus: Vector3, rain: number, now: number) {
    const sun = world.uniforms.uSun.value
    const day = sun.w
    // uSun.xy points towards the sun on the map (column, row); in the scene that is (x, z), up is y.
    this.toward.set(sun.x, Math.max(sun.z, -1), sun.y).normalize()
    const low = 1 - MathUtils.smoothstep(this.toward.y, 0.05, 0.4)
    const above = this.toward.y > -0.02

    // By day the sun lights and shades; at night a moon from the far side does, more weakly.
    const c = this.colours
    if (above) {
      this.sun.color.copy(c.sunHigh).lerp(c.sunLow, low)
      this.sun.intensity = 3.2 * day * (1 - rain * 0.6)
      this.sun.position.copy(this.toward)
    } else {
      this.sun.color.copy(c.moon)
      this.sun.intensity = 0.55
      this.sun.position.set(-this.toward.x, 0.6, -this.toward.z).normalize()
    }
    this.sun.position.multiplyScalar(150).add(focus)
    this.target.position.copy(focus)
    this.sun.shadow.camera.updateProjectionMatrix()

    this.sky.color.copy(c.skyNight).lerp(c.skyDay, day)
    this.sky.groundColor.copy(c.groundNight).lerp(c.groundDay, day)
    this.sky.intensity = 0.9 + 0.5 * day

    this.fog.color.copy(c.fogNight).lerp(c.fogDay, day).lerp(c.fogDusk, low * day * 0.6)
    this.fog.far = 320 - rain * 180
    this.fog.near = 40 - rain * 25

    this.scene.environmentIntensity = 0.3 + 0.7 * day
    this.scene.backgroundIntensity = 0.12 + 0.88 * day
    if (this.computed) this.drawSky(this.computed, rain, now)
  }

  private drawSky(sky: Sky, rain: number, now: number) {
    const uniforms = sky.material.uniforms as unknown as SkyUniforms
    uniforms.sunPosition.value.copy(this.toward)
    uniforms.turbidity.value = 2 + rain * 8
    uniforms.rayleigh.value = 1.2
    if (uniforms.cloudCoverage) uniforms.cloudCoverage.value = 0.25 + rain * 0.6
    if (uniforms.time) uniforms.time.value = now / 1000
    if (this.toward.angleTo(this.drawnToward) < SKY_REDRAW_RADIANS) return
    // Reflections come from the computed sky; redrawn only when the sun has moved.
    this.drawnToward.copy(this.toward)
    this.scene.remove(sky)
    this.skyScene.add(sky)
    this.environment?.dispose()
    this.environment = this.pmrem.fromScene(this.skyScene, 0, 0.1, 5000)
    this.skyScene.remove(sky)
    this.scene.add(sky)
    this.scene.environment = this.environment.texture
  }

  dispose() {
    this.environment?.dispose()
    this.pmrem.dispose()
    this.hdri?.dispose()
    if (this.computed) {
      this.computed.geometry.dispose()
      this.computed.material.dispose()
    }
    this.scene.fog = null
  }
}
