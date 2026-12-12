// Owns the renderer and the frame loop, feeds the store into the GPU, and switches between the flat and
// the tilted view. Nothing here goes through React, so a frame never causes a re-render.
import { WebGLRenderer } from 'three'
import { useStore } from '../store'
import type { Store } from '../store'
import { offerActions } from './actions'
import { FlatView } from './flat'
import { listen } from './input'
import { Shared } from './shared'
import type { MapView } from './view'

const LONGEST_FRAME = 0.1

export class NoWebGL extends Error {}

export class Stage {
  readonly canvas = document.createElement('canvas')
  private readonly renderer: WebGLRenderer
  private readonly shared: Shared
  private readonly flat: FlatView
  private tilted: MapView | null = null
  private view: MapView
  private frame = 0
  private last = 0
  private width = 1
  private height = 1
  private stopped = false
  private readonly motion = window.matchMedia('(prefers-reduced-motion: reduce)')
  private readonly cleanups: (() => void)[] = []

  constructor(host: HTMLElement) {
    this.canvas.className = 'world-map-canvas'
    this.canvas.tabIndex = 0
    this.canvas.setAttribute('role', 'application')
    this.canvas.setAttribute('aria-roledescription', 'map')
    this.canvas.setAttribute('aria-label',
      'Map of the world. Click a creature to choose it. Drag or use the arrow keys to move, '
      + 'the wheel or plus and minus to zoom, 0 for the whole world, F to follow the chosen one, Escape to let go.')
    if (!this.canvas.getContext('webgl2', { antialias: true, powerPreference: 'high-performance' })) {
      throw new NoWebGL('This browser cannot draw WebGL2')
    }
    this.renderer = new WebGLRenderer({ canvas: this.canvas, antialias: true, powerPreference: 'high-performance' })
    host.append(this.canvas)
    this.shared = new Shared()
    this.flat = new FlatView(this.shared)
    this.view = this.flat

    const observer = new ResizeObserver(([entry]) => this.resize(entry.contentRect.width, entry.contentRect.height))
    observer.observe(host)
    const visibility = () => (document.hidden ? this.pause() : this.play())
    document.addEventListener('visibilitychange', visibility)
    const stopListening = listen(this.canvas, {
      view: () => this.view,
      pick: (id) => useStore.getState().select(id),
      moved: () => {
        if (useStore.getState().follow) useStore.getState().set({ follow: false })
      },
      toggleFollow: () => {
        const { follow, selected, set } = useStore.getState()
        set({ follow: !follow && selected !== null })
      },
    })
    this.cleanups.push(
      () => observer.disconnect(),
      () => document.removeEventListener('visibilitychange', visibility),
      stopListening,
      useStore.subscribe((state, before) => this.read(state, before)),
      offerActions({ zoom: (factor) => this.view.zoom(factor), whole: () => this.view.whole() }),
    )
    const box = host.getBoundingClientRect()
    this.resize(box.width, box.height)
    this.read(useStore.getState(), null)
    this.play()
  }

  private read(state: Store, before: Store | null) {
    const { world, crowd, things } = this.shared
    if (state.land && state.land !== before?.land) world.setLand(state.land)
    if (state.fields && state.fields !== before?.fields) world.setFields(state.fields, performance.now())
    if (state.status && state.status !== before?.status) world.setStatus(state.status)
    if (state.creatures !== before?.creatures) crowd.load(state.previous, state.creatures)
    if (state.objects !== before?.objects) things.load(state.objects)
    if (state.view !== before?.view) void this.show(state.view)
  }

  private async show(kind: '2d' | '3d') {
    if (kind === '3d' && !this.tilted) {
      const { TiltedView } = await import('./view3d')
      if (this.stopped || this.tilted) return
      this.tilted = new TiltedView(this.shared, this.renderer)
      this.tilted.resize(this.width, this.height)
    }
    // The store may have changed again while the 3D code was loading.
    const next = useStore.getState().view === '3d' && this.tilted ? this.tilted : this.flat
    if (next === this.view) return
    this.view.activate(false)
    next.activate(true)
    this.view = next
    this.resize(this.width, this.height)
  }

  private resize(width: number, height: number) {
    this.width = Math.max(1, width)
    this.height = Math.max(1, height)
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, this.view.maxPixelRatio))
    this.renderer.setSize(this.width, this.height, false)
    this.flat.resize(this.width, this.height)
    this.tilted?.resize(this.width, this.height)
  }

  private readonly tick = (now: number) => {
    this.frame = requestAnimationFrame(this.tick)
    const seconds = Math.min(LONGEST_FRAME, (now - this.last) / 1000)
    this.last = now
    const { selected, follow } = useStore.getState()
    this.shared.world.tick(now, seconds, !this.motion.matches)
    this.shared.crowd.update(now, selected)
    const chosen = follow ? this.shared.crowd.find(selected) : -1
    if (chosen >= 0) this.view.follow(this.shared.crowd.x[chosen], this.shared.crowd.y[chosen])
    this.view.render(this.renderer, now, seconds)
  }

  private play() {
    if (this.stopped || this.frame !== 0 || document.hidden) return
    this.last = performance.now()
    this.frame = requestAnimationFrame(this.tick)
  }

  private pause() {
    cancelAnimationFrame(this.frame)
    this.frame = 0
  }

  dispose() {
    this.stopped = true
    this.pause()
    this.cleanups.forEach((cleanup) => cleanup())
    this.flat.dispose()
    this.tilted?.dispose()
    this.shared.dispose()
    this.renderer.dispose()
    this.renderer.forceContextLoss()
    this.canvas.remove()
  }
}
