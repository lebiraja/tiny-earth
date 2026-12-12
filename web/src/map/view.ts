// What the stage asks of a view, flat or tilted. Screen positions are CSS pixels from the top left.
import type { WebGLRenderer } from 'three'

export interface MapView {
  /** False when the view moves itself under the pointer (orbit controls); then pointers only pick. */
  readonly drags: boolean
  /** Highest device pixel ratio worth drawing at; the 3D view is heavier and stops lower. */
  readonly maxPixelRatio: number
  resize(width: number, height: number): void
  /** Draws one frame. `seconds` since the last one, for easing. */
  render(renderer: WebGLRenderer, now: number, seconds: number): void
  zoom(factor: number, x?: number, y?: number): void
  whole(): void
  /** Keeps (col, row) in view, easing towards it. */
  follow(col: number, row: number): void
  /** The creature drawn nearest to a screen point, or null. */
  pick(x: number, y: number): number | null
  /** Moves the view by screen pixels, for keys and dragging. */
  pan(dx: number, dy: number): void
  /** Called when the view comes on screen or leaves it. */
  activate(on: boolean): void
  dispose(): void
}
