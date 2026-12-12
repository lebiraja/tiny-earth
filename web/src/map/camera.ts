// Where the flat map looks: a centre in cells and a scale in CSS pixels per cell, kept within limits so the
// map cannot be lost. Moves ease towards their goal; dragging moves at once.
import type { OrthographicCamera } from 'three'

const MOST_PIXELS_PER_CELL = 72
const EASE_PER_SECOND = 9

export class FlatCamera {
  col = 0
  row = 0
  scale = 1
  width = 1
  height = 1
  size = 1
  private goal = { col: 0, row: 0, scale: 1 }
  private placed = false

  resize(width: number, height: number) {
    this.width = Math.max(1, width)
    this.height = Math.max(1, height)
    this.keepInside()
  }

  setWorld(size: number) {
    if (size === this.size && this.placed) return
    this.size = size
    this.placed = true
    this.whole()
    this.jump()
  }

  /** The scale at which the whole world fits, with a margin for the border. */
  fitScale(): number {
    return Math.min(this.width, this.height) / (this.size * 1.1)
  }

  whole() {
    this.goal = { col: this.size / 2, row: this.size / 2, scale: this.fitScale() }
  }

  /** Zooms by `factor`, keeping the cell under the screen point (x, y) where it is. */
  zoomAt(factor: number, x = this.width / 2, y = this.height / 2) {
    const [col, row] = this.toCell(x, y, this.goal)
    const scale = this.limitScale(this.goal.scale * factor)
    this.goal = {
      scale,
      col: col - (x - this.width / 2) / scale,
      row: row - (y - this.height / 2) / scale,
    }
    this.keepInside()
  }

  /** Moves by screen pixels, at once. */
  panBy(dx: number, dy: number) {
    this.goal.col -= dx / this.goal.scale
    this.goal.row -= dy / this.goal.scale
    this.keepInside()
    this.col = this.goal.col
    this.row = this.goal.row
  }

  /** Eases towards (col, row), and zooms in to at least `scale`. */
  lookAt(col: number, row: number, scale = this.goal.scale) {
    this.goal = { col, row, scale: this.limitScale(scale) }
    this.keepInside()
  }

  jump() {
    this.col = this.goal.col
    this.row = this.goal.row
    this.scale = this.goal.scale
  }

  /** Advances the easing. Returns whether the view still moves. */
  step(seconds: number): boolean {
    const t = 1 - Math.exp(-seconds * EASE_PER_SECOND)
    this.col += (this.goal.col - this.col) * t
    this.row += (this.goal.row - this.row) * t
    this.scale *= (this.goal.scale / this.scale) ** t
    const still = Math.abs(this.goal.col - this.col) * this.scale < 0.05
      && Math.abs(this.goal.row - this.row) * this.scale < 0.05
      && Math.abs(this.goal.scale / this.scale - 1) < 1e-4
    if (still) this.jump()
    return !still
  }

  toCell(x: number, y: number, at: { col: number; row: number; scale: number } = this): [number, number] {
    return [at.col + (x - this.width / 2) / at.scale, at.row + (y - this.height / 2) / at.scale]
  }

  /** World x is the column, world y the row upside down. */
  apply(camera: OrthographicCamera) {
    const halfWidth = this.width / 2 / this.scale
    const halfHeight = this.height / 2 / this.scale
    camera.left = -halfWidth
    camera.right = halfWidth
    camera.top = halfHeight
    camera.bottom = -halfHeight
    camera.position.set(this.col, -this.row, 10)
    camera.updateProjectionMatrix()
  }

  private limitScale(scale: number): number {
    return Math.min(MOST_PIXELS_PER_CELL, Math.max(this.fitScale() * 0.8, scale))
  }

  /** The centre may go to the edge of the world, never beyond. */
  private keepInside() {
    this.goal.scale = this.limitScale(this.goal.scale)
    this.goal.col = Math.min(this.size, Math.max(0, this.goal.col))
    this.goal.row = Math.min(this.size, Math.max(0, this.goal.row))
  }
}
