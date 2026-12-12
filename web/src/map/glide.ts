// Smooth motion between two creature frames. Pure, so it is tested on its own.

/** Farther than this many cells in one frame is not a walk but a jump (a new moment, a birth slot reused). */
export const JUMP = 3
/** Longest glide. When frames stop (pause, a slow server) creatures still arrive within this. */
export const LONGEST_GLIDE = 600

/**
 * How far along the way from the previous frame to the current one we should draw, 0..1.
 * Each frame is shown one frame late, so the glide fills the time until the next one comes.
 */
export function progress(previousAt: number, currentAt: number, now: number): number {
  const span = Math.min(LONGEST_GLIDE, currentAt - previousAt)
  if (!(span > 0)) return 1
  return Math.min(1, Math.max(0, (now - currentAt) / span))
}

/** One coordinate along the way. A jump is drawn at its end, never as a slide across the map. */
export function glide(from: number, to: number, t: number): number {
  return from + (to - from) * t
}

export function jumped(fromRow: number, fromCol: number, toRow: number, toCol: number): boolean {
  return Math.hypot(toRow - fromRow, toCol - fromCol) > JUMP
}
