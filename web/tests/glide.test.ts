import { describe, expect, it } from 'vitest'
import { LONGEST_GLIDE, glide, jumped, progress } from '../src/map/glide'

describe('gliding between creature frames', () => {
  it('starts at the previous frame when the current one arrives and ends one interval later', () => {
    expect(progress(1000, 1050, 1050)).toBe(0)
    expect(progress(1000, 1050, 1075)).toBe(0.5)
    expect(progress(1000, 1050, 1100)).toBe(1)
    expect(progress(1000, 1050, 5000)).toBe(1)
  })

  it('never glides longer than the longest glide, even after a pause', () => {
    expect(progress(0, 10000, 10000 + LONGEST_GLIDE / 2)).toBe(0.5)
  })

  it('shows the current frame when the two came at once or out of order', () => {
    expect(progress(500, 500, 500)).toBe(1)
    expect(progress(600, 500, 550)).toBe(1)
  })

  it('moves in a straight line', () => {
    expect(glide(10, 14, 0)).toBe(10)
    expect(glide(10, 14, 0.25)).toBe(11)
    expect(glide(10, 14, 1)).toBe(14)
  })

  it('treats more than three cells in one frame as a jump', () => {
    expect(jumped(5, 5, 6, 6)).toBe(false)
    expect(jumped(5, 5, 5, 8)).toBe(false)
    expect(jumped(5, 5, 5, 9)).toBe(true)
    expect(jumped(0, 0, 3, 3)).toBe(true)
  })
})
