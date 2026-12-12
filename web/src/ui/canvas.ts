/** Sharp on any screen: backing pixels follow devicePixelRatio, drawing stays in CSS pixels. */
export function prepare(canvas: HTMLCanvasElement, width: number, height: number): CanvasRenderingContext2D | null {
  const ratio = window.devicePixelRatio || 1
  const w = Math.round(width * ratio)
  const h = Math.round(height * ratio)
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w
    canvas.height = h
  }
  const pen = canvas.getContext('2d')
  if (!pen) return null
  pen.setTransform(ratio, 0, 0, ratio, 0, 0)
  pen.clearRect(0, 0, width, height)
  return pen
}

const NAMES = ['sheet', 'sunk', 'line', 'ink', 'ink-2', 'ink-3', 'rust', 'for', 'against'] as const
export type Inks = Record<(typeof NAMES)[number], string> & { font: string }

/** Canvas cannot read CSS variables by itself. */
export function readInks(element: Element): Inks {
  const style = getComputedStyle(element)
  const token = (name: string) => style.getPropertyValue(`--${name}`).trim()
  const inks = Object.fromEntries(NAMES.map((name) => [name, token(name)])) as Record<(typeof NAMES)[number], string>
  return { ...inks, font: token('font') }
}
