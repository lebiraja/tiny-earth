// Pointer, wheel and keys on the map canvas. Keys work only while the map has focus.
import type { MapView } from './view'

const CLICK_SLOP = 5
const KEY_PAN = 80
const KEY_ZOOM = 1.4

export interface InputHandlers {
  view: () => MapView
  pick: (id: number | null) => void
  moved: () => void              // the viewer moved the map by hand, so following stops
  toggleFollow: () => void
}

export function listen(canvas: HTMLCanvasElement, { view, pick, moved, toggleFollow }: InputHandlers): () => void {
  const pointers = new Map<number, { x: number; y: number }>()
  let travel = 0
  let spread = 0

  const local = (event: { clientX: number; clientY: number }) => {
    const box = canvas.getBoundingClientRect()
    return { x: event.clientX - box.left, y: event.clientY - box.top }
  }
  const middle = () => {
    const [a, b] = [...pointers.values()]
    return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, spread: Math.hypot(a.x - b.x, a.y - b.y) }
  }

  const down = (event: PointerEvent) => {
    canvas.setPointerCapture(event.pointerId)
    pointers.set(event.pointerId, local(event))
    if (pointers.size === 1) travel = 0
    if (pointers.size === 2) spread = middle().spread
  }

  const move = (event: PointerEvent) => {
    const before = pointers.get(event.pointerId)
    if (!before) return
    const now = local(event)
    travel += Math.hypot(now.x - before.x, now.y - before.y)
    const current = view()
    if (pointers.size === 1 && current.drags) {
      if (travel > CLICK_SLOP) {
        current.pan(now.x - before.x, now.y - before.y)
        moved()
      }
    } else if (pointers.size === 2 && current.drags) {
      const was = middle()
      pointers.set(event.pointerId, now)
      const is = middle()
      current.pan((is.x - was.x), (is.y - was.y))
      if (spread > 0) current.zoom(is.spread / spread, is.x, is.y)
      spread = is.spread
      moved()
      return
    }
    pointers.set(event.pointerId, now)
  }

  const up = (event: PointerEvent) => {
    const was = pointers.get(event.pointerId)
    pointers.delete(event.pointerId)
    if (!was || pointers.size > 0 || travel > CLICK_SLOP || event.type === 'pointercancel') return
    pick(view().pick(was.x, was.y))
  }

  const wheel = (event: WheelEvent) => {
    if (!view().drags) return
    event.preventDefault()
    const lines = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? 400 : 1
    const { x, y } = local(event)
    view().zoom(Math.exp(-event.deltaY * lines * 0.0015), x, y)
  }

  const double = (event: MouseEvent) => {
    const { x, y } = local(event)
    view().zoom(2, x, y)
  }

  const key = (event: KeyboardEvent) => {
    if (event.altKey || event.ctrlKey || event.metaKey) return
    const current = view()
    const pans: Record<string, [number, number]> = {
      ArrowLeft: [KEY_PAN, 0], ArrowRight: [-KEY_PAN, 0], ArrowUp: [0, KEY_PAN], ArrowDown: [0, -KEY_PAN],
    }
    if (event.key in pans) {
      current.pan(...pans[event.key])
      moved()
    } else if (event.key === '+' || event.key === '=') current.zoom(KEY_ZOOM)
    else if (event.key === '-' || event.key === '_') current.zoom(1 / KEY_ZOOM)
    else if (event.key === '0' || event.key === 'Home') current.whole()
    else if (event.key === 'f') toggleFollow()
    else if (event.key === 'Escape') pick(null)
    else return
    event.preventDefault()
  }

  canvas.addEventListener('pointerdown', down)
  canvas.addEventListener('pointermove', move)
  canvas.addEventListener('pointerup', up)
  canvas.addEventListener('pointercancel', up)
  canvas.addEventListener('wheel', wheel, { passive: false })
  canvas.addEventListener('dblclick', double)
  canvas.addEventListener('keydown', key)
  return () => {
    canvas.removeEventListener('pointerdown', down)
    canvas.removeEventListener('pointermove', move)
    canvas.removeEventListener('pointerup', up)
    canvas.removeEventListener('pointercancel', up)
    canvas.removeEventListener('wheel', wheel)
    canvas.removeEventListener('dblclick', double)
    canvas.removeEventListener('keydown', key)
  }
}
