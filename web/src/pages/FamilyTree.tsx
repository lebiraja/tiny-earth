import { useEffect, useMemo, useRef, type KeyboardEvent, type PointerEvent } from 'react'
import type { Relative } from '../net/types'
import { prepare, readInks } from '../ui/canvas'
import { Icon } from '../ui/Icon'
import { nameOf } from '../ui/names'
import { useSize } from '../ui/useSize'
import { brainColour, lineOf, placeFamily, ROW_HEIGHT, type Placed } from './familyTree'

interface Props { people: Relative[]; focus: number | null; onFocus: (id: number) => void }
interface View { x: number; y: number; scale: number }

const NAMES_FROM = 0.7      // smaller than this, names would overlap
const DOT = 9

/** A pan and zoom tree on canvas. Drag or arrow keys to move, wheel or + and - to zoom. */
export function FamilyTree({ people, focus, onFocus }: Props) {
  const box = useRef<HTMLDivElement>(null)
  const canvas = useRef<HTMLCanvasElement>(null)
  const { width, height } = useSize(box)
  const placed = useMemo(() => placeFamily(people), [people])
  const line = useMemo(() => (focus === null ? null : lineOf(focus, people)), [focus, people])
  const view = useRef<View | null>(null)
  const drag = useRef<{ x: number; y: number; moved: boolean } | null>(null)

  const draw = () => {
    const element = canvas.current
    if (!element || width === 0 || !view.current) return
    const pen = prepare(element, width, height)
    if (!pen) return
    const inks = readInks(element)
    const { x, y, scale } = view.current
    const at = (p: Placed) => ({ px: width / 2 + (p.x - x) * scale, py: height / 2 + (p.y - y) * scale })

    pen.lineWidth = 1
    for (const child of placed.values()) {
      for (const parent of [child.person.mother, child.person.father]) {
        const from = placed.get(parent)
        if (!from) continue
        const inLine = line !== null && line.has(parent) && line.has(child.person.id)
        pen.strokeStyle = inLine ? inks.rust : inks.line
        pen.globalAlpha = line === null || inLine ? 1 : 0.35
        const a = at(from)
        const b = at(child)
        pen.beginPath()
        pen.moveTo(a.px, a.py)
        pen.bezierCurveTo(a.px, (a.py + b.py) / 2, b.px, (a.py + b.py) / 2, b.px, b.py)
        pen.stroke()
      }
    }

    const size = Math.max(3, DOT * Math.min(1.4, scale))
    pen.font = `13px ${inks.font}`
    pen.textAlign = 'center'
    for (const p of placed.values()) {
      const { px, py } = at(p)
      if (px < -40 || px > width + 40 || py < -40 || py > height + 40) continue
      pen.globalAlpha = line === null || line.has(p.person.id) ? 1 : 0.3
      pen.fillStyle = p.person.diedStep === null ? brainColour(p.person.brain) : inks.sheet
      pen.strokeStyle = p.person.id === focus ? inks.rust : brainColour(p.person.brain)
      pen.lineWidth = p.person.id === focus ? 3 : 1.5
      pen.beginPath()
      // Circles for females, squares for males. The dead are drawn hollow.
      if (p.person.female) pen.arc(px, py, size / 2, 0, 2 * Math.PI)
      else pen.rect(px - size / 2, py - size / 2, size, size)
      pen.fill()
      pen.stroke()
      if (scale >= NAMES_FROM) {
        pen.fillStyle = inks.ink
        pen.fillText(nameOf(p.person.id, p.person.mother), px, py + size / 2 + 16)
      }
    }
    pen.globalAlpha = 1
  }

  // Start with the newest generations in sight.
  useEffect(() => {
    if (width === 0 || view.current || placed.size === 0) return
    const ys = [...placed.values()].map((p) => p.y)
    const bottom = Math.max(...ys)
    const top = Math.max(Math.min(...ys), bottom - 4 * ROW_HEIGHT)
    view.current = { x: 0, y: (top + bottom) / 2, scale: 1 }
  })
  useEffect(draw)

  // Keep the chosen one in sight when chosen from the list or by search.
  useEffect(() => {
    const p = focus === null ? undefined : placed.get(focus)
    if (p && view.current) {
      view.current = { ...view.current, x: p.x, y: p.y, scale: Math.max(view.current.scale, NAMES_FROM) }
      draw()
    }
  }, [focus])

  const change = (next: Partial<View>) => {
    if (!view.current) return
    const scale = Math.min(3, Math.max(0.08, next.scale ?? view.current.scale))
    view.current = { ...view.current, ...next, scale }
    draw()
  }

  const down = (event: PointerEvent<HTMLCanvasElement>) => {
    event.currentTarget.setPointerCapture(event.pointerId)
    drag.current = { x: event.clientX, y: event.clientY, moved: false }
  }
  const move = (event: PointerEvent<HTMLCanvasElement>) => {
    const from = drag.current
    if (!from || !view.current) return
    const dx = event.clientX - from.x
    const dy = event.clientY - from.y
    if (Math.abs(dx) + Math.abs(dy) > 3) from.moved = true
    if (!from.moved) return
    change({ x: view.current.x - dx / view.current.scale, y: view.current.y - dy / view.current.scale })
    drag.current = { x: event.clientX, y: event.clientY, moved: true }
  }
  const up = (event: PointerEvent<HTMLCanvasElement>) => {
    const from = drag.current
    drag.current = null
    if (!from || from.moved || !view.current) return
    const bounds = event.currentTarget.getBoundingClientRect()
    const x = view.current.x + (event.clientX - bounds.left - width / 2) / view.current.scale
    const y = view.current.y + (event.clientY - bounds.top - height / 2) / view.current.scale
    const reach = DOT / view.current.scale + 4
    const hit = [...placed.values()].find((p) => Math.abs(p.x - x) < reach && Math.abs(p.y - y) < reach)
    if (hit) onFocus(hit.person.id)
  }
  // React listens to the wheel passively, and the page must not scroll while zooming.
  useEffect(() => {
    const element = canvas.current
    if (!element) return
    const wheel = (event: WheelEvent) => {
      event.preventDefault()
      if (view.current) change({ scale: view.current.scale * (event.deltaY < 0 ? 1.15 : 1 / 1.15) })
    }
    element.addEventListener('wheel', wheel, { passive: false })
    return () => element.removeEventListener('wheel', wheel)
  })
  const press = (event: KeyboardEvent<HTMLCanvasElement>) => {
    if (!view.current) return
    const step = 60 / view.current.scale
    const moves: Record<string, Partial<View>> = {
      ArrowLeft: { x: view.current.x - step }, ArrowRight: { x: view.current.x + step },
      ArrowUp: { y: view.current.y - step }, ArrowDown: { y: view.current.y + step },
      '+': { scale: view.current.scale * 1.25 }, '=': { scale: view.current.scale * 1.25 },
      '-': { scale: view.current.scale / 1.25 },
    }
    const next = moves[event.key]
    if (!next) return
    event.preventDefault()
    change(next)
  }
  const zoom = (factor: number) => view.current && change({ scale: view.current.scale * factor })

  return (
    <div className="tree" ref={box}>
      <canvas ref={canvas} tabIndex={0} role="img"
        aria-label={`Family tree of ${people.length} individuals. Arrow keys move, plus and minus zoom. Use the search to choose someone.`}
        onPointerDown={down} onPointerMove={move} onPointerUp={up} onPointerCancel={() => { drag.current = null }}
        onKeyDown={press} />
      <div className="tree-zoom">
        <button type="button" className="button bare" aria-label="Zoom in" onClick={() => zoom(1.25)}><Icon name="plus" /></button>
        <button type="button" className="button bare" aria-label="Zoom out" onClick={() => zoom(0.8)}><Icon name="minus" /></button>
      </div>
    </div>
  )
}
