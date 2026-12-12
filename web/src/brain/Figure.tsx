import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent } from 'react'
import type { Layout, WeightsFrame } from '../net/types'
import { useStore } from '../store'
import { prepare, readInks } from '../ui/canvas'
import { useSize } from '../ui/useSize'
import { drawLinks, drawLive, strongestChannel, type Channel } from './draw'
import { nodeName } from './explain'
import { linksOf, strongest, type Node, type Source } from './links'
import { orderNeurons } from './order'
import { makeScene, nodeAt, type Rosette } from './scene'

interface Props {
  layout: Layout
  weights: WeightsFrame
  source: Source
  channel: Channel
  focus: number | null
  onFocus: (neuron: number | null) => void
}

const ARROWS: Record<string, number> = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }

/** Senses, neurons and actions. Canvas for the drawing, real text for every label. */
export function Figure({ layout, weights, source, channel, focus, onFocus }: Props) {
  const box = useRef<HTMLDivElement>(null)
  const linkCanvas = useRef<HTMLCanvasElement>(null)
  const liveCanvas = useRef<HTMLCanvasElement>(null)
  const readout = useRef<HTMLSpanElement>(null)
  const { width } = useSize(box)
  const [hovered, setHovered] = useState<Node | null>(null)

  const order = useMemo(() => orderNeurons(weights, layout), [weights, layout])
  const scene = useMemo(() => (width > 0 ? makeScene(layout, order, width) : null), [layout, order, width])
  const pointed: Node | null = hovered ?? (focus === null ? null : { kind: 'neuron', index: focus })

  useEffect(() => {
    if (!scene || !linkCanvas.current) return
    const shown: Node | null = hovered ?? (focus === null ? null : { kind: 'neuron', index: focus })
    const pen = prepare(linkCanvas.current, scene.width, scene.height)
    if (!pen) return
    const sees = (sense: number) => !scene.rosette || channel < 0
      || sense < scene.rosette.sight.start || sense >= scene.rosette.sight.start + scene.rosette.sight.length
      || (sense - scene.rosette.sight.start) % scene.rosette.sight.channels.length === channel
    const links = shown ? linksOf(weights, source, shown) : strongest(weights, source, sees)
    drawLinks(pen, scene, links, readInks(linkCanvas.current), shown !== null)
  }, [scene, weights, source, channel, hovered, focus])

  // Activity goes straight from the store to the canvas, without React.
  useEffect(() => {
    const canvas = liveCanvas.current
    if (!scene || !canvas) return
    const inks = readInks(canvas)
    let lastText = 0
    const draw = () => {
      const { brain, creatures, selected } = useStore.getState()
      const pen = prepare(canvas, scene.width, scene.height)
      if (!pen) return
      const body = creatures?.list.find((c) => c.id === selected)
      const moves = layout.moves.length
      const chosen = body ? [body.move, moves + body.hand, moves + layout.hands.length + body.sound] : []
      const live = brain && brain.id === selected && brain.hidden.length === weights.hidden ? brain : null
      drawLive(pen, scene, { brain: live, chosen, channel, focus }, inks)
      const now = performance.now()
      if (readout.current && scene.rosette && now - lastText > 500) {
        lastText = now
        readout.current.textContent = strongestSight(scene.rosette, live?.inputs ?? null, layout)
      }
    }
    draw()
    return useStore.subscribe((now, before) => {
      if (now.brain !== before.brain || now.creatures !== before.creatures) draw()
    })
  }, [scene, layout, weights.hidden, channel, focus])

  const point = (event: PointerEvent<HTMLDivElement>) => {
    if (!scene || !box.current) return
    const bounds = box.current.getBoundingClientRect()
    const inputs = useStore.getState().brain?.inputs ?? null
    const channelAt = (direction: number, ring: number) => (channel >= 0 || !scene.rosette
      ? Math.max(0, channel) : strongestChannel(scene.rosette, inputs, direction, ring))
    const found = nodeAt(scene, event.clientX - bounds.left, event.clientY - bounds.top, channelAt)
    if (found?.kind !== hovered?.kind || found?.index !== hovered?.index) setHovered(found)
  }

  const step = (event: KeyboardEvent<HTMLButtonElement>, place: number) => {
    const move = ARROWS[event.key]
    if (!move) return
    event.preventDefault()
    const next = order[(place + move + order.length) % order.length]
    onFocus(next)
    box.current?.querySelector<HTMLButtonElement>(`[data-neuron="${next}"]`)?.focus()
  }

  return (
    <div className="figure-wrap">
      <div ref={box} className="figure" style={{ height: scene?.height ?? 0 }}
        onPointerMove={point} onPointerLeave={() => setHovered(null)}>
        <canvas ref={linkCanvas} className="figure-layer" aria-hidden="true" />
        <canvas ref={liveCanvas} className="figure-layer" aria-hidden="true" />
        {scene?.labels.map((label) => (
          <span key={label.key} className={label.heading ? 'figure-label heading' : 'figure-label'}
            style={{ left: label.x, top: label.y }}>{label.text}</span>
        ))}
        {scene && (
          <div role="group" aria-label="Neurons. Arrow keys move between them, Enter or a click explains one.">
            {order.map((neuron, place) => (
              <button key={neuron} type="button" className="figure-neuron" data-neuron={neuron}
                style={{ left: scene.neurons[neuron].x, top: scene.neurons[neuron].y }}
                aria-label={`Neuron ${neuron + 1}`} aria-pressed={focus === neuron}
                tabIndex={(focus ?? order[0]) === neuron ? 0 : -1}
                onClick={() => onFocus(focus === neuron ? null : neuron)} onKeyDown={(e) => step(e, place)} />
            ))}
          </div>
        )}
      </div>
      <p className="small figure-read">
        {pointed ? nodeName(pointed, layout) : 'Lines show the strongest connections. Point at a neuron, sense or action to see all of its own.'}
        {scene?.rosette && <span ref={readout} className="figure-sight" />}
      </p>
    </div>
  )
}

function strongestSight(rosette: Rosette, inputs: Float32Array | null, layout: Layout): string {
  if (!inputs) return ''
  let best = -1
  let most = 0.05
  for (let i = 0; i < rosette.sight.length; i++) {
    const value = Math.abs(inputs[rosette.sight.start + i])
    if (value > most) { most = value; best = rosette.sight.start + i }
  }
  return best < 0 ? 'It sees nothing much right now' : `Strongest sight: ${layout.senses[best]}`
}
