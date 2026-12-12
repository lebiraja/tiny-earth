import { useEffect, useRef } from 'react'
import { drawPortrait } from '../map/markers'
import type { CreatureDetail } from '../net/types'
import { kindOf, lookOf } from './words'

type Drawn = Pick<CreatureDetail, 'species' | 'female' | 'stage' | 'hand' | 'held'>

/** The same figure as on the map, larger. drawPortrait sizes the canvas from its CSS size in ui.css. */
export function Portrait({ creature }: { creature: Drawn }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const { species, female, stage, hand } = creature
  const heldLook = lookOf(creature.held?.origin)
  useEffect(() => {
    if (canvas.current) drawPortrait(canvas.current, { species, female, stage, hand, heldLook })
  }, [species, female, stage, hand, heldLook])
  return <canvas ref={canvas} className="portrait" width={88} height={88} role="img" aria-label={kindOf(creature)} />
}
