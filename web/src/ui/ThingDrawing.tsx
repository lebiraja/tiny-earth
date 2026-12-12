import { useId } from 'react'
import { THINGS } from '../map/palette'
import { madeOf, thingWords, type Shape } from './words'

interface Props {
  shape: Shape
  origin: number[]
  materials: string[]
  width?: number
}

const HEIGHT = 72

/**
 * A field sketch worked out from an object's properties: length sets how long it is, mass how thick,
 * sharpness how pointed, flexibility how curved. Each material has its paint and its own hatching.
 */
export function ThingDrawing({ shape, origin, materials, width = 160 }: Props) {
  const clip = useId()
  const { length = 0.3, mass = 1, sharpness = 0, flexibility = 0 } = shape
  const span = 36 + (width - 52) * Math.min(1, Math.sqrt(Math.max(0, length) / 4))
  const thick = Math.min(40, 8 + 12 * Math.cbrt(Math.max(0, mass) / Math.max(0.1, length)))
  const left = (width - span) / 2
  const right = left + span
  const middle = HEIGHT / 2
  const top = middle - thick / 2
  const bottom = middle + thick / 2
  const bend = flexibility * 14
  const shoulder = right - span * 0.3 * sharpness - 4

  const outline = [
    `M${left} ${middle}`,
    `Q${left} ${top} ${left + thick / 2} ${top}`,
    `Q${left + span / 2} ${top - bend} ${shoulder} ${top}`,
    `Q${right} ${sharpness > 0.4 ? middle : top} ${right} ${middle}`,
    `Q${right} ${sharpness > 0.4 ? middle : bottom} ${shoulder} ${bottom}`,
    `Q${left + span / 2} ${bottom - bend} ${left + thick / 2} ${bottom}`,
    `Q${left} ${bottom} ${left} ${middle}z`,
  ].join('')

  return (
    <svg className="sketch" viewBox={`0 0 ${width} ${HEIGHT}`} width={width} height={HEIGHT} role="img"
      aria-label={`Sketch: ${thingWords(shape)}, made of ${madeOf(origin, materials)}`}>
      <clipPath id={clip}><path d={outline} /></clipPath>
      <g clipPath={`url(#${clip})`}>
        {partsOf(origin).map(({ material, from, to }) => (
          <g key={material}>
            <rect x={left + span * from} y="0" width={span * (to - from)} height={HEIGHT} fill={THINGS[material]} />
            <path className="sketch-grain"
              d={grain(material, left + span * from + 6, left + span * to - 6, middle - bend / 2, thick / 4)} />
          </g>
        ))}
      </g>
      <path className="sketch-outline" d={outline} />
    </svg>
  )
}

/** Each material's stretch of the object, as shares of its length. Traces under a tenth are left out. */
function partsOf(origin: number[]) {
  const large = origin.map((share, material) => ({ share, material })).filter(({ share }) => share >= 0.1)
  const total = large.reduce((sum, { share }) => sum + share, 0)
  let at = 0
  return large.map(({ share, material }) => {
    const from = at
    at += share / total
    return { material, from, to: at }
  })
}

/** Stone, wood, fibre, bone, hide, meat: in the order of layout.ORIGINS. */
function grain(material: number, from: number, to: number, y: number, t: number): string {
  if (to <= from) return ''
  const xs = Array.from({ length: Math.floor((to - from) / 8) + 1 }, (_, i) => from + i * 8)
  switch (material) {
    case 0: return xs.filter((_, i) => i % 2 === 0).map((x) => `M${x} ${y - t}l5 ${t}l-3 ${t}`).join('')
    case 1: return [-t, 0, t].map((dy) => `M${from} ${y + dy}H${to}`).join('')
    case 2: return xs.map((x, i) => `M${x} ${y + (i % 2 ? t : -t)}q4 ${-t} 8 0`).join('')
    case 3: return `M${from} ${y}H${to}`
    case 4: return xs.map((x, i) => `M${x} ${y + (i % 2 ? t : -t)}h2`).join('')
    default: return xs.map((x) => `M${x} ${y - t}q4 ${t} 0 ${2 * t}`).join('')
  }
}
