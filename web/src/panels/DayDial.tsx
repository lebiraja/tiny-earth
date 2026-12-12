import { useStore } from '../store'
import { clockWords } from '../ui/time'

const CENTRE = 14
const PATH = 9

/** The sun crosses the upper half from east to west, the moon does the same at night. */
export function DayDial() {
  const clock = useStore((s) => (s.status ? Math.floor(s.status.clock * 4) / 4 : null))
  const sunUp = useStore((s) => (s.fields ? s.fields.sunHeight > 0 : null))
  if (clock === null) return null

  const day = sunUp ?? (clock >= 6 && clock < 18)
  const sinceRise = (day ? clock - 6 : clock - 18 + 24) % 12
  const angle = (sinceRise / 12) * Math.PI
  const x = CENTRE - PATH * Math.cos(angle)
  const y = CENTRE + 4 - PATH * Math.sin(angle)

  return (
    <span className="dial">
      <svg viewBox="0 0 28 28" width="28" height="28" role="img" aria-label={day ? 'Daytime' : 'Night'}>
        <path className="dial-path" d={`M${CENTRE - PATH} ${CENTRE + 4}a${PATH} ${PATH} 0 0 1 ${2 * PATH} 0`} />
        <path className="dial-ground" d="M2 18.5h24" />
        {day
          ? <circle className="dial-sun" cx={x} cy={y} r="3.5" />
          : <path className="dial-moon" d={`M${x + 1} ${y - 3.5}a3.5 3.5 0 1 0 2.5 5.5a3 3 0 0 1-2.5-5.5z`} />}
      </svg>
      <span className="number">{clockWords(clock)}</span>
    </span>
  )
}
