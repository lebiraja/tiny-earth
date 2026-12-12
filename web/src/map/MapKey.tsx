import { FIGURES, GROUND } from './palette'
import './map.css'

const ROWS = [
  { name: 'Grazer', colour: FIGURES.grazer.mark, shape: 'dot' },
  { name: 'Predator', colour: FIGURES.predator.mark, shape: 'dot' },
  { name: 'Human', colour: FIGURES.human.mark, shape: 'dot' },
  { name: 'Chosen', colour: GROUND.rust, shape: 'ring' },
  { name: 'Water', colour: GROUND.water, shape: 'swatch' },
] as const

/** What the marks on the map mean. Folds away to its title. */
export function MapKey() {
  return (
    <details className="map-legend" open>
      <summary>Key</summary>
      <ul>
        {ROWS.map(({ name, colour, shape }) => (
          <li key={name}>
            <span className={`map-legend-mark ${shape}`} style={{ color: colour }} aria-hidden="true" />
            {name}
          </li>
        ))}
      </ul>
    </details>
  )
}
