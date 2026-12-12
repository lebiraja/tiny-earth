import { useStore, type Page } from '../store'
import { dayWords } from '../ui/time'
import { capital, count, PLURALS, SPECIES_COLOURS } from '../ui/words'
import { DayDial } from './DayDial'
import { RunPicker } from './RunPicker'

const PAGES: { id: Page; text: string }[] = [
  { id: 'map', text: 'Map' },
  { id: 'family', text: 'Family' },
  { id: 'discoveries', text: 'Discoveries' },
  { id: 'worlds', text: 'Worlds' },
  { id: 'lab', text: 'Lab' },
]

export function TopStrip() {
  return (
    <header className="top">
      <div className="top-world">
        <WorldName />
        <RunPicker />
      </div>
      <Conditions />
      <Navigation />
    </header>
  )
}

function WorldName() {
  const world = useStore((s) => s.status?.world ?? null)
  const worlds = useStore((s) => s.status?.worlds ?? 0)
  if (world === null) return <h1>Tiny Earth</h1>
  return <h1>World {world + 1}{worlds > 1 && <span className="top-of"> of {worlds}</span>}</h1>
}

function Conditions() {
  const date = useStore((s) => s.status && dayWords(s.status.step, s.layout))
  const weather = useStore((s) => s.status && `${capital(s.status.weather)}, ${Math.round(s.status.air)} °C`)
  if (!weather) return <div className="top-now" />
  return (
    <div className="top-now">
      <span className="number">{date}</span>
      <DayDial />
      <span className="number">{weather}</span>
      <Populations />
    </div>
  )
}

function Populations() {
  const grazers = useStore((s) => s.status?.population[0] ?? 0)
  const predators = useStore((s) => s.status?.population[1] ?? 0)
  const humans = useStore((s) => s.status?.population[2] ?? 0)
  return (
    <ul className="top-counts" aria-label="Alive now">
      {[grazers, predators, humans].map((n, i) => (
        <li key={PLURALS[i]} style={{ color: SPECIES_COLOURS[i] }}>
          <strong className="number">{count(n)}</strong> {PLURALS[i].toLowerCase()}
        </li>
      ))}
    </ul>
  )
}

function Navigation() {
  const page = useStore((s) => s.page)
  return (
    <nav className="top-pages" aria-label="Pages">
      {PAGES.map(({ id, text }) => (
        <a key={id} href={`#${id}`} aria-current={id === page ? 'page' : undefined}>{text}</a>
      ))}
    </nav>
  )
}
