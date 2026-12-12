import { useMemo, useState } from 'react'
import type { Relative, Species } from '../net/types'
import { useStore } from '../store'
import { Choices } from '../ui/Choices'
import { Empty, Fetch } from '../ui/Fetch'
import { findCreature, isAlive } from '../ui/findCreature'
import { nameOf } from '../ui/names'
import { dateWords } from '../ui/time'
import { useFamily } from '../ui/useNames'
import { capital, PLURALS } from '../ui/words'
import { FamilyTree } from './FamilyTree'
import './pages.css'

const KINDS = PLURALS.map((text, value) => ({ value: value as Species, text }))
const MOST_FOUND = 12

export function FamilyPage() {
  const [species, setSpecies] = useState<Species>(2)
  const [focus, setFocus] = useState<number | null>(null)
  const family = useFamily(species)

  return (
    <div className="page">
      <header className="page-head">
        <h1>Family</h1>
        <p>Who descends from whom. Rows are generations. Colour shows how alike the brains they were born with
          are, so a family with similar wiring shares a colour. Circles are female, squares male, hollow ones have died.</p>
        <Choices name="family-species" label="Species" options={KINDS} value={species}
          onChange={(value) => { setSpecies(value); setFocus(null) }} />
      </header>
      <Fetch from={family} what="the family records">
        {(people) => people.length === 0
          ? <Empty title="No one has been born here yet">The tree grows from the first birth on.</Empty>
          : (
            <div className="family">
              <FamilyTree people={people} focus={focus} onFocus={setFocus} />
              <aside className="family-side">
                <Search people={people} onFocus={setFocus} />
                {focus !== null && <Person people={people} id={focus} onFocus={setFocus} />}
              </aside>
            </div>
          )}
      </Fetch>
    </div>
  )
}

function Search({ people, onFocus }: { people: Relative[]; onFocus: (id: number) => void }) {
  const [text, setText] = useState('')
  const found = useMemo(() => {
    const wanted = text.trim().toLowerCase()
    if (!wanted) return []
    return people
      .filter((p) => nameOf(p.id, p.mother).toLowerCase().startsWith(wanted) || String(p.id) === wanted)
      .slice(0, MOST_FOUND)
  }, [people, text])

  return (
    <div className="search">
      <label>
        Find by name or number
        <input type="search" value={text} onChange={(e) => setText(e.target.value)} />
      </label>
      {text.trim() && (found.length === 0 ? <p className="quiet">No one by that name</p> : (
        <ul className="people">
          {found.map((p) => (
            <li key={p.id}>
              <button type="button" className="link name" onClick={() => onFocus(p.id)}>{nameOf(p.id, p.mother)}</button>
              <span className="small"> generation {p.generation}</span>
            </li>
          ))}
        </ul>
      ))}
    </div>
  )
}

function Person({ people, id, onFocus }: { people: Relative[]; id: number; onFocus: (id: number) => void }) {
  const layout = useStore((s) => s.layout)
  const go = useStore((s) => s.go)
  const byId = useMemo(() => new Map(people.map((p) => [p.id, p])), [people])
  const person = byId.get(id)
  if (!person) return null

  const name = (other: number) => {
    const known = byId.get(other)
    return known ? nameOf(other, known.mother) : `Number ${other}`
  }
  const link = (other: number) => (byId.has(other)
    ? <button type="button" className="link name" onClick={() => onFocus(other)}>{name(other)}</button>
    : <span>{other < 0 ? 'Unknown' : name(other)}</span>)
  const children = people.filter((p) => p.mother === id || p.father === id)
  const alive = person.diedStep === null && isAlive(id)

  return (
    <section className="person">
      <h2 className="name">{name(id)}</h2>
      <p>{person.female ? 'Female' : 'Male'}, generation {person.generation}, number {id}</p>
      <dl className="facts">
        <div><dt>Born</dt><dd>{capital(dateWords(person.bornStep, layout))}</dd></div>
        {person.diedStep !== null && (
          <div><dt>Died</dt><dd>{capital(dateWords(person.diedStep, layout))}{person.cause && `, ${person.cause}`}</dd></div>
        )}
        <div><dt>Mother</dt><dd>{link(person.mother)}</dd></div>
        <div><dt>Father</dt><dd>{link(person.father)}</dd></div>
      </dl>
      <h3>Children</h3>
      {children.length === 0 ? <p>None</p> : (
        <ul className="people">{children.map((c) => <li key={c.id}>{link(c.id)}</li>)}</ul>
      )}
      {alive && (
        <button type="button" className="button" onClick={() => { findCreature(id); go('map') }}>Show on the map</button>
      )}
    </section>
  )
}
