import { useMemo } from 'react'
import type { CreatureDetail, Layout } from '../net/types'
import { findCreature } from '../ui/findCreature'
import { nameOf } from '../ui/names'
import { finderFor, useFamily } from '../ui/useNames'
import { Scales } from './Scales'
import { character, rewards } from './traits'

interface Props { detail: CreatureDetail; layout: Layout }

export function FamilyTab({ detail, layout }: Props) {
  const { data: family } = useFamily(detail.species)
  const recorded = useMemo(() => finderFor(family), [family])
  const gone = useMemo(() => new Set(family?.filter((r) => r.diedStep !== null).map((r) => r.id)), [family])
  // Her own children are named after her even before the family records arrive.
  const childName = (id: number) => (detail.female ? nameOf(id, detail.id) : recorded(id))

  return (
    <>
      <section>
        <h3>Parents</h3>
        {detail.mother < 0 && detail.father < 0 ? <p>None. It was placed in this world at the start.</p> : (
          <dl className="facts">
            <div><dt>Mother</dt><dd><Person id={detail.mother} name={recorded} gone={gone} /></dd></div>
            <div><dt>Father</dt><dd><Person id={detail.father} name={recorded} gone={gone} /></dd></div>
          </dl>
        )}
      </section>
      <section>
        <h3>Children</h3>
        {detail.children.length === 0 ? <p>None so far</p> : (
          <ul className="people">
            {detail.children.map((id) => <li key={id}><Person id={id} name={childName} gone={gone} /></li>)}
          </ul>
        )}
      </section>
      <section>
        <h3>Inherited character</h3>
        <Scales readings={character(layout.traits, detail.traits)} />
      </section>
      <section>
        <h3>What counts as a good result</h3>
        <p className="small">Also inherited. Each kind of relief strengthens or weakens what it did just before.</p>
        <Scales readings={rewards(layout.traits, detail.traits)} />
      </section>
    </>
  )
}

interface PersonProps { id: number; name: (id: number) => string; gone: Set<number> }

function Person({ id, name, gone }: PersonProps) {
  if (id < 0) return <>Unknown</>
  if (gone.has(id)) return <><span className="name">{name(id)}</span> <span className="small">died</span></>
  return <button type="button" className="link name" onClick={() => findCreature(id)}>{name(id)}</button>
}
