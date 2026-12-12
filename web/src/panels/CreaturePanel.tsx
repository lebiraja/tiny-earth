import { useState } from 'react'
import { BrainView } from '../brain/BrainView'
import type { CreatureDetail, Layout } from '../net/types'
import { useStore } from '../store'
import { Icon } from '../ui/Icon'
import { nameOf } from '../ui/names'
import { Portrait } from '../ui/Portrait'
import { Tabs } from '../ui/Tabs'
import { ageWords } from '../ui/time'
import { doing, kindOf } from '../ui/words'
import { FamilyTab } from './FamilyTab'
import { NowTab } from './NowTab'

type Tab = 'now' | 'brain' | 'family'

const TABS: { id: Tab; text: string }[] = [
  { id: 'now', text: 'Now' },
  { id: 'brain', text: 'Brain' },
  { id: 'family', text: 'Family and character' },
]

export function CreaturePanel() {
  const detail = useStore((s) => s.detail)
  const layout = useStore((s) => s.layout)
  const [tab, setTab] = useState<Tab>('now')

  if (!detail || !layout) return <Waiting />
  return (
    <div className="creature">
      <Head detail={detail} layout={layout} />
      <Tabs label="About this creature" tabs={TABS} open={tab} onOpen={setTab}>
        {tab === 'now' && <NowTab detail={detail} layout={layout} />}
        {tab === 'brain' && <BrainView />}
        {tab === 'family' && <FamilyTab detail={detail} layout={layout} />}
      </Tabs>
    </div>
  )
}

function Waiting() {
  // Someone chosen in one moment may not be alive in another.
  const here = useStore((s) => s.creatures?.list.some((c) => c.id === s.selected) ?? true)
  return (
    <div className="creature">
      <div className="creature-head">
        <p role="status">{here ? 'Looking at this creature' : 'This creature is not alive at the moment you are watching.'}</p>
        <CloseButton />
      </div>
    </div>
  )
}

function Head({ detail, layout }: { detail: CreatureDetail; layout: Layout }) {
  const follow = useStore((s) => s.follow)
  const set = useStore((s) => s.set)
  const name = nameOf(detail.id, detail.mother)
  const age = ageWords(detail.ageYears, layout.daysPerYear)

  return (
    <div className="creature-head">
      <Portrait creature={detail} />
      <div className="creature-who">
        <h2 className="name">{name}</h2>
        <p>{kindOf(detail)}</p>
        <p className="small number">{age}, generation {detail.generation}, number {detail.id}</p>
      </div>
      <CloseButton />
      {detail.alive ? (
        <div className="creature-doing">
          <p>{doing(detail, layout)}</p>
          <button type="button" className="button" aria-pressed={follow} onClick={() => set({ follow: !follow })}>
            <Icon name="follow" />{follow ? 'Following' : 'Follow'}
          </button>
        </div>
      ) : <DeathNotice id={detail.id} name={name} age={age} />}
    </div>
  )
}

function DeathNotice({ id, name, age }: { id: number; name: string; age: string }) {
  const record = useStore((s) => s.events.findLast((e) => e.kind === 'death' && e.id === id)?.text)
  return (
    <div className="creature-death" role="status">
      <p>{name} has died, {age}.</p>
      {record && <p className="small">{record}</p>}
    </div>
  )
}

function CloseButton() {
  const select = useStore((s) => s.select)
  return (
    <button type="button" className="button bare creature-close" aria-label="Close and go back to events"
      onClick={() => select(null)}>
      <Icon name="close" />
    </button>
  )
}
