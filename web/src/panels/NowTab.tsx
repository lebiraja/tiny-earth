import type { CreatureDetail, Layout } from '../net/types'
import { useStore } from '../store'
import { Bar } from '../ui/Bar'
import { ThingDrawing } from '../ui/ThingDrawing'
import { capital, lengthWords, madeOf, massWords, thingWords } from '../ui/words'
import { DIRE, needLabel, needText } from './needs'

interface Props { detail: CreatureDetail; layout: Layout }

export function NowTab({ detail, layout }: Props) {
  return (
    <>
      <section>
        <h3>Needs</h3>
        {layout.drives.map((drive, i) => (
          <Bar key={drive} label={needLabel(drive)} value={detail.needs[i]} text={needText(detail.needs[i])}
            strong={detail.needs[i] >= DIRE} />
        ))}
        <p className="small">Measured by the simulation. They drive its learning; they do not tell us what it feels.</p>
      </section>
      <Body detail={detail} />
      <section>
        <h3>In its hands</h3>
        <Held detail={detail} layout={layout} />
      </section>
    </>
  )
}

const percent = (share: number) => `${Math.round(share * 100)}%`

function Body({ detail }: { detail: CreatureDetail }) {
  const energy = useStore((s) => {
    const body = s.creatures?.list.find((c) => c.id === detail.id)
    return body ? Math.round(body.energy * 100) : null
  })
  const facts: [string, string][] = [
    ['Temperature', `${detail.warmth.toFixed(1)} °C`],
    ['Water', percent(detail.water)],
  ]
  if (energy !== null) facts.push(['Energy stored', `${energy}%`])
  if (detail.injury >= 0.05) facts.push(['Injury', percent(detail.injury)])
  if (detail.illness >= 0.05) facts.push(['Illness', percent(detail.illness)])
  if (detail.pregnant > 0) facts.push(['Pregnancy', `${percent(detail.pregnant)} of the way`])
  if (detail.milk > 0.05) facts.push(['Milk', 'Has milk for a child'])
  return (
    <section>
      <h3>Body</h3>
      <dl className="facts">
        {facts.map(([label, value]) => <div key={label}><dt>{label}</dt><dd className="number">{value}</dd></div>)}
      </dl>
    </section>
  )
}

function Held({ detail: { held, id }, layout }: Props) {
  if (!held) return <p>Nothing</p>
  const history = held.depth === 0
    ? 'As nature left it.'
    : `Changed ${held.depth === 1 ? 'once' : `${held.depth} times`}, last by ${held.maker === id ? 'this one' : 'another'}.`
  return (
    <div className="held">
      <ThingDrawing shape={held} origin={held.origin} materials={layout.origins} width={128} />
      <div>
        <p>{capital(thingWords(held))}</p>
        <p className="small">
          {capital(madeOf(held.origin, layout.origins))}, {massWords(held.mass)}, {lengthWords(held.length)}. {history}
        </p>
      </div>
    </div>
  )
}
