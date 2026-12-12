import { getDiscoveries } from '../net/api'
import type { Discovery, Species } from '../net/types'
import { useStore } from '../store'
import { Empty, Fetch } from '../ui/Fetch'
import { dateWords } from '../ui/time'
import { useFetched } from '../ui/useFetched'
import { useNames, type NameFinder } from '../ui/useNames'
import { keyOf, useWatched } from '../ui/useWatched'
import { ThingDrawing } from '../ui/ThingDrawing'
import { capital, madeOf, plural, SPECIES_NAMES, thingWords } from '../ui/words'
import './pages.css'

export function DiscoveriesPage() {
  const watched = useWatched()
  const found = useFetched(keyOf(watched, 'discoveries'),
    (signal) => getDiscoveries(watched!.run, watched!.world, signal))
  const names = [useNames(0), useNames(1), useNames(2)]

  return (
    <div className="page">
      <header className="page-head">
        <h1>Discoveries</h1>
        <p>Each new kind of object that creatures made by splitting or joining things. Kinds are told apart only by
          what the objects are like. What they were for is never claimed, because nobody knows.</p>
      </header>
      {!watched ? <Empty title="No world is being watched" /> : (
        <Fetch from={found} what="the discoveries">
          {(list) => list.length === 0
            ? <Empty title="Nothing has been made yet">Creatures can split and join stones, wood, fibre and bone. When
                one of them does, the new kind of object appears here.</Empty>
            : <ol className="finds">{list.map((d) => <Find key={d.id} find={d} name={names[d.makerSpecies as Species] ?? names[2]} />)}</ol>}
        </Fetch>
      )}
    </div>
  )
}

function Find({ find, name }: { find: Discovery; name: NameFinder }) {
  const layout = useStore((s) => s.layout)
  const origins = layout?.origins ?? []
  const maker = `${name(find.maker)}, a ${SPECIES_NAMES[find.makerSpecies] ?? 'creature'}`
  const steps = find.depth === 0 ? 'found as it was' : `${plural(find.depth, 'change')} away from natural material`

  return (
    <li className="find">
      <ThingDrawing shape={find.props} origin={find.origin} materials={origins} />
      <div>
        <h2>{capital(find.label)}</h2>
        <p>{capital(thingWords(find.props))}. Made of {madeOf(find.origin, origins)}, {steps}.</p>
        <p>First made by <span className="name">{maker}</span>, {dateWords(find.firstStep, layout)}.</p>
        <p>{find.users === 0
          ? `Made ${plural(find.made, 'time')}, never used since.`
          : `Made ${plural(find.made, 'time')}. Used ${plural(find.uses, 'time')} by ${plural(find.users, 'creature')}${find.outlivedMaker ? ', still after its first maker had died' : ''}.`}
        </p>
        {find.uses > 0 && (
          <p className="small">
            On average a use brought {find.meanGain.toFixed(2)} E of food or damage. Whether it helped them
            live longer is a separate question, tested on the Lab page against a control.
          </p>
        )}
      </div>
    </li>
  )
}
