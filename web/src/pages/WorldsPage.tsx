import { getWorlds } from '../net/api'
import type { WorldSummary } from '../net/types'
import { useStore } from '../store'
import { Empty, Fetch } from '../ui/Fetch'
import { dateWords } from '../ui/time'
import { useFetched } from '../ui/useFetched'
import { useWatched } from '../ui/useWatched'
import { count } from '../ui/words'
import './pages.css'

const W = 200
const H = 56

export function WorldsPage() {
  const watched = useWatched()
  const worlds = useFetched(watched && `${watched.run}/worlds`, (signal) => getWorlds(watched!.run, signal))

  return (
    <div className="page">
      <header className="page-head">
        <h1>Worlds</h1>
        <p>The same start, copied into worlds with different weather and land. Nobody rescues a world. Each line
          counts the humans over time, or every animal in worlds that never had humans. All lines share one scale.</p>
      </header>
      {!watched ? <Empty title="No run is being watched" /> : (
        <Fetch from={worlds} what="the worlds of this run">
          {(list) => list.length === 0
            ? <Empty title="This run has no worlds yet" />
            : <Grid list={list} run={watched.run} current={watched.world} />}
        </Fetch>
      )}
    </div>
  )
}

function Grid({ list, run, current }: { list: WorldSummary[]; run: string; current: number }) {
  const send = useStore((s) => s.send)
  const go = useStore((s) => s.go)
  const layout = useStore((s) => s.layout)
  const most = Math.max(1, ...list.flatMap((w) => w.curve))
  const ranked = [...list].sort((a, b) => b.generation - a.generation || (a.extinctStep === null ? -1 : 1) - (b.extinctStep === null ? -1 : 1) || a.world - b.world)

  const watch = (world: number) => {
    if (world !== current) send({ cmd: 'watch', run, world })
    go('map')
  }

  return (
    <ol className="worlds">
      {ranked.map((w) => {
        const path = w.curve.map((v, i) =>
          `${i === 0 ? 'M' : 'L'}${((i / Math.max(1, w.curve.length - 1)) * W).toFixed(1)} ${(H - (v / most) * (H - 2)).toFixed(1)}`).join('')
        return (
          <li key={w.world}>
            <button type="button" className="world" aria-current={w.world === current ? 'true' : undefined} onClick={() => watch(w.world)}>
              <span className="world-name name">World {w.world + 1}</span>
              <svg viewBox={`0 0 ${W} ${H}`} width="100%" height={H} preserveAspectRatio="none" aria-hidden="true">
                <path className="world-base" d={`M0 ${H - 0.5}H${W}`} />
                <path className="world-line" d={path} vectorEffect="non-scaling-stroke" />
              </svg>
              <span>{w.extinctStep === null
                ? `Alive: ${count(w.alive[2])} humans, ${count(w.alive[0])} grazers, ${count(w.alive[1])} predators`
                : `Ended in ${dateWords(w.extinctStep, layout)}`}</span>
              <span className="small">Generation {w.generation} reached{w.world === current ? ', on the map now' : ''}</span>
            </button>
          </li>
        )
      })}
    </ol>
  )
}
