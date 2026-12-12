import { useMemo, useRef, useState, type KeyboardEvent, type MouseEvent } from 'react'
import { getEvents, getHistory, getMoments } from '../net/api'
import type { EventKind, History, WorldEvent } from '../net/types'
import { useStore } from '../store'
import { Fetch } from '../ui/Fetch'
import { dateWords } from '../ui/time'
import { useFetched } from '../ui/useFetched'
import { useSize } from '../ui/useSize'
import { keyOf, useWatched } from '../ui/useWatched'
import { capital, count, PLURALS, SPECIES_COLOURS } from '../ui/words'
import { across, linePath, marksFrom, nearest, type Mark } from './populations'

const MARKED: EventKind[] = ['first', 'weather', 'fire']
const PAGE = 1000
const ROW = 20
const ROW_GAP = 4
const MARKS = 14
const CHART = 3 * (ROW + ROW_GAP)
const HEIGHT = CHART + MARKS

async function getMarked(run: string, world: number, signal: AbortSignal): Promise<WorldEvent[]> {
  const all: WorldEvent[] = []
  for (;;) {
    const page = await getEvents(run, world, { after: all.at(-1)?.n ?? 0, limit: PAGE, kinds: MARKED }, signal)
    all.push(...page)
    if (page.length < PAGE) return all
  }
}

export function Timeline() {
  const watched = useWatched()
  const history = useFetched(keyOf(watched, 'history'), (signal) => getHistory(watched!.run, watched!.world, signal))
  const moments = useFetched(keyOf(watched, 'moments'), (signal) => getMoments(watched!.run, watched!.world, signal))
  const events = useFetched(keyOf(watched, 'marks'), (signal) => getMarked(watched!.run, watched!.world, signal))
  const steps = useMemo(() => (moments.data ?? []).map((m) => m.step).sort((a, b) => a - b), [moments.data])

  if (!watched) return <p className="quiet">No world yet, so no history</p>
  return (
    <Fetch from={history} what="the history of this world">
      {(data) => data.step.length < 2
        ? <p className="quiet">The history starts here. It needs a little time before there is a line to draw.</p>
        : <Chart history={data} moments={steps} events={events.data ?? []} />}
    </Fetch>
  )
}

interface ChartProps { history: History; moments: number[]; events: WorldEvent[] }

function Chart({ history, moments, events }: ChartProps) {
  const box = useRef<HTMLDivElement>(null)
  const { width } = useSize(box)
  const [pointed, setPointed] = useState<number | null>(null)      // a step
  const layout = useStore((s) => s.layout)
  const send = useStore((s) => s.send)

  const end = history.step[history.step.length - 1]
  const lines = useMemo(() => [history.grazer, history.predator, history.human], [history])
  const paths = useMemo(() => lines.map((values) => linePath(history, values, end, width, ROW)),
    [history, lines, end, width])
  const marks = useMemo(() => marksFrom(events, end, width), [events, end, width])

  const stepUnder = (event: MouseEvent<HTMLDivElement>) => {
    const bounds = event.currentTarget.getBoundingClientRect()
    return ((event.clientX - bounds.left) / Math.max(1, bounds.width)) * end
  }

  const openNearest = (step: number) => {
    const at = nearest(moments, step)
    if (at >= 0) send({ cmd: 'moment', step: moments[at] })
  }

  // With the keyboard the mark jumps from one saved moment to the next.
  const press = (event: KeyboardEvent) => {
    const move = event.key === 'ArrowRight' ? 1 : event.key === 'ArrowLeft' ? -1 : 0
    if (event.key === 'Enter' && pointed !== null) openNearest(pointed)
    if (move === 0 || moments.length === 0) return
    event.preventDefault()
    const at = nearest(moments, pointed ?? end)
    setPointed(moments[Math.min(moments.length - 1, Math.max(0, pointed === null ? at : at + move))])
  }

  const index = nearest(history.step, pointed ?? end)
  const date = capital(dateWords(history.step[index], layout))
  const counts = lines.map((values, i) => `${count(values[index])} ${PLURALS[i].toLowerCase()}`).join(', ')
  const close = pointed === null ? undefined : nearbyMark(marks, pointed, end, width)
  const hint = moments.length === 0
    ? 'No moments are saved yet'
    : pointed === null ? 'Click the lines to open a saved moment'
      : `Opens the moment saved in ${dateWords(moments[nearest(moments, pointed)], layout)}`

  return (
    <div className="timeline">
      <p className="timeline-read small">
        <span className="number">{pointed === null ? 'Population over time' : `${date}: ${counts}`}</span>
        {close && <span>{close.text}</span>}
        <span className="timeline-hint">{hint}</span>
      </p>
      <div className="timeline-row">
        <div ref={box} className="timeline-chart" style={{ height: HEIGHT }} role="slider" tabIndex={0}
          aria-label="Population over time. Left and right move between saved moments, Enter opens one."
          aria-valuemin={0} aria-valuemax={end} aria-valuenow={Math.round(pointed ?? end)}
          aria-valuetext={`${date}: ${counts}`}
          onPointerMove={(e) => setPointed(stepUnder(e))} onPointerLeave={() => setPointed(null)} onBlur={() => setPointed(null)}
          onClick={(e) => openNearest(stepUnder(e))} onKeyDown={press}>
          {width > 0 && (
            <svg width={width} height={HEIGHT} aria-hidden="true">
              {paths.map((path, i) => (
                <g key={PLURALS[i]} transform={`translate(0 ${i * (ROW + ROW_GAP)})`}>
                  <path className="timeline-base" d={`M0 ${ROW}.5H${width}`} />
                  <path className="timeline-line" d={path} style={{ stroke: SPECIES_COLOURS[i] }} />
                </g>
              ))}
              {moments.map((step) => (
                <path key={step} className="timeline-saved" d={`M${across(step, end, width)} ${CHART}v3`} />
              ))}
              {marks.map((mark) => <MarkShape key={`${mark.kind}${mark.step}`} mark={mark} x={across(mark.step, end, width)} />)}
              <Here end={end} width={width} />
              {pointed !== null && (
                <path className="timeline-pointed" d={`M${across(pointed, end, width)} 0V${CHART}`} />
              )}
            </svg>
          )}
        </div>
        <ul className="timeline-names" aria-hidden="true">
          {PLURALS.map((name, i) => (
            <li key={name} style={{ height: ROW, marginBottom: ROW_GAP, color: SPECIES_COLOURS[i] }}>
              {name} <span className="number">{count(lines[i][index])}</span>
            </li>
          ))}
        </ul>
      </div>
    </div>
  )
}

/** The step being watched. Its own component, because it moves many times a second. */
function Here({ end, width }: { end: number; width: number }) {
  const x = useStore((s) => (s.status ? Math.round(across(s.status.step, end, width)) : null))
  return x === null ? null : <path className="timeline-here" d={`M${x} 0V${CHART}`} />
}

const SHAPES: Record<Mark['kind'], string> = {
  first: 'M0 -4l4 4l-4 4l-4 -4z',
  fire: 'M0 -4l4 7h-8z',
  storm: 'M1 -4l-3 5h4l-3 4',
}

function MarkShape({ mark, x }: { mark: Mark; x: number }) {
  return <path className={`mark ${mark.kind}`} d={SHAPES[mark.kind]} transform={`translate(${x} ${CHART + 8})`} />
}

function nearbyMark(marks: Mark[], step: number, end: number, width: number): Mark | undefined {
  const at = marks[nearest(marks.map((m) => m.step), step)]
  return at && Math.abs(across(at.step, end, width) - across(step, end, width)) < 8 ? at : undefined
}
