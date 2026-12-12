import { useEffect, useMemo, useState } from 'react'
import { getEvents } from '../net/api'
import type { EventKind, WorldEvent } from '../net/types'
import { useStore } from '../store'
import { findCreature, isAlive } from '../ui/findCreature'
import { dateWords } from '../ui/time'
import { useFetched } from '../ui/useFetched'
import { keyOf, useWatched } from '../ui/useWatched'
import { capital } from '../ui/words'

type Filter = 'all' | EventKind

const FILTERS: { value: Filter; text: string }[] = [
  { value: 'all', text: 'Everything' },
  { value: 'first', text: 'First times' },
  { value: 'birth', text: 'Births' },
  { value: 'death', text: 'Deaths' },
  { value: 'attack', text: 'Attacks' },
  { value: 'made', text: 'Things made' },
  { value: 'weather', text: 'Weather' },
  { value: 'fire', text: 'Fires' },
]

const MOST_SHOWN = 120
const PAGE = 300

/** The creature an event is about. Objects are in `data.object`, see docs/API.md. */
export function creatureIn(event: WorldEvent): number {
  return event.id
}

/** Newest first, each event once. `live` arrives by itself, `saved` fills in what came before. */
export function newestFirst(live: WorldEvent[], saved: WorldEvent[], filter: Filter): WorldEvent[] {
  const all = new Map([...saved, ...live].map((e) => [e.n, e]))
  return [...all.values()]
    .filter((e) => filter === 'all' || e.kind === filter)
    .sort((a, b) => b.n - a.n)
    .slice(0, MOST_SHOWN)
}

export function EventFeed() {
  const [filter, setFilter] = useState<Filter>('all')
  const [note, setNote] = useState('')
  const live = useStore((s) => s.events)
  const layout = useStore((s) => s.layout)
  const watched = useWatched()
  const saved = useFetched(keyOf(watched, 'feed', filter), (signal) => getEvents(
    watched!.run, watched!.world,
    { limit: PAGE, newest: true, kinds: filter === 'all' ? [] : [filter] }, signal))
  const events = useMemo(() => newestFirst(live, saved.data ?? [], filter), [live, saved.data, filter])
  useEffect(() => setNote(''), [filter])

  const open = (id: number) => {
    if (isAlive(id)) findCreature(id)
    else setNote('That one is no longer alive, so there is nobody to show on the map.')
  }

  return (
    <div className="feed">
      <div className="feed-head">
        <h2>Events</h2>
        <label>
          <span className="hidden">Show</span>
          <select value={filter} onChange={(e) => setFilter(e.target.value as Filter)}>
            {FILTERS.map(({ value, text }) => <option key={value} value={value}>{text}</option>)}
          </select>
        </label>
      </div>
      <p className="small feed-note" role="status">{note || 'Choose a creature on the map, or an event that names one'}</p>
      {events.length === 0 ? <Nothing loading={!saved.data && !saved.error} filter={filter} error={saved.error} /> : (
        <ol className="feed-list">
          {events.map((event) => {
            const id = creatureIn(event)
            return (
              <li key={event.n}>
                {id >= 0 && event.kind !== 'death'
                  ? <button type="button" className="feed-event" onClick={() => open(id)}>{event.text}</button>
                  : <span className="feed-event">{event.text}</span>}
                <span className="small number">{capital(dateWords(event.step, layout))}</span>
              </li>
            )
          })}
        </ol>
      )}
    </div>
  )
}

function Nothing({ loading, filter, error }: { loading: boolean; filter: Filter; error: string | null }) {
  if (loading) return <p className="quiet">Loading events</p>
  if (error) return <p className="quiet">Earlier events did not load. New ones will appear here.</p>
  return <p className="quiet">{filter === 'all' ? 'Nothing has happened yet' : 'Nothing of this kind yet'}</p>
}
