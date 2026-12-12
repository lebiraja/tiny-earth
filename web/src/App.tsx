import { useEffect, useState } from 'react'
import { MapControls } from './map/MapControls'
import { MapKey } from './map/MapKey'
import { WorldMap } from './map/WorldMap'
import { connect } from './net/connect'
import { DiscoveriesPage } from './pages/DiscoveriesPage'
import { FamilyPage } from './pages/FamilyPage'
import { LabPage } from './pages/LabPage'
import { WorldsPage } from './pages/WorldsPage'
import { CreaturePanel } from './panels/CreaturePanel'
import { EventFeed } from './panels/EventFeed'
import { Notices } from './panels/Notices'
import { SpeedControl } from './panels/SpeedControl'
import { Timeline } from './panels/Timeline'
import { TopStrip } from './panels/TopStrip'
import { useStore } from './store'
import { Icon } from './ui/Icon'
import { usePageHash } from './ui/usePageHash'

export function App() {
  useEffect(() => connect(), [])
  usePageHash()
  const page = useStore((s) => s.page)

  return (
    <div className="app">
      <TopStrip />
      <Notices />
      <main className="stage">
        {page === 'map' && <MapPage />}
        {page === 'family' && <FamilyPage />}
        {page === 'discoveries' && <DiscoveriesPage />}
        {page === 'worlds' && <WorldsPage />}
        {page === 'lab' && <LabPage />}
      </main>
    </div>
  )
}

function MapPage() {
  const chosen = useStore((s) => s.selected !== null)
  const [open, setOpen] = useState(true)
  const shown = open || chosen

  return (
    <div className={shown ? 'map-page' : 'map-page closed'}>
      <section className="map-area" aria-label="Map">
        <WorldMap />
        <div className="map-controls"><MapControls /></div>
        <div className="map-key"><MapKey /></div>
      </section>
      <aside className="side" aria-label={chosen ? 'Chosen creature' : 'Events'}>
        {chosen ? <CreaturePanel /> : shown ? (
          <>
            <button type="button" className="button bare side-hide" aria-label="Hide events" onClick={() => setOpen(false)}>
              <Icon name="close" />
            </button>
            <EventFeed />
          </>
        ) : (
          <button type="button" className="button side-show" onClick={() => setOpen(true)}>
            <Icon name="back" />Events
          </button>
        )}
      </aside>
      <footer className="bottom">
        <SpeedControl />
        <Timeline />
      </footer>
    </div>
  )
}
