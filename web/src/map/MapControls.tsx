import { useStore } from '../store'
import { Icon } from '../ui/Icon'
import { mapActions } from './actions'
import './map.css'

const STEP = 1.6

/** Zoom, whole world, follow and 2D / 3D. The same as the map's keys, for pointer and touch. */
export function MapControls() {
  const follow = useStore((s) => s.follow)
  const chosen = useStore((s) => s.selected !== null)
  const view = useStore((s) => s.view)
  const set = useStore((s) => s.set)

  return (
    <div className="map-buttons" role="toolbar" aria-label="Map view">
      <button type="button" className="map-button" aria-label="Zoom in" title="Zoom in (+)"
        onClick={() => mapActions.zoom(STEP)}>
        <Icon name="plus" />
      </button>
      <button type="button" className="map-button" aria-label="Zoom out" title="Zoom out (-)"
        onClick={() => mapActions.zoom(1 / STEP)}>
        <Icon name="minus" />
      </button>
      <button type="button" className="map-button" aria-label="Whole world" title="Whole world (0)"
        onClick={() => {
          set({ follow: false })
          mapActions.whole()
        }}>
        <Icon name="expand" />
      </button>
      <button type="button" className="map-button" aria-label="Follow the chosen creature" title="Follow (F)"
        aria-pressed={follow} disabled={!chosen} onClick={() => set({ follow: !follow })}>
        <Icon name="follow" />
      </button>
      <button type="button" className="map-button map-button-text" aria-pressed={view === '3d'}
        aria-label={view === '3d' ? 'Show the flat map' : 'Show the land in 3D'}
        onClick={() => set({ view: view === '3d' ? '2d' : '3d' })}>
        {view === '3d' ? '2D' : '3D'}
      </button>
    </div>
  )
}
