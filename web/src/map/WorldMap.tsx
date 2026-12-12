import { useEffect, useRef, useState } from 'react'
import { NoWebGL, Stage } from './stage'
import './map.css'

/** The living map. Fills its positioned parent and reads everything from the store. */
export function WorldMap() {
  const host = useRef<HTMLDivElement>(null)
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    if (!host.current) return
    let stage: Stage
    try {
      stage = new Stage(host.current)
    } catch (error) {
      if (!(error instanceof NoWebGL)) throw error
      setFailed(true)
      return
    }
    return () => stage.dispose()
  }, [])

  return (
    <div className="world-map" ref={host}>
      {failed && (
        <p className="world-map-missing">
          This browser cannot draw the map, because it has no WebGL2. The panels, the timeline and the other
          pages still work. A current Chrome, Firefox or Safari will show the map.
        </p>
      )}
    </div>
  )
}
