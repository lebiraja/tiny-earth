import { useStore } from '../store'
import { dateWords } from '../ui/time'

/** Everything that changes how far to trust the picture, in one line under the top strip. */
export function Notices() {
  const connection = useStore((s) => s.connection)
  const copy = useStore((s) => s.status?.copy ?? false)
  const sampled = useStore((s) => s.status?.sampled ?? false)
  const message = useStore((s) => s.status?.message ?? null)

  return (
    <div className="notices" aria-live="polite">
      {connection === 'connecting' && <p>Connecting to the world</p>}
      {connection === 'lost' && (
        <p className="warn">Connection lost. You see the last moment that arrived. Trying again by itself.</p>
      )}
      {connection === 'demo' && <p><strong>Made-up data, not a real world</strong></p>}
      {copy && <SavedMoment />}
      {sampled && <p>This run is working by itself. You see a sample now and then, not every step.</p>}
      {message && <p className="warn">{message}</p>}
    </div>
  )
}

function SavedMoment() {
  const send = useStore((s) => s.send)
  const layout = useStore((s) => s.layout)
  const when = useStore((s) => (s.status ? dateWords(s.status.step, s.layout) : ''))
  return (
    <p>
      You are watching a copy of a saved moment, {layout ? `now in ${when}` : when}. The real world is not changed by it.{' '}
      <button type="button" className="link" onClick={() => send({ cmd: 'moment', step: null })}>Back to now</button>
    </p>
  )
}
