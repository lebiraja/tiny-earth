import { getRuns } from '../net/api'
import { useStore } from '../store'
import { useFetched } from '../ui/useFetched'
import { runName } from '../ui/words'

export function RunPicker() {
  const run = useStore((s) => s.status?.run ?? '')
  const send = useStore((s) => s.send)
  const { data, error } = useFetched('runs', getRuns)

  if (!data) return <span className="small">{error ? 'The list of runs did not load' : 'Loading runs'}</span>
  if (data.length === 0) return <span className="small">No runs saved yet</span>

  const known = data.some((r) => r.id === run)
  return (
    <label className="run-picker">
      <span className="hidden">Run to watch</span>
      <select value={run} onChange={(e) => send({ cmd: 'watch', run: e.target.value, world: 0 })}>
        {!known && <option value={run}>{run || 'Choose a run'}</option>}
        {data.map((r) => <option key={r.id} value={r.id} title={r.note}>{runName(r)}</option>)}
      </select>
    </label>
  )
}
