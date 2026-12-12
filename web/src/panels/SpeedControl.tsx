import { useEffect } from 'react'
import { useStore } from '../store'
import { Choices } from '../ui/Choices'
import { Icon } from '../ui/Icon'
import { useNarrow } from '../ui/useNarrow'

type Speed = 0 | 4 | 20 | 100

const SPEEDS: { value: Speed; text: string }[] = [
  { value: 4, text: '1 day a minute' },
  { value: 20, text: '5 days a minute' },
  { value: 100, text: '25 days a minute' },
  { value: 0, text: 'Full speed' },
]

const USES_SPACE = 'button, a, input, select, textarea, summary, [role="slider"], [role="tab"]'

function togglePause() {
  const { status, send } = useStore.getState()
  if (status && !status.sampled) send({ cmd: 'pause', value: !status.paused })
}

export function SpeedControl() {
  const speed = useStore((s) => s.status?.speed ?? null)
  const paused = useStore((s) => s.status?.paused ?? false)
  const sampled = useStore((s) => s.status?.sampled ?? false)
  const send = useStore((s) => s.send)
  const narrow = useNarrow()

  useEffect(() => {
    const press = (event: KeyboardEvent) => {
      if (event.code !== 'Space' || event.repeat) return
      if (event.target instanceof Element && event.target.closest(USES_SPACE)) return
      event.preventDefault()
      togglePause()
    }
    window.addEventListener('keydown', press)
    return () => window.removeEventListener('keydown', press)
  }, [])

  if (sampled) return <p className="small">This run sets its own pace</p>

  const choose = (value: Speed) => send({ cmd: 'speed', value })
  return (
    <div className="speed">
      <button type="button" className="button" disabled={speed === null} onClick={togglePause} title="Space">
        <Icon name={paused ? 'play' : 'pause'} />{paused ? 'Continue' : 'Pause'}
      </button>
      {narrow ? (
        <select aria-label="Speed" value={speed ?? 4} disabled={speed === null}
          onChange={(e) => choose(Number(e.target.value) as Speed)}>
          {SPEEDS.map(({ value, text }) => <option key={value} value={value}>{text}</option>)}
        </select>
      ) : (
        <Choices name="speed" label="Speed" options={SPEEDS} value={speed as Speed | null}
          disabled={speed === null} onChange={choose} />
      )}
    </div>
  )
}
