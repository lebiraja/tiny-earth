import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import type { Layout, NeuronLinks, WeightsFrame } from '../net/types'
import { useStore } from '../store'
import { Choices } from '../ui/Choices'
import { Icon } from '../ui/Icon'
import type { Channel } from './draw'
import { explainLink } from './explain'
import { Figure } from './Figure'
import { hasLearned, type Source } from './links'
import { sightOf } from './order'
import './brain.css'

const SOURCES: { value: Source; text: string }[] = [
  { value: 'born', text: 'Born with' },
  { value: 'learned', text: 'Learned in life' },
  { value: 'both', text: 'Both' },
]

/** The selected creature's network, live. It can open large over the whole page. */
export function BrainView() {
  const layout = useStore((s) => s.layout)
  const weights = useStore((s) => s.weights)
  const sampled = useStore((s) => s.status?.sampled ?? false)
  const [large, setLarge] = useState(false)
  const [source, setSource] = useState<Source>('both')
  const [channel, setChannel] = useState<Channel>(-1)
  const [focus, setFocus] = useState<number | null>(null)
  useEffect(() => setFocus(null), [weights?.id])

  if (!layout || !weights) {
    return (
      <p className="quiet" role="status">
        {sampled ? 'This run only sends samples, so there is no live brain to show.' : 'Waiting for its brain'}
      </p>
    )
  }

  const view = (
    <Brain layout={layout} weights={weights} source={source} setSource={setSource} channel={channel}
      setChannel={setChannel} focus={focus} setFocus={setFocus} />
  )
  return (
    <div className="brain">
      <div className="brain-top">
        <p className="small">Each line is a connection. Solid lines excite, dashed lines quiet.</p>
        <button type="button" className="button" onClick={() => setLarge(true)}>
          <Icon name="expand" />Large view
        </button>
      </div>
      {large ? <p className="quiet">Shown in the large view</p> : view}
      {large && <Large onClose={() => setLarge(false)}>{view}</Large>}
    </div>
  )
}

interface BrainProps {
  layout: Layout
  weights: WeightsFrame
  source: Source
  setSource: (source: Source) => void
  channel: Channel
  setChannel: (channel: Channel) => void
  focus: number | null
  setFocus: (neuron: number | null) => void
}

function Brain({ layout, weights, source, setSource, channel, setChannel, focus, setFocus }: BrainProps) {
  const learned = useMemo(() => hasLearned(weights), [weights])
  const share = useStore((s) => (s.detail ? Math.round(s.detail.learnedShare * 100) : null))
  const channels = sightOf(layout)?.channels ?? []

  return (
    <>
      <div className="brain-controls">
        <Choices name="source" label="Which connections" options={SOURCES} value={source} onChange={setSource} />
        {channels.length > 0 && (
          <label>
            Sight shows{' '}
            <select value={channel} onChange={(e) => setChannel(Number(e.target.value))}>
              <option value={-1}>the strongest thing</option>
              {channels.map((name, i) => <option key={name} value={i}>{name}</option>)}
            </select>
          </label>
        )}
      </div>
      {source === 'learned' && !learned ? (
        <div className="empty">
          <p className="lead">Nothing learned yet</p>
          <p>Learning has not changed any of its connections so far. They start at zero at birth and change only
            when things go better or worse than it expected.</p>
        </div>
      ) : (
        <Figure layout={layout} weights={weights} source={source} channel={channel} focus={focus} onFocus={setFocus} />
      )}
      {share !== null && source !== 'born' && learned && (
        <p className="small">What it learned is {share}% the size of what it was born with.</p>
      )}
      {focus !== null && <Explanation neuron={focus} layout={layout} onClose={() => setFocus(null)} />}
    </>
  )
}

function Explanation({ neuron, layout, onClose }: { neuron: number; layout: Layout; onClose: () => void }) {
  const neurons: NeuronLinks | null = useStore((s) => s.neurons)
  const links = neurons?.links[neuron] ?? []
  return (
    <section className="explain" aria-live="polite">
      <div className="explain-head">
        <h3>Neuron {neuron + 1}</h3>
        <button type="button" className="button bare" aria-label="Close the explanation" onClick={onClose}>
          <Icon name="close" />
        </button>
      </div>
      {!neurons ? <p>Measuring what it goes along with. This takes a moment.</p>
        : links.length === 0 ? <p>No clear link found over the last {neurons.samples.toLocaleString('en')} steps.</p>
          : <ul>{links.map((link) => <li key={`${link.kind}${link.index}`}>{explainLink(link, layout)}</li>)}</ul>}
      <p className="small">
        Measured over its last {(neurons?.samples ?? 2000).toLocaleString('en')} steps. A link means they rise and fall
        together; it is not proof that one causes the other.
      </p>
    </section>
  )
}

function Large({ onClose, children }: { onClose: () => void; children: ReactNode }) {
  const dialog = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const element = dialog.current
    if (!element) return
    element.showModal()
    return () => element.close()
  }, [])
  return (
    <dialog ref={dialog} className="brain-large" aria-label="Brain, large view" onClose={onClose}>
      <div className="brain-large-head">
        <h2>Brain</h2>
        <button type="button" className="button" onClick={onClose}><Icon name="close" />Close</button>
      </div>
      {children}
    </dialog>
  )
}
