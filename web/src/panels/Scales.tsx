import type { Reading } from './traits'

/** Small scales with a mark on them. The word carries the meaning, the mark only refines it. */
export function Scales({ readings }: { readings: Reading[] }) {
  return (
    <dl className="scales">
      {readings.map(({ name, label, word, place }) => (
        <div key={name}>
          <dt>{label}</dt>
          <dd>
            <span className="scale" aria-hidden="true"><span style={{ left: `${place * 100}%` }} /></span>
            {word}
          </dd>
        </div>
      ))}
    </dl>
  )
}
