import { getLab } from '../net/api'
import type { GateResult } from '../net/types'
import { Empty, Fetch } from '../ui/Fetch'
import { useFetched } from '../ui/useFetched'
import './pages.css'

export function LabPage() {
  const gates = useFetched('lab', getLab)
  return (
    <div className="page">
      <header className="page-head">
        <h1>Lab</h1>
        <p>Each stage has a test, written down with its pass mark before it is run. Every test uses at least 20 worlds
          it has never seen and a control: the same thing with one part switched off. Results that do not pass are
          shown as plainly as those that do.</p>
      </header>
      <Fetch from={gates} what="the lab results">
        {(list) => list.length === 0
          ? <Empty title="No tests are written down yet" />
          : <ol className="gates">{list.map((g) => <Gate key={g.gate} gate={g} />)}</ol>}
      </Fetch>
    </div>
  )
}

export function verdict(passed: boolean | null): string {
  return passed === null ? 'Not run yet' : passed ? 'Passed' : 'Not passed'
}

function Gate({ gate }: { gate: GateResult }) {
  return (
    <li className="gate">
      <div className="gate-head">
        <h2>Stage {gate.gate}: {gate.title}</h2>
        <p className="gate-verdict">{verdict(gate.passed)}</p>
      </div>
      <dl className="facts">
        <div><dt>Question</dt><dd>{gate.question}</dd></div>
        <div><dt>Measured by</dt><dd>{gate.measure}</dd></div>
        <div><dt>Pass mark</dt><dd>{gate.passMark}</dd></div>
        {gate.passed !== null && <div><dt>Worlds used</dt><dd className="number">{gate.seeds}</dd></div>}
        {gate.ranAt && <div><dt>Run on</dt><dd>{new Date(gate.ranAt).toLocaleDateString('en', { dateStyle: 'medium' })}</dd></div>}
      </dl>
      {gate.result !== null && <Interval gate={gate} />}
      {gate.note && <p className="small">{gate.note}</p>}
    </li>
  )
}

const WIDTH = 480
const PAD = 16

/** The result and the control on one scale. The server gives the 95% interval of the paired difference
 * (result minus control), so the bar is drawn at the control plus that difference. */
function Interval({ gate }: { gate: GateResult }) {
  const result = gate.result ?? 0
  const base = gate.control ?? 0
  const band = gate.interval ? [base + gate.interval[0], base + gate.interval[1]] : null
  const values = [result, ...(band ?? []), ...(gate.control === null ? [] : [gate.control])]
  const low = Math.min(...values)
  const high = Math.max(...values)
  const span = high - low || Math.abs(high) || 1
  const x = (v: number) => PAD + ((v - (low - span * 0.1)) / (span * 1.2)) * (WIDTH - 2 * PAD)
  const format = (v: number) => (Math.abs(v) >= 100 ? v.toFixed(0) : v.toPrecision(3))
  const summary = `Result ${format(result)}${gate.interval ? `, better than the control by between ${format(gate.interval[0])} and ${format(gate.interval[1])}` : ''}${gate.control === null ? '' : `, control ${format(gate.control)}`}`

  return (
    <figure className="interval">
      <svg viewBox={`0 0 ${WIDTH} 64`} width="100%" role="img" aria-label={summary}>
        <path className="interval-axis" d={`M${PAD} 40.5H${WIDTH - PAD}`} />
        {band && (
          <path className="interval-range" d={`M${x(band[0])} 24H${x(band[1])}M${x(band[0])} 19v10M${x(band[1])} 19v10`} />
        )}
        <circle className="interval-result" cx={x(result)} cy="24" r="5" />
        <text x={x(result)} y="12" textAnchor="middle">Result {format(result)}</text>
        {gate.control !== null && (
          <>
            <circle className="interval-control" cx={x(gate.control)} cy="40" r="5" />
            <text x={x(gate.control)} y="60" textAnchor="middle">Control {format(gate.control)}</text>
          </>
        )}
      </svg>
      <figcaption className="small">{summary}. The bar is the range the true result likely lies in (95%), measured against the same worlds as the control.</figcaption>
    </figure>
  )
}
