// Sentences about what a neuron goes along with. They report measured correlations, never causes.
import type { Layout, NeuronLink } from '../net/types'
import type { Node } from './links'

export function strengthWord(r: number): string {
  const size = Math.abs(r)
  return size >= 0.5 ? 'strong link' : size >= 0.3 ? 'clear link' : 'weak link'
}

/** "move: forward" becomes "forward (movement)". */
export function actionName(output: string): string {
  const [part, choice] = output.split(': ')
  if (choice === undefined) return output
  return `${choice} (${part === 'move' ? 'movement' : part === 'hand' ? 'hands' : part})`
}

export function senseName(sense: string): string {
  return sense
    .replace(/^held: (.*)$/, '$1 of what it holds')
    .replace(/^underfoot: (.*)$/, '$1 of the object underfoot')
    .replace(/^nearest: /, 'nearest creature: ')
    .replace(/^second: /, 'second nearest creature: ')
    .replace(/^smells smell /, 'smell getting stronger to the ')
    .replace(/^smells /, 'smell of ')
    .replace(/^hears /, 'hearing ')
}

/** "Most active when: water ahead, near (strong link, 0.61)" */
export function explainLink({ kind, index, r }: NeuronLink, layout: Pick<Layout, 'senses' | 'outputs'>): string {
  const value = `${strengthWord(r)}, ${r.toFixed(2)}`
  if (kind === 'sense') {
    return `${r >= 0 ? 'Most active when' : 'Least active when'}: ${senseName(layout.senses[index] ?? `sense ${index}`)} (${value})`
  }
  const action = actionName(layout.outputs[index] ?? `output ${index}`)
  return `${r >= 0 ? 'Usually active together with' : 'Usually quiet during'}: ${action} (${value})`
}

export function nodeName({ kind, index }: Node, layout: Pick<Layout, 'senses' | 'outputs'>): string {
  if (kind === 'sense') return `Sense: ${senseName(layout.senses[index] ?? String(index))}`
  if (kind === 'action') return `Output: ${actionName(layout.outputs[index] ?? String(index))}`
  return `Neuron ${index + 1}`
}
