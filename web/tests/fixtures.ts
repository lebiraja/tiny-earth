import { vi } from 'vitest'
import { LAYOUT } from '../src/net/demo/layout'
import type { Command, Status, WeightsFrame } from '../src/net/types'
import { useStore } from '../src/store'

export const STATUS: Status = {
  type: 'status', run: 'run-a', kind: 'real', world: 2, worlds: 16, step: 3000, size: 128, speed: 4,
  paused: false, copy: false, sampled: false, stepsPerSecond: 4, device: 'gpu', message: null,
  population: [40, 6, 3], season: 'spring', day: 1, year: 2, clock: 12, air: 14, weather: 'clear',
}

/** A store as if connected, with a spy in place of the socket. Returns the spy. */
export function connected(status: Partial<Status> = {}) {
  const send = vi.fn<(command: Command) => void>()
  useStore.setState({
    connection: 'open', layout: LAYOUT, status: { ...STATUS, ...status }, send,
    selected: null, detail: null, brain: null, weights: null, neurons: null, events: [], creatures: null, page: 'map',
  })
  return send
}

/** The five commands of docs/API.md, and nothing else. */
export function allowed(command: Command): boolean {
  const keys = Object.keys(command).sort().join(',')
  switch (command.cmd) {
    case 'watch': return keys === 'cmd,run,world' && typeof command.run === 'string' && Number.isInteger(command.world)
    case 'moment': return keys === 'cmd,step' && (command.step === null || Number.isInteger(command.step))
    case 'select': return keys === 'cmd,id' && (command.id === null || Number.isInteger(command.id))
    case 'speed': return keys === 'cmd,value' && [0, 4, 20, 100].includes(command.value)
    case 'pause': return keys === 'cmd,value' && typeof command.value === 'boolean'
    default: return false
  }
}

/**
 * Two neurons, every input and output of the real layout. Only a few weights are set, so the strongest
 * ones are known: sense 163 ("water here") feeds neuron 1 strongly, and so on.
 */
export function smallWeights(): WeightsFrame {
  const inputs = LAYOUT.senses.length
  const outputs = LAYOUT.outputs.length
  const hidden = 2
  const w: WeightsFrame = {
    id: 7, inputs, hidden, outputs,
    bornSenses: new Float32Array(hidden * inputs),
    bornRecurrent: new Float32Array(hidden * hidden),
    bornActions: new Float32Array(outputs * hidden),
    learnedRecurrent: new Float32Array(hidden * hidden),
    learnedActions: new Float32Array(outputs * hidden),
  }
  w.bornSenses[1 * inputs + 163] = 0.9
  w.bornSenses[0 * inputs + 3] = -0.4      // water ahead, near
  w.bornSenses[0 * inputs + 200] = 0.1
  w.bornRecurrent[0 * hidden + 1] = 0.5    // from neuron 1 to neuron 0
  w.bornActions[10 * hidden + 1] = 1.2     // output 10, "hand: drink", from neuron 1
  w.bornActions[1 * hidden + 0] = -0.3     // output 1, "move: forward", from neuron 0
  return w
}
