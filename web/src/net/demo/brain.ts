// A made-up brain for the selected demo creature. The weights are random, the activity is really computed
// from them, so the brain view shows numbers that fit together.
import type { BrainFrame, Creature, NeuronLink, NeuronLinks, WeightsFrame } from '../types'
import { LAYOUT } from './layout'
import { noise, random } from './land'
import type { Noise } from './land'

const INPUTS = LAYOUT.senses.length
const OUTPUTS = LAYOUT.outputs.length
const MOVES = 6
const HANDS = 10
const BODY = 160          // where the body senses start

export interface DemoBrain {
  weights: WeightsFrame
  links: NeuronLinks
  think: (creature: Creature, step: number, light: number) => BrainFrame
}

export function makeBrain(creature: Creature): DemoBrain {
  const hidden = LAYOUT.hidden[creature.species]
  const next = random(creature.id * 7919)
  // Few strong links and many weak ones, as after a long evolution.
  const fill = (length: number, scale: number) =>
    Float32Array.from({ length }, () => (next() * 2 - 1) ** 5 * scale)
  const weights: WeightsFrame = {
    id: creature.id, inputs: INPUTS, hidden, outputs: OUTPUTS,
    bornSenses: fill(hidden * INPUTS, 0.9),
    bornRecurrent: fill(hidden * hidden, 0.8),
    bornActions: fill(OUTPUTS * hidden, 1.6),
    learnedRecurrent: fill(hidden * hidden, 0.25),
    learnedActions: fill(OUTPUTS * hidden, 0.5),
  }
  const state = new Float32Array(hidden)
  const drift = noise(creature.id)

  const think = (now: Creature, step: number, light: number): BrainFrame => {
    const inputs = sense(now, step, light, drift)
    const before = state.slice()
    for (let h = 0; h < hidden; h++) {
      let sum = 0
      for (let i = 0; i < INPUTS; i++) sum += weights.bornSenses[h * INPUTS + i] * inputs[i]
      for (let k = 0; k < hidden; k++) {
        sum += (weights.bornRecurrent[h * hidden + k] + weights.learnedRecurrent[h * hidden + k]) * before[k]
      }
      state[h] = before[h] * 0.65 + Math.tanh(sum) * 0.35
    }
    return { id: now.id, step, inputs, hidden: state.slice(), outputs: choose(now, weights, state) }
  }

  return { weights, links: makeLinks(weights), think }
}

function sense(creature: Creature, step: number, light: number, drift: Noise): Float32Array {
  const inputs = new Float32Array(INPUTS)
  for (let i = 0; i < INPUTS; i++) {
    const value = drift(i * 3.7, step / 14) * 2 - 1
    inputs[i] = i < BODY ? Math.max(0, value * 1.6 - 0.5) : value * 0.6
  }
  const asleep = creature.move === 5
  const body = [light, 0.2, 0, creature.energy, creature.water, (creature.warmth - 37) / 7, creature.tired]
  body.forEach((value, i) => { inputs[BODY + 5 + i] = value })
  inputs[BODY + 15] = creature.female ? 1 : 0
  inputs[BODY + 18] = creature.heldId === null ? 0 : 1
  inputs[BODY + 19] = asleep ? 1 : 0
  inputs[BODY + 21] = 1
  return inputs
}

/** Action probabilities from the neurons, leaning towards what the scripted creature is doing. */
function choose(creature: Creature, weights: WeightsFrame, state: Float32Array): Float32Array {
  const outputs = new Float32Array(OUTPUTS)
  for (let o = 0; o < OUTPUTS; o++) {
    for (let h = 0; h < state.length; h++) {
      const at = o * state.length + h
      outputs[o] += (weights.bornActions[at] + weights.learnedActions[at]) * state[h]
    }
  }
  outputs[creature.move] += 2.5
  outputs[MOVES + creature.hand] += 2.5
  outputs[MOVES + HANDS + creature.sound] += 2.5
  toChances(outputs, 0, MOVES)
  toChances(outputs, MOVES, MOVES + HANDS)
  toChances(outputs, MOVES + HANDS, OUTPUTS - 1)
  outputs[OUTPUTS - 1] = Math.tanh(outputs[OUTPUTS - 1] * 0.4)
  return outputs
}

function toChances(values: Float32Array, from: number, to: number) {
  let sum = 0
  for (let i = from; i < to; i++) {
    values[i] = Math.exp(values[i])
    sum += values[i]
  }
  for (let i = from; i < to; i++) values[i] /= sum
}

/** Names the strongest sense and action connections of each neuron, as if measured. */
function makeLinks({ id, inputs, hidden, outputs, bornSenses, bornActions }: WeightsFrame): NeuronLinks {
  const links = Array.from({ length: hidden }, (_, h) => {
    const senses = Array.from({ length: inputs }, (_, index): NeuronLink =>
      ({ kind: 'sense', index, r: bornSenses[h * inputs + index] * 0.8 }))
    const actions = Array.from({ length: outputs }, (_, index): NeuronLink =>
      ({ kind: 'action', index, r: bornActions[index * hidden + h] * 0.45 }))
    return [...senses, ...actions].sort((a, b) => Math.abs(b.r) - Math.abs(a.r)).slice(0, 3)
  })
  return { type: 'neurons', id, samples: 2000, links }
}
