import type { Layout, WeightsFrame } from '../net/types'

export const DIRECTIONS = 8
export const RINGS = 2

export interface Sight { start: number; length: number; channels: string[] }

/** Sight is 8 directions x 2 rings x channels, in that order. See tinyearth/layout.py. */
export function sightOf(layout: Pick<Layout, 'groups' | 'senses'>): Sight | null {
  const group = layout.groups.find(([name]) => name === 'sight')
  if (!group) return null
  const [, start, length] = group
  const channels = layout.senses
    .slice(start, start + length / (DIRECTIONS * RINGS))
    .map((sense) => sense.replace(/ ahead, near$/, ''))
  return { start, length, channels }
}

export const sightIndex = ({ start, channels }: Sight, direction: number, ring: number, channel: number) =>
  start + (direction * RINGS + ring) * channels.length + channel

/** What each sense is about: one topic for each thing it can see, then one for each other group. */
function topicsOf(layout: Pick<Layout, 'groups' | 'senses'>): number[] {
  const sight = sightOf(layout)
  return layout.groups.flatMap(([name, , length], g) => Array.from({ length }, (_, i) =>
    (sight && name === 'sight' ? i % sight.channels.length : 100 + g)))
}

/**
 * Neuron numbers from top to bottom, so that neurons wired mostly to the same thing sit together.
 * It uses only the connections it was born with, which never change, so nothing jumps while watching.
 */
export function orderNeurons(w: WeightsFrame, layout: Pick<Layout, 'groups' | 'senses'>): number[] {
  const topics = topicsOf(layout)
  const sizes = new Map<number, number>()
  for (const topic of topics) sizes.set(topic, (sizes.get(topic) ?? 0) + 1)

  const mainTopic = (neuron: number): number => {
    const strength = new Map<number, number>()
    topics.forEach((topic, sense) => {
      const weight = w.bornSenses[neuron * w.inputs + sense]
      strength.set(topic, (strength.get(topic) ?? 0) + weight * weight / sizes.get(topic)!)
    })
    let best = 0
    let most = -1
    for (const [topic, value] of strength) {
      if (value > most) { best = topic; most = value }
    }
    return best
  }

  return Array.from({ length: w.hidden }, (_, neuron) => ({ neuron, topic: mainTopic(neuron) }))
    .sort((a, b) => a.topic - b.topic || a.neuron - b.neuron)
    .map(({ neuron }) => neuron)
}
