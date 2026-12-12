import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { BrainView } from '../src/brain/BrainView'
import { explainLink } from '../src/brain/explain'
import { hasLearned, linksOf, strongest } from '../src/brain/links'
import { orderNeurons, sightIndex, sightOf } from '../src/brain/order'
import { makeScene, nodeAt } from '../src/brain/scene'
import { LAYOUT } from '../src/net/demo/layout'
import { useStore } from '../src/store'
import { connected, smallWeights } from './fixtures'

const short = (links: ReturnType<typeof strongest>) => links.map(({ kind, from, to, weight }) =>
  [kind, from, to, Number(weight.toFixed(2))])

describe('which connections are drawn', () => {
  it('picks the strongest of each kind, strongest first, at the right indices', () => {
    expect(short(strongest(smallWeights(), 'born'))).toEqual([
      ['sense', 163, 1, 0.9], ['sense', 3, 0, -0.4], ['sense', 200, 0, 0.1],
      ['between', 1, 0, 0.5],
      ['action', 1, 10, 1.2], ['action', 0, 1, -0.3],
    ])
  })

  it('can leave senses out, to look at one kind of sight', () => {
    const links = strongest(smallWeights(), 'born', (sense) => sense !== 163)
    expect(links.some((l) => l.kind === 'sense' && l.from === 163)).toBe(false)
  })

  it('shows all of one neuron\'s connections when it is chosen', () => {
    expect(short(linksOf(smallWeights(), 'born', { kind: 'neuron', index: 1 }))).toEqual([
      ['sense', 163, 1, 0.9], ['between', 1, 0, 0.5], ['action', 1, 10, 1.2],
    ])
    expect(short(linksOf(smallWeights(), 'born', { kind: 'sense', index: 3 }))).toEqual([['sense', 3, 0, -0.4]])
    expect(short(linksOf(smallWeights(), 'born', { kind: 'action', index: 1 }))).toEqual([['action', 0, 1, -0.3]])
  })

  it('separates born and learned connections', () => {
    const w = smallWeights()
    expect(hasLearned(w)).toBe(false)
    expect(strongest(w, 'learned')).toEqual([])
    w.learnedActions[10 * w.hidden + 1] = 0.25
    expect(hasLearned(w)).toBe(true)
    expect(short(strongest(w, 'learned'))).toEqual([['action', 1, 10, 0.25]])
    expect(short(strongest(w, 'both')).find(([kind]) => kind === 'action')).toEqual(['action', 1, 10, 1.45])
  })
})

describe('layout of the brain view', () => {
  it('reads sight as directions, rings and channels', () => {
    const sight = sightOf(LAYOUT)!
    expect(sight.channels).toEqual(['grass', 'berries', 'trees', 'water', 'slope', 'fire', 'object', 'grazer', 'predator', 'human'])
    expect(LAYOUT.senses[sightIndex(sight, 0, 0, 3)]).toBe('water ahead, near')
    expect(LAYOUT.senses[sightIndex(sight, 2, 1, 0)]).toBe('grass right, far')
    expect(LAYOUT.senses[sightIndex(sight, 7, 1, 9)]).toBe('human ahead left, far')
  })

  it('puts neurons wired to the same thing next to each other', () => {
    const w = smallWeights()
    w.bornSenses[0 * w.inputs + 163] = 0.9
    w.bornSenses[1 * w.inputs + 163] = 0
    w.bornSenses[1 * w.inputs + 3] = 0.8
    expect(orderNeurons(w, LAYOUT)).toEqual([1, 0])
  })

  it('places every sense, neuron and action, and finds them under the pointer', () => {
    for (const width of [320, 1200]) {
      const scene = makeScene(LAYOUT, [0, 1], width)
      expect(scene.senses.filter(Boolean)).toHaveLength(LAYOUT.senses.length)
      expect(scene.actions.filter(Boolean)).toHaveLength(LAYOUT.outputs.length)
      const { x, y } = scene.neurons[1]
      expect(nodeAt(scene, x, y, () => 0)).toEqual({ kind: 'neuron', index: 1 })
      const body = scene.senses[163]
      expect(nodeAt(scene, body.x, body.y, () => 0)).toEqual({ kind: 'sense', index: 163 })
      const rosette = scene.rosette!
      const ahead = rosette.y - (rosette.radii[0] + rosette.radii[1]) / 2
      expect(nodeAt(scene, rosette.x, ahead, () => 3)).toEqual({ kind: 'sense', index: 3 })
    }
  })
})

describe('explanations', () => {
  it('names what a neuron goes along with, and how strongly', () => {
    expect(explainLink({ kind: 'sense', index: 3, r: 0.61 }, LAYOUT)).toBe('Most active when: water ahead, near (strong link, 0.61)')
    expect(explainLink({ kind: 'action', index: 10, r: -0.35 }, LAYOUT)).toBe('Usually quiet during: drink (hands) (clear link, -0.35)')
    expect(explainLink({ kind: 'sense', index: 182, r: 0.2 }, LAYOUT)).toBe('Most active when: weight of what it holds (weak link, 0.20)')
  })
})

describe('BrainView', () => {
  it('says so when learning has changed nothing yet', () => {
    const send = connected()
    useStore.setState({ selected: 7, weights: smallWeights() })
    render(<BrainView />)
    fireEvent.click(screen.getByLabelText('Learned in life'))
    expect(screen.getByText('Nothing learned yet')).toBeInTheDocument()
    expect(send).not.toHaveBeenCalled()
  })

  it('waits politely before the brain arrives', () => {
    connected()
    render(<BrainView />)
    expect(screen.getByRole('status')).toHaveTextContent('Waiting for its brain')
  })
})
