import { act, fireEvent, render, screen } from '@testing-library/react'
import { beforeEach, describe, expect, it } from 'vitest'
import type { History, WorldEvent } from '../src/net/types'
import { creatureIn, newestFirst } from '../src/panels/EventFeed'
import { Notices } from '../src/panels/Notices'
import { linePath, marksFrom, nearest } from '../src/panels/populations'
import { SpeedControl } from '../src/panels/SpeedControl'
import { character, rewards } from '../src/panels/traits'
import { useStore } from '../src/store'
import { nameOf, ownSyllable } from '../src/ui/names'
import { dateOf } from '../src/ui/time'
import { doing, madeOf, thingWords } from '../src/ui/words'
import { LAYOUT } from '../src/net/demo/layout'
import { allowed, connected } from './fixtures'

describe('names', () => {
  it('gives one creature the same name every time', () => {
    expect(nameOf(17, 4)).toBe(nameOf(17, 4))
    expect(nameOf(17, -1)).toBe(nameOf(17, -1))
  })

  it('makes names from short syllables that start with a capital', () => {
    for (let id = 0; id < 300; id++) {
      const name = nameOf(id, id % 3 === 0 ? -1 : id + 1000)
      expect(name).toMatch(/^[A-Z][a-z]{3,9}$/)
    }
  })

  it('lets children share their mother\'s own syllable', () => {
    const mother = 120
    const motherName = nameOf(mother, 3).toLowerCase()
    expect(motherName.startsWith(ownSyllable(mother))).toBe(true)
    for (const child of [300, 301, 302]) expect(nameOf(child, mother).toLowerCase().endsWith(ownSyllable(mother))).toBe(true)
  })

  it('tells neighbouring ids apart', () => {
    const names = new Set(Array.from({ length: 50 }, (_, id) => nameOf(id, -1)))
    expect(names.size).toBeGreaterThan(45)
  })
})

describe('wording', () => {
  it('says what was chosen, without claiming success', () => {
    expect(doing({ move: 1, hand: 3, sound: 0 }, LAYOUT)).toBe('Moving forward, trying to eat')
    expect(doing({ move: 5, hand: 0, sound: 2 }, LAYOUT)).toBe('Asleep, making tone 2')
    expect(doing({ move: 0, hand: 5, sound: 1 }, LAYOUT)).toBe('Staying in place, hitting and making tone 1')
  })

  it('describes things by their properties', () => {
    expect(thingWords({ length: 1.6, sharpness: 0.8, mass: 0.3, hardness: 0.5 })).toBe('long, sharp, light')
    expect(thingWords({ length: 0.5, mass: 1, hardness: 0.5 })).toBe('middling in size, weight and edge')
    expect(madeOf([0.5, 0.4, 0.1, 0, 0, 0], LAYOUT.origins)).toBe('stone, wood and fibre')
    expect(madeOf([0, 1, 0, 0, 0, 0], LAYOUT.origins)).toBe('wood')
  })

  it('reads traits on the ranges of the genome', () => {
    const values = LAYOUT.traits.map((name) => (name === 'body size' ? 1.3 : name === 'feels: hunger' ? -1 : 0.5))
    const size = character(LAYOUT.traits, values).find((r) => r.name === 'body size')
    expect(size).toMatchObject({ word: 'large', place: 1 })
    expect(rewards(LAYOUT.traits, values).find((r) => r.name === 'hunger')?.word).toBe('discourages')
  })

  it('counts days and years from one', () => {
    expect(dateOf(0, LAYOUT)).toEqual({ year: 1, season: 'spring', day: 1, hour: 0 })
    expect(dateOf(240 * 4 + 120, LAYOUT)).toEqual({ year: 1, season: 'summer', day: 2, hour: 12 })
    expect(dateOf(240 * 12, LAYOUT).year).toBe(2)
  })
})

describe('speed and pause', () => {
  beforeEach(() => { connected() })

  it('sends the steps per second of each plain label', () => {
    const send = connected()
    render(<SpeedControl />)
    fireEvent.click(screen.getByLabelText('5 days a minute'))
    fireEvent.click(screen.getByLabelText('25 days a minute'))
    fireEvent.click(screen.getByLabelText('Full speed'))
    expect(send.mock.calls.map(([c]) => c)).toEqual([
      { cmd: 'speed', value: 20 }, { cmd: 'speed', value: 100 }, { cmd: 'speed', value: 0 },
    ])
  })

  it('pauses with the button and with the space bar', () => {
    const send = connected({ paused: false })
    render(<SpeedControl />)
    fireEvent.click(screen.getByRole('button', { name: /pause/i }))
    fireEvent.keyDown(document.body, { code: 'Space', key: ' ' })
    expect(send.mock.calls.map(([c]) => c)).toEqual([{ cmd: 'pause', value: true }, { cmd: 'pause', value: true }])
  })

  it('offers no speed for a run that sets its own pace', () => {
    connected({ sampled: true })
    render(<SpeedControl />)
    expect(screen.queryByLabelText('Full speed')).toBeNull()
    expect(screen.getByText('This run sets its own pace')).toBeInTheDocument()
  })
})

describe('notices', () => {
  it('says plainly that demo data is made up', () => {
    connected()
    useStore.setState({ connection: 'demo' })
    render(<Notices />)
    expect(screen.getByText('Made-up data, not a real world')).toBeInTheDocument()
  })

  it('offers a way back from a saved moment', () => {
    const send = connected({ copy: true })
    render(<Notices />)
    fireEvent.click(screen.getByRole('button', { name: 'Back to now' }))
    expect(send).toHaveBeenCalledWith({ cmd: 'moment', step: null })
  })

  it('shows the server message and a lost connection', () => {
    connected({ message: 'GPU too warm, waiting' })
    useStore.setState({ connection: 'lost' })
    render(<Notices />)
    expect(screen.getByText('GPU too warm, waiting')).toBeInTheDocument()
    expect(screen.getByText(/Connection lost/)).toBeInTheDocument()
  })
})

describe('commands', () => {
  it('accepts exactly the five commands of the API', () => {
    expect(allowed({ cmd: 'speed', value: 20 })).toBe(true)
    expect(allowed({ cmd: 'pause', value: false })).toBe(true)
    expect(allowed({ cmd: 'speed', value: 7 } as never)).toBe(false)
    expect(allowed({ cmd: 'step', value: 1 } as never)).toBe(false)
    expect(allowed({ cmd: 'select', id: 3, extra: 1 } as never)).toBe(false)
  })

  it('sends only allowed commands from every control of the map page', () => {
    const send = connected({ copy: true })
    render(<><SpeedControl /><Notices /></>)
    for (const control of screen.getAllByRole('button').concat(screen.getAllByRole('radio'))) fireEvent.click(control)
    act(() => { fireEvent.keyDown(document.body, { code: 'Space' }) })
    expect(send.mock.calls.length).toBeGreaterThan(3)
    for (const [command] of send.mock.calls) expect(allowed(command)).toBe(true)
  })
})

describe('event feed and timeline', () => {
  const event = (n: number, kind: WorldEvent['kind'], id: number, other = -1, data = {}): WorldEvent =>
    ({ n, step: n * 10, world: 0, kind, id, other, row: 0, col: 0, text: `event ${n}`, data })

  it('lists each event once, newest first, of the chosen kind', () => {
    const live = [event(5, 'birth', 1), event(6, 'death', 2)]
    const saved = [event(4, 'birth', 3), event(5, 'birth', 1)]
    expect(newestFirst(live, saved, 'all').map((e) => e.n)).toEqual([6, 5, 4])
    expect(newestFirst(live, saved, 'birth').map((e) => e.n)).toEqual([5, 4])
  })

  it('finds the creature of an event in id, also when the event is about a thing', () => {
    expect(creatureIn(event(1, 'birth', 12, 3))).toBe(12)
    expect(creatureIn(event(2, 'made', 12, -1, { object: 900 }))).toBe(12)
    expect(creatureIn(event(3, 'first', 12, -1, { name: 'joined', object: 900 }))).toBe(12)
  })

  it('finds the nearest saved moment', () => {
    expect(nearest([100, 200, 400], 290)).toBe(1)
    expect(nearest([100, 200, 400], 310)).toBe(2)
    expect(nearest([100, 200, 400], 0)).toBe(0)
    expect(nearest([], 5)).toBe(-1)
  })

  it('draws each population on its own scale and thins crowded marks', () => {
    const history: History = { step: [0, 50, 100], grazer: [0, 10, 5], predator: [], human: [], air: [], rain: [], fires: [] }
    expect(linePath(history, history.grazer, 100, 200, 20)).toBe('M0.0 20.0L100.0 0.0L200.0 10.0')
    const marks = marksFrom([
      event(1, 'weather', -1, -1, { code: 1 }), event(1, 'first', -1), event(50, 'weather', -1, -1, { code: 0 }),
    ], 1000, 100)
    expect(marks.map((m) => m.kind)).toEqual(['first'])
  })
})
