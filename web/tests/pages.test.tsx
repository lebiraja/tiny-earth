import { fireEvent, render, screen, within } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { GateResult, WorldSummary } from '../src/net/types'
import { DiscoveriesPage } from '../src/pages/DiscoveriesPage'
import { FamilyPage } from '../src/pages/FamilyPage'
import { brainColour, lineOf, placeFamily } from '../src/pages/familyTree'
import { LabPage, verdict } from '../src/pages/LabPage'
import { WorldsPage } from '../src/pages/WorldsPage'
import { useStore } from '../src/store'
import { allowed, connected } from './fixtures'

const api = vi.hoisted(() => ({
  getDiscoveries: vi.fn(),
  getFamily: vi.fn(),
  getWorlds: vi.fn(),
  getLab: vi.fn(),
}))
vi.mock('../src/net/api', () => api)

const gate = (n: number, passed: boolean | null): GateResult => ({
  gate: n, title: `Gate ${n}`, question: 'Does it work?', measure: 'years lived', passMark: 'at least 2x',
  result: passed === null ? null : 2.4, control: passed === null ? null : 1.1,
  interval: passed === null ? null : [0.8, 1.8], seeds: 20, passed, ranAt: null, note: '',
})

const world = (n: number, generation: number, extinctStep: number | null): WorldSummary =>
  ({ world: n, alive: [10, 2, extinctStep === null ? 4 : 0], generation, lastStep: 9000, extinctStep, curve: [2, 3, 4] })

beforeEach(() => { Object.values(api).forEach((f) => f.mockReset()) })

describe('empty states', () => {
  it('says honestly that nothing has been made', async () => {
    connected()
    api.getDiscoveries.mockResolvedValue([])
    api.getFamily.mockResolvedValue([])
    render(<DiscoveriesPage />)
    expect(await screen.findByText('Nothing has been made yet')).toBeInTheDocument()
  })

  it('has an empty family before the first birth', async () => {
    connected()
    api.getFamily.mockResolvedValue([])
    render(<FamilyPage />)
    expect(await screen.findByText('No one has been born here yet')).toBeInTheDocument()
  })

  it('shows a failure with a way to try again', async () => {
    connected()
    api.getLab.mockRejectedValueOnce(new Error('The server answered 500 for /api/lab')).mockResolvedValue([])
    render(<LabPage />)
    fireEvent.click(await screen.findByRole('button', { name: 'Try again' }))
    expect(await screen.findByText('No tests are written down yet')).toBeInTheDocument()
  })
})

describe('lab', () => {
  it('treats every outcome the same way', async () => {
    connected()
    api.getLab.mockResolvedValue([gate(1, true), gate(2, false), gate(3, null)])
    render(<LabPage />)
    const verdicts = await screen.findAllByText(/^(Passed|Not passed|Not run yet)$/)
    expect(verdicts.map((v) => v.textContent)).toEqual(['Passed', 'Not passed', 'Not run yet'])
    expect(new Set(verdicts.map((v) => v.className)).size).toBe(1)
    expect(verdict(null)).toBe('Not run yet')
    expect(screen.getAllByRole('img', { name: /Result 2.40, better than the control by between 0.800 and 1.80, control 1.10/ })).toHaveLength(2)
  })
})

describe('worlds', () => {
  it('ranks worlds by generation and watches the one clicked', async () => {
    const send = connected({ run: 'run-a', world: 0 })
    api.getWorlds.mockResolvedValue([world(0, 1, 5000), world(1, 4, null), world(2, 2, null)])
    render(<WorldsPage />)
    const buttons = await screen.findAllByRole('button')
    expect(buttons.map((b) => within(b).getByText(/^World \d+$/).textContent)).toEqual(['World 2', 'World 3', 'World 1'])
    fireEvent.click(buttons[0])
    expect(send).toHaveBeenCalledWith({ cmd: 'watch', run: 'run-a', world: 1 })
    for (const [command] of send.mock.calls) expect(allowed(command)).toBe(true)
    expect(useStore.getState().page).toBe('map')
  })
})

describe('family tree', () => {
  const person = (id: number, mother: number, father: number, generation: number) => ({
    id, mother, father, generation, female: id % 2 === 1, bornStep: id, diedStep: null, cause: null,
    brain: [0.5, 0.5, 0.5] as [number, number, number],
  })
  const people = [person(1, -1, -1, 1), person(2, -1, -1, 1), person(3, 1, 2, 2), person(4, 1, 2, 2), person(5, 3, 6, 3), person(6, -1, -1, 2)]

  it('puts generations in rows', () => {
    const placed = placeFamily(people)
    expect(placed.get(1)!.y).toBe(placed.get(2)!.y)
    expect(placed.get(3)!.y).toBeGreaterThan(placed.get(1)!.y)
    expect(placed.get(5)!.y).toBeGreaterThan(placed.get(3)!.y)
  })

  it('finds the ancestors and descendants of one person', () => {
    expect([...lineOf(3, people)].sort()).toEqual([1, 2, 3, 5])
    expect([...lineOf(4, people)].sort()).toEqual([1, 2, 4])
  })

  it('colours similar brains alike, without fixed colour values', () => {
    expect(brainColour([0.5, 0.5, 0.5])).toBe('oklab(0.530 0.000 0.000)')
  })
})
