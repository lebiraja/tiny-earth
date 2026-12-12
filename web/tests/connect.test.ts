import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { MOST_EVENTS, addEvent, connect } from '../src/net/connect'
import { HEAD_BYTES } from '../src/net/decode'
import type { Command, Status, WorldEvent } from '../src/net/types'
import { useStore } from '../src/store'

class FakeSocket {
  static readonly CONNECTING = 0
  static readonly OPEN = 1
  static readonly CLOSED = 3
  static made: FakeSocket[] = []
  readonly url: string
  readyState = FakeSocket.CONNECTING
  binaryType = 'blob'
  sent: Command[] = []
  onopen: (() => void) | null = null
  onclose: (() => void) | null = null
  onmessage: ((event: { data: string | ArrayBuffer }) => void) | null = null

  constructor(url: string | URL) {
    this.url = String(url)
    FakeSocket.made.push(this)
  }

  send(text: string) {
    this.sent.push(JSON.parse(text) as Command)
  }

  close() {
    this.readyState = FakeSocket.CLOSED
    this.onclose?.()
  }

  open() {
    this.readyState = FakeSocket.OPEN
    this.onopen?.()
  }

  receive(data: unknown) {
    this.onmessage?.({ data: data instanceof ArrayBuffer ? data : JSON.stringify(data) })
  }
}

const latest = () => FakeSocket.made[FakeSocket.made.length - 1]

const status = (run: string, world: number): Status => ({
  type: 'status', run, kind: 'real', world, worlds: 4, step: 10, size: 128, speed: 4, paused: false, copy: false,
  sampled: false, stepsPerSecond: 4, device: 'cpu', message: null, population: [1, 1, 1], season: 'spring', day: 1,
  year: 1, clock: 6, air: 10, weather: 'clear',
})

const event = (n: number): WorldEvent => ({
  n, step: n, world: 0, kind: 'birth', id: n, other: -1, row: 0, col: 0, text: '', data: {},
})

function creaturesFrame(step: number): ArrayBuffer {
  const buffer = new ArrayBuffer(HEAD_BYTES)
  const view = new DataView(buffer)
  view.setUint8(0, 3)
  view.setUint8(1, 1)
  view.setUint32(4, step, true)
  return buffer
}

const blank = useStore.getState()
let stop = () => {}

beforeEach(() => {
  vi.useFakeTimers()
  FakeSocket.made = []
  vi.stubGlobal('WebSocket', FakeSocket)
  vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify({ senses: [] }))))
  useStore.setState(blank, true)
  stop = connect()
})

afterEach(() => {
  stop()
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

describe('the connection', () => {
  it('opens a same-origin socket and says when it is open', () => {
    expect(latest().url).toMatch(/^ws:\/\/[^/]+\/ws$/)
    expect(useStore.getState().connection).toBe('connecting')
    latest().open()
    expect(useStore.getState().connection).toBe('open')
  })

  it('loads the layout once open', async () => {
    latest().open()
    await vi.waitFor(() => expect(useStore.getState().layout).toEqual({ senses: [] }))
    expect(fetch).toHaveBeenCalledWith('/api/layout', expect.anything())
  })

  it('sends nothing while closed, and asks again for the chosen creature after reconnecting', () => {
    const first = latest()
    useStore.getState().send({ cmd: 'speed', value: 20 })
    expect(first.sent).toEqual([])
    first.open()
    useStore.getState().select(17)
    expect(first.sent).toEqual([{ cmd: 'select', id: 17 }])

    first.close()
    expect(useStore.getState().connection).toBe('lost')
    useStore.getState().send({ cmd: 'pause', value: true })
    vi.advanceTimersByTime(500)
    const second = latest()
    expect(second).not.toBe(first)
    second.open()
    expect(second.sent).toEqual([{ cmd: 'select', id: 17 }])
  })

  it('waits longer after each failed attempt', () => {
    latest().close()
    vi.advanceTimersByTime(499)
    expect(FakeSocket.made).toHaveLength(1)
    vi.advanceTimersByTime(1)
    expect(FakeSocket.made).toHaveLength(2)
    latest().close()
    vi.advanceTimersByTime(999)
    expect(FakeSocket.made).toHaveLength(2)
    vi.advanceTimersByTime(1)
    expect(FakeSocket.made).toHaveLength(3)
  })

  it('watches the same world again after reconnecting', () => {
    latest().open()
    useStore.getState().send({ cmd: 'watch', run: 'r1', world: 2 })
    latest().close()
    vi.advanceTimersByTime(500)
    latest().open()
    expect(latest().sent[0]).toEqual({ cmd: 'watch', run: 'r1', world: 2 })
  })

  it('keeps the frame before the newest creatures, to glide between them', () => {
    latest().open()
    latest().receive(creaturesFrame(1))
    latest().receive(creaturesFrame(2))
    const { previous, creatures } = useStore.getState()
    expect(previous?.step).toBe(1)
    expect(creatures?.step).toBe(2)
  })

  it('forgets the chosen creature when another world is shown', () => {
    latest().open()
    latest().receive(status('r1', 0))
    useStore.getState().select(5)
    latest().receive(status('r1', 0))
    expect(useStore.getState().selected).toBe(5)
    latest().receive(status('r1', 1))
    expect(useStore.getState().selected).toBeNull()
  })

  it('stops reconnecting when closed for good', () => {
    stop()
    vi.advanceTimersByTime(60_000)
    expect(FakeSocket.made).toHaveLength(1)
  })
})

describe('events', () => {
  it('keeps them in order, once each, and only the newest few hundred', () => {
    addEvent(event(3))
    addEvent(event(1))
    addEvent(event(2))
    addEvent(event(2))
    expect(useStore.getState().events.map((e) => e.n)).toEqual([1, 2, 3])
    for (let n = 4; n <= MOST_EVENTS + 10; n++) addEvent(event(n))
    const { events } = useStore.getState()
    expect(events).toHaveLength(MOST_EVENTS)
    expect(events[0].n).toBe(11)
  })
})
