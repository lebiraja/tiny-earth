// Keeps the store in step with the server: one WebSocket, reopened whenever it drops.
import { useStore } from '../store'
import { getLayout, inDemo } from './api'
import { decode } from './decode'
import type { Frame } from './decode'
import type { Command, CreatureDetail, NeuronLinks, Status, WorldEvent } from './types'

export const MOST_EVENTS = 300
const FIRST_WAIT = 500
const LONGEST_WAIT = 8000

type Message = Status | CreatureDetail | NeuronLinks | (WorldEvent & { type: 'event' })
type WatchCommand = Extract<Command, { cmd: 'watch' }>

/** Opens the connection and returns a function that closes it for good. */
export function connect(): () => void {
  return inDemo() ? connectDemo() : connectServer()
}

function connectDemo(): () => void {
  let closed = false
  let stop = () => {}
  void import('./demo').then((demo) => {
    if (!closed) stop = demo.startDemo()
  })
  return () => {
    closed = true
    stop()
  }
}

function connectServer(): () => void {
  let socket: WebSocket | null = null
  let retry: ReturnType<typeof setTimeout> | undefined
  let wait = FIRST_WAIT
  let closed = false
  let wanted: WatchCommand | null = null
  const layoutRequest = new AbortController()
  const { set } = useStore.getState()
  const read = messageReader(() => wanted)

  const send = (command: Command) => {
    if (socket?.readyState !== WebSocket.OPEN) return
    if (command.cmd === 'watch') wanted = command
    socket.send(JSON.stringify(command))
  }

  const open = () => {
    const url = new URL('/ws', window.location.href)
    url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:'
    const current = new WebSocket(url)
    current.binaryType = 'arraybuffer'
    socket = current

    current.onopen = () => {
      wait = FIRST_WAIT
      set({ connection: 'open' })
      if (wanted) send(wanted)
      const { selected, layout } = useStore.getState()
      if (selected !== null) send({ cmd: 'select', id: selected })
      // A failed layout request is tried again at the next reconnect.
      if (!layout) getLayout(layoutRequest.signal).then((found) => set({ layout: found }), () => {})
    }
    current.onmessage = ({ data }: MessageEvent<string | ArrayBuffer>) => {
      if (typeof data === 'string') read(JSON.parse(data) as Message)
      else store(decode(data, performance.now()))
    }
    current.onclose = () => {
      if (closed) return
      set({ connection: 'lost' })
      retry = setTimeout(open, wait)
      wait = Math.min(wait * 2, LONGEST_WAIT)
    }
  }

  set({ connection: 'connecting', send })
  open()

  return () => {
    closed = true
    clearTimeout(retry)
    layoutRequest.abort()
    socket?.close()
    if (useStore.getState().send === send) set({ send: () => {} })
  }
}

/** Puts a decoded frame in the store. Brain data that arrives late, for someone else, is dropped. */
export function store(frame: Frame | null): void {
  if (!frame) return
  const { set, creatures, selected } = useStore.getState()
  switch (frame.kind) {
    case 'land': return set({ land: frame.land })
    case 'fields': return set({ fields: frame.fields })
    case 'creatures': return set({ previous: creatures, creatures: frame.creatures })
    case 'objects': return set({ objects: frame.objects })
    case 'brain': return frame.brain.id === selected ? set({ brain: frame.brain }) : undefined
    case 'weights': return frame.weights.id === selected ? set({ weights: frame.weights }) : undefined
  }
}

/** Reads JSON messages. Moving to another world forgets what belonged to the old one. */
function messageReader(wanted: () => WatchCommand | null): (message: Message) => void {
  let shown: { run: string; world: number } | null = null

  const readStatus = (status: Status) => {
    const { set, select } = useStore.getState()
    set({ status })
    // After a reconnect the server may first describe its default world, until it has read our `watch`.
    const watch = wanted()
    if (watch && (watch.run !== status.run || watch.world !== status.world)) return
    const moved = shown !== null && (shown.run !== status.run || shown.world !== status.world)
    shown = { run: status.run, world: status.world }
    if (!moved) return
    set({ previous: null, events: [] })
    select(null)
  }

  return (message) => {
    const { set, selected } = useStore.getState()
    switch (message.type) {
      case 'status': return readStatus(message)
      case 'creature': return message.id === selected ? set({ detail: message }) : undefined
      case 'neurons': return message.id === selected ? set({ neurons: message }) : undefined
      case 'event': return addEvent(message)
    }
  }
}

/** Adds one event in order, once, and forgets the oldest beyond MOST_EVENTS. */
export function addEvent(event: WorldEvent): void {
  const { events, set } = useStore.getState()
  if (events.some((e) => e.n === event.n)) return
  const at = events.findLastIndex((e) => e.n < event.n) + 1
  set({ events: [...events.slice(0, at), event, ...events.slice(at)].slice(-MOST_EVENTS) })
}
