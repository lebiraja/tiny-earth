import { create } from 'zustand'
import type {
  BrainFrame, Command, CreatureDetail, CreaturesFrame, FieldsFrame, GroundObject, LandFrame, Layout,
  NeuronLinks, Status, WeightsFrame, WorldEvent,
} from './net/types'

export type Connection = 'connecting' | 'open' | 'lost' | 'demo'
export type Page = 'map' | 'family' | 'discoveries' | 'worlds' | 'lab'

// Everything the server has told us, plus what the viewer is looking at. net/ writes the first
// part, components read it. Nothing here can change a world.
export interface Store {
  connection: Connection
  layout: Layout | null
  status: Status | null
  land: LandFrame | null
  fields: FieldsFrame | null
  previous: CreaturesFrame | null     // the frame before `creatures`, to glide between the two
  creatures: CreaturesFrame | null
  objects: GroundObject[]
  detail: CreatureDetail | null
  brain: BrainFrame | null
  weights: WeightsFrame | null
  neurons: NeuronLinks | null
  events: WorldEvent[]                // newest last, at most 300

  page: Page
  selected: number | null             // creature id
  follow: boolean                     // camera follows the selected creature
  view: '2d' | '3d'

  set: (part: Partial<Store>) => void
  go: (page: Page) => void
  select: (id: number | null) => void
  send: (command: Command) => void    // replaced by net/ once connected
}

export const useStore = create<Store>((set, get) => ({
  connection: 'connecting',
  layout: null, status: null, land: null, fields: null, previous: null, creatures: null, objects: [],
  detail: null, brain: null, weights: null, neurons: null, events: [],
  page: 'map', selected: null, follow: false, view: '2d',

  set: (part) => set(part),
  go: (page) => set({ page }),
  select: (id) => {
    set({ selected: id, detail: null, brain: null, weights: null, neurons: null, follow: id !== null && get().follow })
    get().send({ cmd: 'select', id })
  },
  send: () => {},
}))
