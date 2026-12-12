import { useStore } from '../store'

export const isAlive = (id: number) => useStore.getState().creatures?.list.some((c) => c.id === id) ?? false

/** Selects someone who may be far off screen, so the map goes there too. */
export function findCreature(id: number): void {
  const { select, set } = useStore.getState()
  select(id)
  set({ follow: true })
}
