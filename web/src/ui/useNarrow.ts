import { useSyncExternalStore } from 'react'

const query = () => window.matchMedia('(max-width: 760px)')

function watch(changed: () => void) {
  const list = query()
  list.addEventListener('change', changed)
  return () => list.removeEventListener('change', changed)
}

/** True on phones, where panels become a sheet at the bottom. Same width as in ui.css. */
export const useNarrow = () => useSyncExternalStore(watch, () => query().matches)
