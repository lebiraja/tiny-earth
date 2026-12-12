import { useStore } from '../store'

export interface Watched { run: string; world: number }

/** The run and world on screen, as two primitives so that a new step does not redraw anything. */
export function useWatched(): Watched | null {
  const run = useStore((s) => s.status?.run ?? null)
  const world = useStore((s) => s.status?.world ?? 0)
  return run === null ? null : { run, world }
}

export const keyOf = (watched: Watched | null, ...rest: (string | number)[]) =>
  watched && [watched.run, watched.world, ...rest].join('/')
