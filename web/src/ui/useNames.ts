import { useMemo } from 'react'
import { getFamily } from '../net/api'
import type { Relative, Species } from '../net/types'
import { nameOf } from './names'
import { useFetched, type Fetched } from './useFetched'
import { keyOf, useWatched } from './useWatched'
import { SPECIES_NAMES } from './words'

export function useFamily(species: Species | null): Fetched<Relative[]> {
  const watched = useWatched()
  const key = species === null ? null : keyOf(watched, 'family', species)
  return useFetched(key, (signal) =>
    getFamily(watched!.run, watched!.world, SPECIES_NAMES[species!], signal))
}

export type NameFinder = (id: number) => string

/** A name needs the mother, so without her record it is honest to show only the number. */
export function finderFor(family: Relative[] | null): NameFinder {
  const mothers = new Map(family?.map((r) => [r.id, r.mother]))
  return (id) => {
    const mother = mothers.get(id)
    return mother === undefined ? `Number ${id}` : nameOf(id, mother)
  }
}

export function useNames(species: Species | null): NameFinder {
  const { data } = useFamily(species)
  return useMemo(() => finderFor(data), [data])
}
