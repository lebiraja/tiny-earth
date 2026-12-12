import { useCallback, useEffect, useRef, useState } from 'react'
import { useStore } from '../store'

export interface Fetched<T> { data: T | null; error: string | null; retry: () => void }

interface Answer<T> { key: string; data: T | null; error: string | null }

const REFRESH_MS = 10_000

/** Loads once per key, then again every ten seconds while the run moves on. `null` loads nothing. */
export function useFetched<T>(key: string | null, load: (signal: AbortSignal) => Promise<T>): Fetched<T> {
  const [answer, setAnswer] = useState<Answer<T> | null>(null)
  const [attempt, setAttempt] = useState(0)
  const latest = useRef(load)
  useEffect(() => { latest.current = load })

  useEffect(() => {
    if (key === null) return
    const stop = new AbortController()
    let seen = useStore.getState().status?.step
    let busy = false

    const ask = async () => {
      busy = true
      try {
        const data = await latest.current(stop.signal)
        if (!stop.signal.aborted) setAnswer({ key, data, error: null })
      } catch (problem) {
        if (stop.signal.aborted) return
        const error = problem instanceof Error ? problem.message : String(problem)
        // A failed refresh keeps showing what we already have.
        setAnswer((old) => ({ key, data: old?.key === key ? old.data : null, error }))
      } finally {
        busy = false
      }
    }

    void ask()
    const timer = setInterval(() => {
      const step = useStore.getState().status?.step
      if (busy || step === seen) return
      seen = step
      void ask()
    }, REFRESH_MS)
    return () => { stop.abort(); clearInterval(timer) }
  }, [key, attempt])

  const retry = useCallback(() => setAttempt((n) => n + 1), [])
  const current = answer?.key === key ? answer : null
  return { data: current?.data ?? null, error: current?.error ?? null, retry }
}
