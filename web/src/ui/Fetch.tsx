import type { ReactNode } from 'react'
import type { Fetched } from './useFetched'

interface Props<T> {
  from: Fetched<T>
  /** What is being loaded, as in "Loading the family tree". */
  what: string
  children: (data: T) => ReactNode
}

/** Loading, failed, or the thing itself. Empty is for the caller, who knows what empty means. */
export function Fetch<T>({ from, what, children }: Props<T>) {
  if (from.data !== null) {
    return (
      <>
        {from.error && <Failure what={what} error={from.error} retry={from.retry} stale />}
        {children(from.data)}
      </>
    )
  }
  if (from.error) return <Failure what={what} error={from.error} retry={from.retry} />
  return <p className="quiet" role="status">Loading {what}</p>
}

interface FailureProps { what: string; error: string; retry: () => void; stale?: boolean }

function Failure({ what, error, retry, stale = false }: FailureProps) {
  return (
    <div className="failure" role="alert">
      <p>{stale ? `Could not refresh ${what}. This is what was there before.` : `Could not load ${what}.`}</p>
      <p className="small">{error}</p>
      <button type="button" className="button" onClick={retry}>Try again</button>
    </div>
  )
}

export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="empty">
      <p className="lead">{title}</p>
      {children && <p>{children}</p>}
    </div>
  )
}
