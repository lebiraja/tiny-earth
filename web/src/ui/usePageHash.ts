import { useEffect } from 'react'
import { useStore, type Page } from '../store'

const PAGES: Page[] = ['map', 'family', 'discoveries', 'worlds', 'lab']

function pageInHash(): Page {
  const name = window.location.hash.slice(1)
  return PAGES.find((page) => page === name) ?? 'map'
}

/** The address and the store always name the same page, so back, forward and links all work. */
export function usePageHash(): void {
  const page = useStore((s) => s.page)
  const go = useStore((s) => s.go)

  useEffect(() => {
    const read = () => go(pageInHash())
    read()
    window.addEventListener('hashchange', read)
    return () => window.removeEventListener('hashchange', read)
  }, [go])

  useEffect(() => useStore.subscribe((now, before) => {
    if (now.page !== before.page && now.page !== pageInHash()) window.location.hash = now.page
  }), [])

  useEffect(() => {
    document.title = page === 'map' ? 'Tiny Earth' : `${page[0].toUpperCase()}${page.slice(1)}, Tiny Earth`
  }, [page])
}
