import { useId, type KeyboardEvent, type ReactNode } from 'react'

interface Props<T extends string> {
  label: string
  tabs: readonly { id: T; text: string }[]
  open: T
  onOpen: (tab: T) => void
  children: ReactNode
}

export function Tabs<T extends string>({ label, tabs, open, onOpen, children }: Props<T>) {
  const base = useId()

  const move = (event: KeyboardEvent<HTMLDivElement>) => {
    const step = event.key === 'ArrowRight' ? 1 : event.key === 'ArrowLeft' ? -1 : 0
    if (step === 0) return
    const at = tabs.findIndex((tab) => tab.id === open)
    const next = tabs[(at + step + tabs.length) % tabs.length]
    onOpen(next.id)
    document.getElementById(`${base}-${next.id}`)?.focus()
  }

  return (
    <>
      <div className="tabs" role="tablist" aria-label={label} onKeyDown={move}>
        {tabs.map(({ id, text }) => (
          <button key={id} type="button" role="tab" id={`${base}-${id}`} aria-selected={id === open}
            aria-controls={`${base}-panel`} tabIndex={id === open ? 0 : -1} onClick={() => onOpen(id)}>
            {text}
          </button>
        ))}
      </div>
      <div className="tab-panel" role="tabpanel" id={`${base}-panel`} aria-labelledby={`${base}-${open}`}>
        {children}
      </div>
    </>
  )
}
