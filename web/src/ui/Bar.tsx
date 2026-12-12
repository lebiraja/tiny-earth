interface Props {
  label: string
  value: number            // 0..1
  text: string
  /** Draws attention. The text should say why, so colour is not the only sign. */
  strong?: boolean
}

export function Bar({ label, value, text, strong = false }: Props) {
  const share = Math.min(1, Math.max(0, value))
  return (
    <div className={strong ? 'bar strong' : 'bar'}>
      <span className="bar-label">{label}</span>
      <span className="bar-track" role="meter" aria-label={label} aria-valuemin={0} aria-valuemax={100}
        aria-valuenow={Math.round(share * 100)} aria-valuetext={text}>
        <span className="bar-fill" style={{ transform: `scaleX(${share})` }} />
      </span>
      <span className="bar-text">{text}</span>
    </div>
  )
}
