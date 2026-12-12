interface Props<T extends string | number> {
  name: string
  label: string
  options: readonly { value: T; text: string }[]
  value: T | null
  onChange: (value: T) => void
  disabled?: boolean
}

/** One row of radio buttons drawn as a single control. Arrow keys work because they are real radios. */
export function Choices<T extends string | number>({ name, label, options, value, onChange, disabled }: Props<T>) {
  return (
    <fieldset className="choices" disabled={disabled}>
      <legend className="hidden">{label}</legend>
      {options.map((option) => (
        <label key={option.value}>
          <input type="radio" name={name} checked={option.value === value} onChange={() => onChange(option.value)} />
          <span>{option.text}</span>
        </label>
      ))}
    </fieldset>
  )
}
