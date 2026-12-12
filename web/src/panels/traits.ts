// Inherited character in words. Ranges are those of TRAIT_TABLE in tinyearth/life/genome.py.

interface Trait { label: string; low: string; high: string; from: number; to: number; log?: boolean }

const TABLE: Record<string, Trait> = {
  'body size': { label: 'Body size', low: 'small', high: 'large', from: 0.7, to: 1.3 },
  insulation: { label: 'Coat', low: 'thin', high: 'thick', from: 0.5, to: 1.5 },
  sight: { label: 'Eyesight', low: 'weak', high: 'sharp', from: 0.5, to: 1.5 },
  boldness: { label: 'Choices', low: 'steady', high: 'restless', from: 0.2, to: 5, log: true },
  patience: { label: 'Looks ahead', low: 'a little', high: 'far', from: 0.8, to: 0.995 },
  'learn rate, actions': { label: 'Learns new responses', low: 'hardly', high: 'fast', from: 1e-5, to: 0.1, log: true },
  'learn rate, neurons': { label: 'Rewires its neurons', low: 'hardly', high: 'fast', from: 1e-5, to: 0.1, log: true },
  'trace length': { label: 'Links past to present', low: 'briefly', high: 'for long', from: 0, to: 0.98 },
  forgetting: { label: 'Forgets', low: 'slowly', high: 'quickly', from: 1e-6, to: 1e-2, log: true },
  copying: { label: 'Copies others', low: 'hardly', high: 'often', from: 0, to: 0.2 },
  'mutation size': { label: 'Children differ', low: 'slightly', high: 'strongly', from: 0.005, to: 0.2, log: true },
}

const RELIEFS: Record<string, string> = {
  hunger: 'Being fed',
  thirst: 'Drinking',
  temperature: 'Getting comfortable',
  pain: 'Healing',
  tiredness: 'Resting',
  loneliness: 'Getting near others',
  'offspring near': 'Getting near its young',
}

export interface Reading { name: string; label: string; word: string; place: number }

const clamp = (x: number) => Math.min(1, Math.max(0, x))

/** How it is built and how it learns. `place` is where it sits on the scale, 0 to 1. */
export function character(names: string[], values: number[]): Reading[] {
  return Object.entries(TABLE).flatMap(([name, { label, low, high, from, to, log }]) => {
    const value = values[names.indexOf(name)]
    if (value === undefined) return []
    const place = clamp(log
      ? Math.log(Math.max(value, from) / from) / Math.log(to / from)
      : (value - from) / (to - from))
    const word = place < 0.33 ? low : place > 0.67 ? high : 'in between'
    return [{ name, label, word, place }]
  })
}

/** How strongly each kind of relief steers its learning, from -2 (avoids it) to 2 (seeks it). */
export function rewards(names: string[], values: number[]): Reading[] {
  return Object.entries(RELIEFS).flatMap(([drive, label]) => {
    const value = values[names.indexOf(`feels: ${drive}`)]
    if (value === undefined) return []
    const word = value < -0.2 ? 'discourages' : value < 0.2 ? 'hardly counts' : value < 1.2 ? 'encourages' : 'strongly encourages'
    return [{ name: drive, label, word, place: clamp((value + 2) / 4) }]
  })
}
