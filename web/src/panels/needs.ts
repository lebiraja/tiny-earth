// Words for the seven need levels. They are measurements of the body and its surroundings, so the
// labels name what is measured and never a feeling.

const LABELS: Record<string, string> = {
  hunger: 'Lacks food',
  thirst: 'Lacks water',
  temperature: 'Too cold or hot',
  pain: 'Body damage',
  tiredness: 'Lacks sleep',
  loneliness: 'Far from others',
  'offspring near': 'Far from its young',
}

export const DIRE = 0.7

export const needLabel = (drive: string) => LABELS[drive] ?? drive

export function needText(level: number): string {
  if (level >= DIRE) return 'Dire'
  if (level >= 0.4) return 'Rising'
  return level >= 0.15 ? 'Slight' : 'None'
}
