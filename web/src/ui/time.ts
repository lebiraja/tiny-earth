import type { Layout, Season } from '../net/types'

export const SEASONS: Season[] = ['spring', 'summer', 'autumn', 'winter']

export interface WorldDate { year: number; season: Season; day: number; hour: number }

type Calendar = Pick<Layout, 'stepsPerDay' | 'daysPerYear'>

/** Years and days count from 1, as people count them. */
export function dateOf(step: number, { stepsPerDay, daysPerYear }: Calendar): WorldDate {
  const days = Math.floor(step / stepsPerDay)
  const dayOfYear = days % daysPerYear
  const seasonLength = daysPerYear / SEASONS.length
  return {
    year: Math.floor(days / daysPerYear) + 1,
    season: SEASONS[Math.floor(dayOfYear / seasonLength)],
    day: Math.floor(dayOfYear % seasonLength) + 1,
    hour: Math.floor(((step % stepsPerDay) / stepsPerDay) * 24),
  }
}

export function dateWords(step: number, calendar: Calendar | null): string {
  if (!calendar) return `step ${step.toLocaleString('en')}`
  const { year, season } = dateOf(step, calendar)
  return `${season} of year ${year}`
}

export function dayWords(step: number, calendar: Calendar | null): string {
  if (!calendar) return ''
  const { year, season, day } = dateOf(step, calendar)
  return `${season[0].toUpperCase()}${season.slice(1)}, day ${day}, year ${year}`
}

export function ageWords(years: number, daysPerYear: number): string {
  if (years >= 2) return `${Math.floor(years)} years old`
  if (years >= 1) return '1 year old'
  const days = Math.floor(years * daysPerYear)
  return days === 1 ? '1 day old' : `${days} days old`
}

export const clockWords = (clock: number) => `${String(Math.floor(clock) % 24).padStart(2, '0')}:00`
