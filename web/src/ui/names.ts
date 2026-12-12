// Spoken names made from creature ids, so the same creature has the same name in every visit.
// A name is the creature's own syllable followed by its mother's, which is why brothers and
// sisters sound alike.

const STARTS = ['b', 'br', 'd', 'f', 'h', 'j', 'k', 'kr', 'l', 'm', 'n', 'r', 's', 't', 'th', 'v', 'w', 'y']
const VOWELS = ['a', 'e', 'i', 'o', 'u']
const ENDS = ['', '', '', 'l', 'm', 'n', 'r', 's']

/** Spreads neighbouring ids far apart, so twins do not get nearly the same syllable. */
function scramble(id: number): number {
  let x = (id + 0x9e3779b9) >>> 0
  x = Math.imul(x ^ (x >>> 16), 0x85ebca6b)
  x = Math.imul(x ^ (x >>> 13), 0xc2b2ae35)
  return (x ^ (x >>> 16)) >>> 0
}

export function ownSyllable(id: number): string {
  let x = scramble(id)
  const take = (parts: string[]) => {
    const part = parts[x % parts.length]
    x = Math.floor(x / parts.length)
    return part
  }
  return take(STARTS) + take(VOWELS) + take(ENDS)
}

/** `mother` is -1 for founders, who get a second syllable of their own. */
export function nameOf(id: number, mother: number): string {
  const second = mother >= 0 ? ownSyllable(mother) : ownSyllable(id ^ 0x5bd1e995)
  const name = ownSyllable(id) + second
  return name[0].toUpperCase() + name.slice(1)
}
