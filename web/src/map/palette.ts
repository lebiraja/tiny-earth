// Every colour of the painted map. Tuned to sit next to theme/tokens.css: sage paper, green-black ink, rust.

/** Paints for the ground shader. Each becomes a GLSL constant of the same name in capitals. */
export const GROUND = {
  paper: '#e3e7db',
  ink: '#1f2a24',
  sand: '#d9cba3',
  loam: '#a89a6c',
  hillDry: '#c2ad7c',
  hillWet: '#8f9468',
  stone: '#a39c8c',
  peak: '#c9c5b8',
  grassDry: '#b9b06a',
  grassLush: '#7f9c4e',
  grassDeep: '#56793f',
  scrub: '#6b7c42',
  litter: '#8d7248',
  frost: '#dfe6e2',
  shallow: '#9cc0bd',
  water: '#4f8ba0',
  deep: '#2b5f7d',
  ice: '#d3e1e2',
  snow: '#f3f5f0',
  snowShade: '#b5c5cf',
  ash: '#5a5850',
  char: '#34332e',
  ember: '#b8401c',
  flame: '#f2a23c',
  shade: '#55637a',
  sun: '#fff3d6',
  dusk: '#e9a778',
  night: '#46706f',
  nightFloor: '#0c2429',
  rain: '#50707f',
  rust: '#a4432a',
} as const

export type Season = 'spring' | 'summer' | 'autumn' | 'winter'

/** Leaves by season: [mostly, sometimes]. Trees pick between the two. `bare` is the share without leaves. */
export const LEAVES: Record<Season, { broad: [string, string]; pine: string; bush: string; bare: number }> = {
  spring: { broad: ['#8fae57', '#a9b867'], pine: '#4d6f4c', bush: '#7d9a50', bare: 0 },
  summer: { broad: ['#5f8a42', '#7a9748'], pine: '#3f6346', bush: '#65823f', bare: 0 },
  autumn: { broad: ['#c08a35', '#a8552c'], pine: '#466449', bush: '#96793a', bare: 0.12 },
  winter: { broad: ['#8d8256', '#7b7150'], pine: '#4a655a', bush: '#7d7650', bare: 0.85 },
}

export const PLANT = { wood: '#6a4f37', berry: '#a3262b' } as const

/** Coats, skin and cloth of the figures. `mark` is the dot used when zoomed far out. */
export const FIGURES = {
  grazer: { coat: '#b5864a', belly: '#e0cda2', dark: '#7a5729', mark: '#b07a22' },
  predator: { coat: '#7d7488', belly: '#c4bdc6', dark: '#4b4259', mark: '#6a558f' },
  human: { coat: '#b4573a', belly: '#d9a27a', dark: '#4a3326', mark: '#b8452a' },
} as const

/** Things lying on the ground or held, in layout.ORIGINS order: stone, wood, fibre, bone, hide, meat. */
export const THINGS = ['#8f958f', '#8a6238', '#a9a04f', '#e6dfc6', '#a9764a', '#a4483c'] as const

export const SIGNS = {
  ink: '#1f2a24',
  sheet: '#eef1e8',
  hurt: '#a4432a',
  ill: '#6f7d2f',
  expecting: '#a4432a',
} as const

/** Fog and the plain sky of the 3D view, by time of day. */
export const SKY = { day: '#c9d8dc', dusk: '#e2cdb9', night: '#1d383b' } as const

/** Light of the 3D view. The night keeps a blue-green moon and sky light so the land stays readable. */
export const LIGHT = {
  sunHigh: '#fff4e0',
  sunLow: '#ffb877',
  moon: '#a9c2d6',
  skyDay: '#c3d7df',
  skyNight: '#3c6a70',
  groundDay: '#6b6a4f',
  groundNight: '#22383a',
} as const

/** Plain colours for 3D surfaces whose textures or models have not arrived. */
export const PLAIN = {
  grass: '#6f8f45',
  dirt: '#8f7d58',
  rock: '#8c877b',
  sand: '#cdbd92',
  snow: '#eef1ee',
  mud: '#5f5440',
  water: '#2e6680',
  shallow: '#5f9a9c',
  leaf: '#5a7f3f',
  needle: '#3f6346',
  bark: '#6a4f37',
  stone: '#8f958f',
} as const

export function rgb(hex: string): [number, number, number] {
  const n = parseInt(hex.slice(1), 16)
  return [(n >> 16) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255]
}

/** `#define`-like GLSL constants, so shaders name their paints instead of holding numbers. */
export function glslPaints(paints: Record<string, string>): string {
  return Object.entries(paints)
    .map(([name, hex]) => {
      const upper = name.replace(/[A-Z]/g, (letter) => `_${letter}`).toUpperCase()
      return `const vec3 ${upper} = vec3(${rgb(hex).map((c) => c.toFixed(4)).join(', ')});`
    })
    .join('\n')
}

/**
 * Plant glyphs store drawing instructions instead of colours, because leaves change with the season:
 * red = how much leaf (the rest is wood), green = light and shade, blue = ink line.
 */
export function plantInk(leaf: number, light: number, ink: number): string {
  return `rgb(${[leaf, light, ink].map((part) => Math.round(part * 255)).join(' ')})`
}
