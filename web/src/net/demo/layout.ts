// The same lists as tinyearth/layout.py, so the demo can run without the server that normally sends them.
import type { Layout } from '../types'

const DIRECTIONS = ['ahead', 'ahead right', 'right', 'behind right', 'behind', 'behind left', 'left', 'ahead left']
const CHANNELS = ['grass', 'berries', 'trees', 'water', 'slope', 'fire', 'object', 'grazer', 'predator', 'human']
const OBJECT = ['weight', 'length', 'hardness', 'sharpness', 'flexibility', 'food', 'wetness', 'burnability']
const NEIGHBOUR = [
  'ahead or behind', 'left or right', 'closeness', 'size', 'relatedness', 'same species', 'moving', 'using hands',
  'holding something', 'sharpness held',
]
const TONES = ['tone 1', 'tone 2', 'tone 3', 'tone 4']
const MOVES = ['stay', 'forward', 'left', 'right', 'back', 'sleep']
const HANDS = ['nothing', 'pick up', 'drop', 'eat', 'drink', 'hit', 'join', 'give', 'mate', 'rub']
const DRIVES = ['hunger', 'thirst', 'temperature', 'pain', 'tiredness', 'loneliness', 'offspring near']

const named = (prefix: string, names: string[]) => names.map((name) => `${prefix}${name}`)

const SENSES: [group: string, names: string[]][] = [
  ['sight', DIRECTIONS.flatMap((d) => ['near', 'far'].flatMap((ring) => CHANNELS.map((c) => `${c} ${d}, ${ring}`)))],
  ['body', [
    'grass here', 'berries here', 'tree here', 'water here', 'fire here', 'light', 'warmth of air', 'rain',
    'energy', 'body water', 'body warmth', 'tiredness', 'injury', 'illness', 'age', 'is female',
    'pregnant', 'milk', 'hands full', 'asleep', 'last feeling', 'constant',
  ]],
  ['held object', named('held: ', OBJECT)],
  ['object underfoot', named('underfoot: ', OBJECT)],
  ['nearest creature', named('nearest: ', NEIGHBOUR)],
  ['second creature', named('second: ', NEIGHBOUR)],
  ['hearing', named('hears ', TONES)],
  ['smell', named('smells ', [
    'grazer', 'predator', 'human', 'meat', 'smoke', 'berries', 'smell ahead', 'smell right',
  ])],
]

function groups(): Layout['groups'] {
  let start = 0
  return SENSES.map(([name, names]) => {
    start += names.length
    return [name, start - names.length, names.length]
  })
}

export const LAYOUT: Layout = {
  senses: SENSES.flatMap(([, names]) => names),
  groups: groups(),
  outputs: [
    ...named('move: ', MOVES), ...named('hand: ', HANDS), ...named('sound: ', ['silent', ...TONES]), 'expected future',
  ],
  moves: MOVES,
  hands: HANDS,
  sounds: ['silent', ...TONES],
  drives: DRIVES,
  traits: [
    'learn rate, actions', 'learn rate, neurons', 'trace length', 'patience', 'forgetting',
    'copying', 'boldness', 'mutation size', 'body size', 'insulation', 'sight', ...named('feels: ', DRIVES),
  ],
  origins: ['stone', 'wood', 'fibre', 'bone', 'hide', 'meat'],
  causes: ['alive', 'starved', 'thirst', 'cold', 'heat', 'injury', 'illness', 'age', 'removed'],
  species: ['grazer', 'predator', 'human'],
  hidden: [32, 32, 64],
  stepsPerDay: 240,
  daysPerYear: 12,
  adultYears: [1, 1.5, 15],
}
