// The shapes of the figures, as SVG paths in a box of 100 x 100 that faces right, feet at y = 94.
import type { Species } from '../net/types'

export const POSES = ['stand', 'walkA', 'walkB', 'sleep', 'eat', 'hit', 'carryA', 'carryB'] as const
export type Pose = (typeof POSES)[number]
export const BUILDS = ['female', 'male', 'young'] as const
export type Build = (typeof BUILDS)[number]

export type Paint = 'coat' | 'belly' | 'dark'
export interface Part {
  path: string
  paint: Paint
  width?: number        // drawn as a line this wide, otherwise filled
  turn?: Turn           // turned around a point, in degrees, clockwise
}
export type Turn = [degrees: number, x: number, y: number]
export interface Figure {
  parts: Part[]         // back to front
  marks: string[]       // fine ink lines on top: eyes, folds, the blow of a hit
  spots: string[]       // light dabs on the coat
}

type Legs = [farFront: string, farBack: string, nearFront: string, nearBack: string]

const line = (path: string, paint: Paint, width: number): Part => ({ path, paint, width })
const fill = (path: string, paint: Paint): Part => ({ path, paint })
const turned = (parts: Part[], turn: Turn): Part[] => parts.map((part) => ({ ...part, turn }))

const legsOf = (pose: Pose, legs: Record<'stand' | 'walkA' | 'walkB', Legs>): Legs => {
  if (pose === 'walkA' || pose === 'carryA' || pose === 'hit') return legs.walkA
  if (pose === 'walkB' || pose === 'carryB') return legs.walkB
  return legs.stand
}

const BLOW = ['M98 48 L107 44', 'M99 56 L109 57', 'M96 64 L105 69']

// ---- deer-like ----
const DEER_LEGS: Record<'stand' | 'walkA' | 'walkB', Legs> = {
  stand: ['M71 58 L74 76 L73 93', 'M36 60 L34 74 L38 93', 'M66 60 L67 77 L66 94', 'M30 58 L26 73 L29 94'],
  walkA: ['M70 58 L65 75 L57 91', 'M36 60 L39 75 L46 92', 'M66 60 L75 74 L81 93', 'M30 58 L20 73 L15 92'],
  walkB: ['M70 58 L77 73 L73 87', 'M36 60 L30 74 L25 89', 'M66 60 L67 77 L62 94', 'M30 58 L28 74 L34 94'],
}
const ANTLERS = 'M79 18 C74 13 77 9 73 4 M76 12 L84 6 M82 17 C86 12 92 12 91 5 M88 11 L96 10'

function deer(pose: Pose, build: Build): Figure {
  if (pose === 'sleep') {
    const antlers = build === 'male' ? [line('M72 73 C70 66 74 62 71 56 M72 64 L80 60', 'dark', 2.5)] : []
    return {
      parts: [
        ...antlers,
        fill('M18 78 C18 65 32 59 50 60 C68 60 80 66 80 78 C80 90 66 93 48 93 C30 93 18 90 18 78 Z', 'coat'),
        line('M34 91 L58 92', 'dark', 4.5),
        fill('M62 78 C66 72 76 72 82 78 L92 86 C93 90 88 93 84 92 L68 91 C61 88 60 82 62 78 Z', 'coat'),
        fill('M67 77 C60 73 59 67 61 64 C67 66 71 70 72 75 Z', 'belly'),
      ],
      marks: ['M76 82 C78 84 80 84 82 83'],
      spots: build === 'young' ? ['M34 70 h.1', 'M44 67 h.1', 'M54 69 h.1', 'M40 77 h.1'] : [],
    }
  }
  const [farFront, farBack, nearFront, nearBack] = legsOf(pose, DEER_LEGS)
  const head: Part[] = [
    fill('M63 49 C68 39 73 31 75 23 L85 28 C83 39 81 48 75 57 Z', 'coat'),
    ...(build === 'male' ? [line(ANTLERS, 'dark', 2.6)] : []),
    fill('M73 24 C74 17 82 15 87 19 L97 27 C98 31 94 33 90 32 L80 31 C75 30 73 28 73 24 Z', 'coat'),
    fill('M76 20 C69 18 66 13 67 9 C73 10 79 14 80 18 Z', 'belly'),
  ]
  const turn: Turn = [pose === 'eat' ? 84 : pose === 'hit' ? 36 : 0, 68, 52]
  return {
    parts: [
      line(farFront, 'dark', 4.5), line(farBack, 'dark', 4.5),
      fill('M23 50 C17 47 14 52 16 59 C20 59 24 57 26 54 Z', 'belly'),
      ...turned(head, turn),
      fill('M22 52 C24 41 38 40 52 42 C62 43 70 40 75 47 C78 55 70 63 60 64 C46 66 36 66 27 63 C21 60 20 56 22 52 Z', 'coat'),
      fill('M30 61 C40 58 54 58 64 60 C56 65 38 66 30 61 Z', 'belly'),
      line(nearFront, 'coat', 5), line(nearBack, 'coat', 5),
    ],
    marks: pose === 'hit' ? BLOW : pose === 'eat' ? [] : ['M83 22 h1.5'],
    spots: build === 'young' ? ['M34 50 h.1', 'M43 48 h.1', 'M52 50 h.1', 'M39 56 h.1', 'M49 57 h.1'] : [],
  }
}

// ---- wolf-like ----
const WOLF_LEGS: Record<'stand' | 'walkA' | 'walkB', Legs> = {
  stand: ['M73 60 L76 77 L75 93', 'M35 62 L32 76 L36 93', 'M67 62 L69 78 L67 94', 'M28 60 L22 74 L27 94'],
  walkA: ['M72 60 L66 76 L58 91', 'M35 62 L39 76 L47 92', 'M67 62 L77 75 L84 92', 'M28 60 L18 74 L11 91'],
  walkB: ['M72 60 L78 74 L73 88', 'M35 62 L28 75 L22 89', 'M67 62 L68 78 L63 94', 'M28 60 L27 75 L34 94'],
}

function wolf(pose: Pose, build: Build): Figure {
  if (pose === 'sleep') {
    return {
      parts: [
        fill('M16 80 C15 68 30 61 48 62 C66 62 79 68 80 80 C80 91 66 94 48 94 C30 94 17 92 16 80 Z', 'coat'),
        fill('M18 82 C10 88 22 97 44 94 C54 93 58 89 54 87 C42 89 30 88 18 82 Z', 'dark'),
        fill('M58 80 C60 72 70 71 76 76 L92 85 C93 90 88 92 82 91 L66 91 C59 89 57 85 58 80 Z', 'coat'),
        fill('M60 77 L57 65 L68 73 Z', 'dark'), fill('M67 74 L69 63 L75 75 Z', 'dark'),
      ],
      marks: ['M72 82 C74 84 76 84 78 83'],
      spots: [],
    }
  }
  const [farFront, farBack, nearFront, nearBack] = legsOf(pose, WOLF_LEGS)
  const head: Part[] = [
    fill('M64 47 C69 40 75 35 80 33 L87 46 C85 55 79 63 70 63 Z', 'coat'),
    ...(build === 'male' ? [fill('M64 46 C70 39 77 39 81 46 L77 51 L77 58 L71 57 L69 63 L64 56 Z', 'dark')] : []),
    fill('M84 30 L88 19 L92 32 Z', 'dark'),
    fill('M76 36 C77 28 85 27 90 31 L103 40 C104 44 100 46 96 45 L88 48 C80 49 75 44 76 36 Z', 'coat'),
    fill('M88 42 L102 42 C102 45 99 46 96 45 L88 48 C85 47 85 44 88 42 Z', 'belly'),
    fill('M77 34 L75 20 L86 29 Z', 'dark'),
  ]
  const turn: Turn = [pose === 'eat' ? 66 : pose === 'hit' ? 12 : pose === 'stand' ? 0 : 8, 70, 52]
  return {
    parts: [
      line(farFront, 'dark', 5), line(farBack, 'dark', 5),
      fill('M24 53 C12 54 3 62 -1 75 C8 79 19 71 28 63 Z', 'dark'),
      ...turned(head, turn),
      fill('M20 56 C22 46 36 44 50 46 C62 45 72 43 77 50 C80 58 74 66 64 67 C50 66 40 66 28 67 C20 66 18 62 20 56 Z', 'coat'),
      fill('M24 52 C34 45 56 45 70 47 C58 52 38 53 24 52 Z', 'dark'),
      line(nearFront, 'coat', 5.6), line(nearBack, 'coat', 5.6),
    ],
    marks: pose === 'hit' ? BLOW : pose === 'eat' ? [] : ['M88 35 l2 .8'],
    spots: [],
  }
}

// ---- human ----
interface Limbs { legs: [far: string, near: string]; arms: [far: string, near: string] }
const STILL: Limbs['legs'] = ['M57 58 L58 76 L58 93 l4 1', 'M47 58 L46 76 L45 93 l4 1']
const STRIDE: Limbs['legs'] = ['M55 58 L46 74 L34 91 l4 2', 'M50 58 L62 74 L69 92 l4 0']
const PASS: Limbs['legs'] = ['M55 58 L60 73 L50 86 l4 2', 'M49 58 L50 76 L48 93 l4 1']
const LIMBS: Record<Exclude<Pose, 'sleep'>, Limbs> = {
  stand: { legs: STILL, arms: ['M60 34 L64 47 L63 59', 'M45 34 L41 47 L43 60'] },
  walkA: { legs: STRIDE, arms: ['M59 34 L66 45 L74 52', 'M46 34 L38 46 L34 57'] },
  walkB: { legs: PASS, arms: ['M59 34 L59 47 L64 57', 'M46 34 L46 47 L50 58'] },
  eat: { legs: STILL, arms: ['M60 34 L68 43 L70 30', 'M46 35 L56 48 L67 31'] },
  hit: { legs: STRIDE, arms: ['M60 34 L70 43 L80 42', 'M46 34 L35 22 L42 7'] },
  carryA: { legs: STRIDE, arms: ['M60 34 L67 47 L77 44', 'M46 35 L55 51 L74 48'] },
  carryB: { legs: PASS, arms: ['M60 34 L67 47 L77 44', 'M46 35 L55 51 L74 48'] },
}

function head(x: number, y: number, size: number): string {
  return `M${x - size} ${y} a${size} ${size} 0 1 0 ${2 * size} 0 a${size} ${size} 0 1 0 ${-2 * size} 0 Z`
}

function human(pose: Pose, build: Build): Figure {
  if (pose === 'sleep') {
    return {
      parts: [
        line('M70 84 L84 80 L97 90', 'belly', 6), line('M70 89 L86 91 L98 92', 'belly', 6),
        fill('M33 79 C42 73 62 74 74 78 L75 93 C60 95 42 95 33 92 Z', 'coat'),
        fill(head(22, 83, 10), 'belly'),
        fill('M12 84 C9 72 24 70 29 76 C22 77 20 83 20 93 C14 92 12 88 12 84 Z', 'dark'),
        line('M42 81 L52 88 L61 86', 'belly', 5),
      ],
      marks: ['M25 82 C26 83 28 83 29 82'],
      spots: [],
    }
  }
  const { legs, arms } = LIMBS[pose]
  const young = build === 'young'
  const hem = build === 'female' ? 68 : 60
  const tunic = `M43 30 C47 27 58 27 62 30 L66 ${hem} C59 ${hem + 4} 46 ${hem + 4} 40 ${hem} Z`
  const hair = build === 'female'
    ? [line('M44 14 C36 22 38 34 37 45', 'dark', 5.5), fill('M42 18 C38 3 62 0 64 12 C57 10 51 12 49 15 C48 20 46 24 43 25 Z', 'dark')]
    : [fill('M42 18 C39 4 61 1 63 11 C57 10 52 11 49 14 L46 22 Z', 'dark')]
  const beard = build === 'male' ? [fill('M52 21 L64 18 C64 26 59 31 53 28 Z', 'dark')] : []
  return {
    parts: [
      line(arms[0], 'belly', 5), line(legs[0], 'belly', 6.4),
      line(legs[1], 'belly', 7),
      fill(tunic, 'coat'),
      fill(head(53, 17, young ? 12 : 10.5), 'belly'),
      ...hair, ...beard,
      line(arms[1], 'belly', 5.6),
    ],
    marks: ['M59 16 h1.6', `M42 48 C48 51 58 51 65 48`, ...(pose === 'hit' ? ['M30 2 L24 -4', 'M24 12 L15 10'] : [])],
    spots: [],
  }
}

export function figure(species: Species, pose: Pose, build: Build): Figure {
  return [deer, wolf, human][species](pose, build)
}

/** Where a held thing is drawn, in the same box. Animals carry in the mouth. */
const HANDS: Record<'mouth' | 'hand', Partial<Record<Pose, [x: number, y: number]>>> = {
  mouth: { eat: [86, 88] },
  hand: { eat: [70, 27], hit: [43, 3] },
}

const CARRIED: [x: number, y: number][] = [[99, 33], [99, 46], [77, 45]]

export function handAt(species: Species, pose: Pose): [x: number, y: number] {
  return (species === 2 ? HANDS.hand[pose] : HANDS.mouth[pose]) ?? CARRIED[species]
}

/** The pose that fits what the body is doing. `stride` flips between the two steps of walking. */
export function poseOf(move: number, hand: number, holding: boolean, walking: boolean, stride: boolean): Pose {
  if (move === 5) return 'sleep'
  if (hand === 5) return 'hit'
  if (hand === 3 || hand === 4) return 'eat'
  if (walking) return holding ? (stride ? 'carryA' : 'carryB') : stride ? 'walkA' : 'walkB'
  return holding ? 'carryB' : 'stand'
}
