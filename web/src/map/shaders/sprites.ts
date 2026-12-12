// Figures and loose things, drawn as screen-facing quads. With TILTED defined they stand on the 3D land.
import { BOX, BOX_Y, COLUMNS, FEET, ROWS, SHARP_ROW, THING_ROW } from '../markers'
import { FIGURES, SIGNS, glslPaints } from '../palette'
import { COMMON } from './common'

const f = (n: number) => n.toFixed(4)
const FEET_V = (FEET - BOX_Y) / BOX       // where the feet are, from the top of a tile, 0..1
const UNIT = 1 / BOX                      // one drawing unit, as a share of a tile

// Where on the screen a point of the world is, and how many screen pixels one cell is there.
const PLACE = /* glsl */ `
uniform float uViewHeight;   // CSS pixels
uniform float uLift;         // metres to world units in the tilted view

vec4 viewOf(vec2 cell) {
#ifdef TILTED
  float h = texture(uLand, cell / uSize).x;
  return modelViewMatrix * vec4(cell.x, h * uLift, cell.y, 1.0);
#else
  return modelViewMatrix * vec4(cell.x, -cell.y, 0.0, 1.0);
#endif
}

float pixelsPerCell(vec4 view) {
  float w = isOrthographic ? 1.0 : -view.z;
  return projectionMatrix[1][1] * uViewHeight * 0.5 / max(w, 1e-3);
}

// Moves a view-space point by screen pixels, x right and y down.
vec4 shifted(vec4 view, vec2 px, float scale) {
  view.xy += vec2(px.x, -px.y) / scale;
  return projectionMatrix * view;
}
`

const BLEND = /* glsl */ `
vec4 over(vec4 below, vec4 above) { return above + below * (1.0 - above.a); }
vec4 paint(vec3 colour, float alpha) { return vec4(colour * alpha, alpha); }

vec4 atlas(vec2 uv, float column, float row) {
  if (uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0) return vec4(0.0);
  vec4 s = texture(uMarkers, vec2((column + uv.x) / ${f(COLUMNS)}, (row + uv.y) / ${f(ROWS)}));
  return vec4(s.rgb * s.a, s.a);
}
`

export const CREATURE_VERTEX = /* glsl */ `
${COMMON}
${PLACE}
attribute vec4 aPlace;   // column, row, facing, size
attribute vec4 aLook;    // pose column, figure row, sound, selected
attribute vec4 aHeld;    // look (-1 none), hand x, hand y, stage
attribute vec4 aState;   // flags, species, asleep, spare
varying vec2 vPx;
varying float vTile;
varying float vDot;
varying float vFacing;
varying vec4 vLook;
varying vec4 vHeld;
varying vec4 vState;
varying vec3 vMul;
varying vec3 vAdd;

void main() {
  vec2 cell = aPlace.xy;
  vec4 view = viewOf(cell);
  float scale = pixelsPerCell(view);
  float tile = aPlace.w * max(scale, 10.0) * ${f(BOX / 100)};
  vDot = 1.0 - smoothstep(5.5, 9.0, scale);
  float pad = tile * (aLook.z > 0.5 ? 0.5 : 0.15);
  float across = max(tile * 0.5 + pad, 16.0);
  vec2 low = vec2(-across, -max(tile * ${f(FEET_V)} + pad + 20.0, 16.0));
  vec2 high = vec2(across, max(tile * ${f(1 - FEET_V)} + pad, 16.0));
  vPx = mix(low, high, position.xy);
  vTile = tile;
  vFacing = aPlace.z;
  vLook = aLook;
  vHeld = aHeld;
  vState = aState;
  lightAt(cell, vMul, vAdd);
  gl_Position = shifted(view, vPx, scale);
}
`

export const CREATURE_FRAGMENT = /* glsl */ `
${glslPaints({ rust: SIGNS.hurt, ink: SIGNS.ink, mark0: FIGURES.grazer.mark, mark1: FIGURES.predator.mark, mark2: FIGURES.human.mark })}
uniform sampler2D uMarkers;
uniform float uTime;
varying vec2 vPx;
varying float vTile;
varying float vDot;
varying float vFacing;
varying vec4 vLook;
varying vec4 vHeld;
varying vec4 vState;
varying vec3 vMul;
varying vec3 vAdd;
${BLEND}

vec4 badge(vec2 centre, float column, float row) {
  return atlas((vPx - centre) / 17.0 + 0.5, column, row);
}

void main() {
  if (vState.w > 0.5) discard;
  float tile = vTile;
  float figure = 1.0 - vDot;
  vec4 o = vec4(0.0);

  // A soft shadow under the feet.
  float under = length(vPx / vec2(tile * 0.3, tile * 0.07));
  o = over(o, paint(INK, 0.16 * (1.0 - smoothstep(0.6, 1.0, under)) * figure));

  // The selected one stands in a rust ring.
  if (vLook.w > 0.5) {
    float squash = mix(0.38, 1.0, vDot);
    float r = length(vec2(vPx.x, vPx.y / squash));
    float radius = mix(tile * 0.36, 10.5, vDot);
    o = over(o, paint(RUST, 1.0 - smoothstep(0.9, 1.9, abs(r - radius))));
  }

  // Sound: thin arcs spreading from the head.
  if (vLook.z > 0.5 && figure > 0.0) {
    vec2 fromHead = vPx - vec2(vFacing * tile * 0.2, -tile * 0.62);
    float r = length(fromHead);
    for (int k = 0; k < 2; k++) {
      float grow = fract(uTime * 0.9 + float(k) * 0.5);
      float radius = tile * (0.22 + 0.4 * grow);
      float arc = (1.0 - smoothstep(0.5, 1.4, abs(r - radius)))
                * smoothstep(0.35, 0.7, vFacing * fromHead.x / max(r, 1e-3));
      o = over(o, paint(INK, arc * (1.0 - grow) * 0.7 * figure));
    }
  }

  // The figure, mirrored when it faces left. Old ones are a little grey.
  vec2 uv = vec2(vFacing * vPx.x / tile + 0.5, vPx.y / tile + ${f(FEET_V)});
  vec4 body = atlas(uv, vLook.x, vLook.y);
  if (vHeld.w > 2.5) body.rgb = mix(body.rgb, vec3(dot(body.rgb, vec3(0.33))) * 1.1, 0.35);
  body.rgb = body.rgb * vMul + vAdd * body.a;
  o = over(o, body * figure);

  // What it holds, at its hand or mouth.
  if (vHeld.x > -0.5 && figure > 0.0) {
    vec2 hand = vec2(vFacing * (vHeld.y - 50.0), vHeld.z - ${f(FEET)}) * tile * ${f(UNIT)};
    float size = tile * 0.36 * ${f(100 * UNIT)};
    vec4 thing = atlas((vPx - hand) / size + 0.5, vHeld.x, ${f(THING_ROW)});
    thing.rgb = thing.rgb * vMul + vAdd * thing.a;
    o = over(o, thing * figure);
  }

  // Small signs above the head once the figures are large enough to read them.
  float signs = smoothstep(34.0, 44.0, tile) * figure;
  if (signs > 0.0) {
    int flags = int(vState.x + 0.5);
    float x = 0.0;
    vec2 top = vec2(0.0, -tile * 0.8 - 10.0);
    if ((flags & 20) != 0) { o = over(o, badge(top + vec2(x, 0.0), 6.0, ${f(THING_ROW)}) * signs); x += 18.0; }
    if ((flags & 2) != 0) { o = over(o, badge(top + vec2(x, 0.0), 6.0, ${f(SHARP_ROW)}) * signs); x += 18.0; }
    if ((flags & 1) != 0) { o = over(o, badge(top + vec2(x, 0.0), 7.0, ${f(THING_ROW)}) * signs); x += 18.0; }
    if (vState.z > 0.5) o = over(o, badge(top + vec2(x, 0.0), 7.0, ${f(SHARP_ROW)}) * signs);
  }

  // Far out, everyone is a coloured dot with an ink edge, so nobody disappears.
  if (vDot > 0.0) {
    vec3 mark = vState.y < 0.5 ? MARK0 : vState.y < 1.5 ? MARK1 : MARK2;
    float d = length(vPx);
    vec4 spot = paint(INK, 1.0 - smoothstep(4.8, 5.8, d));
    spot = over(spot, paint(mark, 1.0 - smoothstep(3.4, 4.3, d)));
    o = over(o, spot * vDot);
  }
  if (o.a < 0.004) discard;
  gl_FragColor = o;
}
`

// ---- things on the ground ----
export const THING_VERTEX = /* glsl */ `
${COMMON}
${PLACE}
attribute vec4 aThing;   // column, row, look, sharp (0 / 1)
attribute vec2 aShape;   // length in cells, angle
varying vec2 vPx;
varying float vSize;
varying float vFade;
varying vec4 vThing;
varying float vAngle;
varying vec3 vMul;
varying vec3 vAdd;

void main() {
  vec4 view = viewOf(aThing.xy);
  float scale = pixelsPerCell(view);
  vFade = smoothstep(11.0, 17.0, scale);
  vSize = max(aShape.x * scale, 9.0);
  vPx = (position.xy - 0.5) * vSize;
  vThing = aThing;
  vAngle = aShape.y;
  lightAt(aThing.xy, vMul, vAdd);
  gl_Position = vFade > 0.0 ? shifted(view, vPx, scale) : vec4(2.0, 2.0, 2.0, 1.0);
}
`

export const THING_FRAGMENT = /* glsl */ `
uniform sampler2D uMarkers;
varying vec2 vPx;
varying float vSize;
varying float vFade;
varying vec4 vThing;
varying float vAngle;
varying vec3 vMul;
varying vec3 vAdd;
${BLEND}

void main() {
  float c = cos(vAngle);
  float s = sin(vAngle);
  vec2 turned = vec2(c * vPx.x + s * vPx.y, -s * vPx.x + c * vPx.y);
  vec4 thing = atlas(turned / vSize + 0.5, vThing.z, vThing.w > 0.5 ? ${f(SHARP_ROW)} : ${f(THING_ROW)});
  thing.rgb = thing.rgb * vMul + vAdd * thing.a;
  thing *= vFade;
  if (thing.a < 0.004) discard;
  gl_FragColor = thing;
}
`
