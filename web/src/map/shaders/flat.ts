// Shaders of the flat map: the ground with its frame, the plant glyphs, and rain over everything.
import { GLYPH, GLYPH_COLUMNS, GLYPH_ROWS } from '../glyphs'
import { GROUND, PLANT, glslPaints } from '../palette'
import { COMMON } from './common'
import { GROUND_PAINT } from './ground'

const f = (n: number) => n.toFixed(4)

export const GROUND_VERTEX = /* glsl */ `
varying vec2 vCell;
void main() {
  vCell = vec2(position.x, -position.y);
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`

export const GROUND_FRAGMENT = /* glsl */ `
${GROUND_PAINT}
uniform float uPixel;
varying vec2 vCell;

// A surveyor's border just outside the map: a thin line, then a band of alternating ink every 8 cells.
vec4 border(vec2 cell, float beyond, vec2 outside) {
  float aa = 0.7;
  float line = 1.0 - smoothstep(1.4 - aa, 1.4 + aa, beyond);
  float band = smoothstep(5.0 - aa, 5.0 + aa, beyond) * (1.0 - smoothstep(11.0 - aa, 11.0 + aa, beyond));
  float edges = (1.0 - smoothstep(0.6, 1.4, abs(beyond - 5.6))) + (1.0 - smoothstep(0.6, 1.4, abs(beyond - 10.4)));
  float along = outside.x > outside.y ? cell.y : cell.x;
  float corner = step(0.0, min(outside.x, outside.y));
  float filled = max(mod(floor(along / 8.0), 2.0), corner);
  float ink = max(line, band * max(filled, clamp(edges, 0.0, 1.0)));
  float alpha = max(ink, band);
  return vec4(mix(PAPER, INK, ink) * alpha, alpha);
}

void main() {
  vec2 outside = max(-vCell, vCell - uSize);
  float beyond = max(outside.x, outside.y) * uPixel;
  if (beyond > 0.0) {
    vec4 framed = border(vCell, beyond, outside);
    if (framed.a < 0.004) discard;
    gl_FragColor = framed;
    return;
  }
  gl_FragColor = vec4(paintGround(vCell, uPixel), 1.0);
}
`

// Up to two trees and one bush per cell, made in the shader from the plant layers: no buffers, and only
// the cells in view are drawn. Instances go row by row, so trees further south overlap those behind.
export const PLANT_VERTEX = /* glsl */ `
${COMMON}
uniform vec2 uOrigin;
uniform float uSpan;
uniform float uPixel;
varying vec2 vLocal;
varying float vGlyph;
varying vec3 vTint;
varying float vBerries;
varying float vSnow;
varying float vFade;
varying vec3 vMul;
varying vec3 vAdd;

void main() {
  int id = gl_InstanceID;
  int slot = id % 3;
  int place = id / 3;
  int span = int(uSpan);
  ivec2 at = ivec2(int(uOrigin.x) + place % span, int(uOrigin.y) + place / span);
  vFade = smoothstep(7.0, 12.0, uPixel);
  int size = int(uSize);
  if (at.x < 0 || at.y < 0 || at.x >= size || at.y >= size || vFade <= 0.0) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }
  vec4 plants = texelFetch(uPlants, at, 0);
  vec2 cell = vec2(at);
  float r1 = hash(cell + float(slot) * 7.31);
  float r2 = hash(cell * 1.7 + float(slot) * 3.1 + 5.0);
  bool tree = slot < 2;
  float amount = tree ? plants.x : plants.y;
  float need = slot == 0 ? 0.08 + r1 * 0.3 : slot == 1 ? 0.45 + r1 * 0.4 : 0.06 + r1 * 0.35;
  float grown = smoothstep(need, need + 0.2, amount);
  if (grown <= 0.0) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  float height = texelFetch(uLand, at, 0).x;
  float high = smoothstep(0.5, 0.8, (height - uRange.x) / max(uRange.y - uRange.x, 1.0));
  bool pine = tree && r2 < 0.25 + high * 0.7;
  bool bare = !pine && hash(cell + 11.0 + float(slot)) < uBare;
  float glyph = tree
    ? (pine ? ${f(GLYPH.pine)} : bare ? ${f(GLYPH.bareTree)} : r2 < 0.65 ? ${f(GLYPH.round)} : ${f(GLYPH.tall)})
    : (bare ? ${f(GLYPH.bareBush)} : r1 < 0.5 ? ${f(GLYPH.bush)} : ${f(GLYPH.wideBush)});
  vGlyph = glyph;
  vTint = pine ? uPine : tree ? mix(uLeafA, uLeafB, hash(cell + 3.7)) : uBush;
  vBerries = tree || bare ? 0.0 : smoothstep(0.08, 0.45, plants.z);
  vSnow = texelFetch(uGround, at, 0).z;

  float scale = (tree ? 1.3 + 0.9 * amount : 0.8 + 0.5 * amount) * (0.85 + 0.3 * r2) * mix(0.4, 1.0, grown);
  vec2 foot = cell + 0.5 + (vec2(hash(cell + float(slot)), hash(cell * 2.3 + float(slot))) - 0.5) * 0.6
            + vec2(0.0, slot == 1 ? 0.25 : -0.1);
  vLocal = vec2(position.x, 0.94 - position.y);
  lightAt(foot, vMul, vAdd);
  vec2 world = vec2(foot.x + (position.x - 0.5) * scale, -foot.y + (position.y - 0.06) * scale);
  gl_Position = projectionMatrix * modelViewMatrix * vec4(world, 0.0, 1.0);
}
`

export const PLANT_FRAGMENT = /* glsl */ `
${glslPaints({ pWood: PLANT.wood, pBerry: PLANT.berry, pInk: GROUND.ink, pSnow: GROUND.snow })}
uniform sampler2D uGlyphs;
varying vec2 vLocal;
varying float vGlyph;
varying vec3 vTint;
varying float vBerries;
varying float vSnow;
varying float vFade;
varying vec3 vMul;
varying vec3 vAdd;

vec4 glyphAt(float glyph) {
  vec2 tile = vec2(mod(glyph, ${f(GLYPH_COLUMNS)}), floor(glyph / ${f(GLYPH_COLUMNS)}));
  return texture(uGlyphs, (tile + clamp(vLocal, 0.0, 1.0)) / vec2(${f(GLYPH_COLUMNS)}, ${f(GLYPH_ROWS)}));
}

// The atlas holds how to paint: red = leaf share, green = light, blue = ink.
vec3 decode(vec4 s, vec3 leaf) {
  vec3 colour = mix(P_WOOD * (0.6 + 0.8 * s.g), leaf * (0.55 + 0.75 * s.g), s.r);
  return mix(colour, P_INK, s.b);
}

void main() {
  vec4 s = glyphAt(vGlyph);
  vec3 colour = decode(s, vTint);
  colour = mix(colour, P_SNOW, vSnow * smoothstep(0.5, 0.85, s.g) * s.r * 0.8);
  float alpha = s.a;
  if (vBerries > 0.0) {
    vec4 b = glyphAt(${f(GLYPH.berries)});
    colour = mix(colour, decode(b, P_BERRY * 1.6), b.a * vBerries);
    alpha = max(alpha, b.a * vBerries);
  }
  alpha *= vFade;
  if (alpha < 0.01) discard;
  gl_FragColor = vec4((colour * vMul + vAdd) * alpha, alpha);
}
`

// Rain as fine slanted strokes, snow as slow flakes, both fixed to the screen.
export const RAIN_VERTEX = /* glsl */ `
varying vec2 vScreen;
void main() {
  vScreen = position.xy;
  gl_Position = vec4(position.xy * 2.0 - 1.0, 0.0, 1.0);
}
`

export const RAIN_FRAGMENT = /* glsl */ `
${COMMON}
uniform vec3 uView;      // column and row at the top left of the screen, CSS pixels per cell
uniform vec2 uScreen;    // CSS pixels
varying vec2 vScreen;

void main() {
  vec2 px = vec2(vScreen.x, 1.0 - vScreen.y) * uScreen;
  vec2 cell = uView.xy + px / uView.z;
  float rain = weatherAt(cell, 1.5).w;
  if (rain < 0.02) discard;
  float time = uTime * uMotion;
  vec2 s = vec2(px.x, -px.y);
  vec4 o = vec4(0.0);
  if (uCold < 0.5) {
    s.x += s.y * clamp(uWind.x * 0.4, -0.5, 0.5) + 0.25 * s.y;
    float column = floor(s.x / 9.0);
    float y = s.y + time * 560.0 * (0.85 + hash(vec2(column, 1.0)) * 0.4) + hash(vec2(column, 2.0)) * 400.0;
    float row = floor(y / 46.0);
    vec2 f = vec2(fract(s.x / 9.0), fract(y / 46.0));
    float present = step(hash(vec2(column, row)), rain * 0.75);
    float line = (1.0 - smoothstep(0.05, 0.13, abs(f.x - 0.5))) * smoothstep(0.0, 0.08, f.y) * (1.0 - smoothstep(0.28, 0.38, f.y));
    o = vec4(RAIN, 1.0) * line * present * 0.5;
  } else {
    vec2 drift = s + vec2(sin(time * 0.7 + s.y * 0.02) * 6.0, time * 40.0);
    vec2 i = floor(drift / 14.0);
    vec2 f = fract(drift / 14.0) - 0.5 - (vec2(hash(i), hash(i + 4.0)) - 0.5) * 0.5;
    float present = step(hash(i + 9.0), rain * 0.8);
    float flake = 1.0 - smoothstep(0.06, 0.12, length(f));
    o = vec4(SNOW, 1.0) * flake * present * 0.85;
  }
  vec3 mul;
  vec3 add;
  lightAt(cell, mul, add);
  o.rgb = o.rgb * mul + add * o.a;
  gl_FragColor = o;
}
`
