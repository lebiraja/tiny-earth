// GLSL shared by every map shader: the world's uniforms, noise, smooth texture reads and the light of the hour.
import { GROUND, PLANT, glslPaints } from '../palette'

export const COMMON = /* glsl */ `
${glslPaints(GROUND)}
${glslPaints(PLANT)}

uniform sampler2D uLand;          // height (m), slope along columns, slope along rows, hollowness
uniform sampler2D uGround;        // water (0..2 m as 0..1), soil, snow, grass
uniform sampler2D uWeather;       // ash, fire, cloud, rain
uniform sampler2D uWeatherBefore;
uniform sampler2D uPlants;        // tree, bush, fruit, litter
uniform float uSize;
uniform float uBlend;
uniform vec3 uRange;
uniform vec4 uSun;
uniform vec4 uSeason;
uniform vec3 uLeafA;
uniform vec3 uLeafB;
uniform vec3 uPine;
uniform vec3 uBush;
uniform float uBare;
uniform float uCold;
uniform float uGlow;
uniform float uRain;
uniform vec2 uWind;
uniform vec2 uDrift;
uniform float uTime;
uniform float uMotion;

float hash(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

float vnoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), u.x),
             mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x), u.y);
}

float fbm(vec2 p) {
  float sum = 0.0;
  float share = 0.5;
  for (int i = 0; i < 4; i++) {
    sum += share * vnoise(p);
    p = p * 2.03 + 17.1;
    share *= 0.5;
  }
  return sum / 0.9375;
}

// A smooth (B-spline) read from four bilinear ones. cell: map cells, texel centres at i + 0.5.
vec4 cubic(sampler2D map, vec2 cell) {
  vec2 p = cell - 0.5;
  vec2 i = floor(p);
  vec2 f = p - i;
  vec2 f2 = f * f;
  vec2 f3 = f2 * f;
  vec2 w0 = (1.0 - 3.0 * f + 3.0 * f2 - f3) / 6.0;
  vec2 w1 = (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0;
  vec2 w2 = (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3) / 6.0;
  vec2 w3 = f3 / 6.0;
  vec2 g0 = w0 + w1;
  vec2 g1 = w2 + w3;
  vec2 h0 = (i - 0.5 + w1 / g0) / uSize;
  vec2 h1 = (i + 1.5 + w3 / g1) / uSize;
  return g0.y * (g0.x * texture(map, h0) + g1.x * texture(map, vec2(h1.x, h0.y)))
       + g1.y * (g0.x * texture(map, vec2(h0.x, h1.y)) + g1.x * texture(map, h1));
}

vec4 weatherAt(vec2 cell, float lod) {
  vec2 uv = cell / uSize;
  return mix(textureLod(uWeatherBefore, uv, lod), textureLod(uWeather, uv, lod), uBlend);
}

// Noise that keeps the same size on screen at every zoom: two octaves anchored to the map, crossfaded.
// px = screen pixels per cell, grain = wanted size in screen pixels.
float steady(vec2 cell, float px, float grain) {
  float level = log2(grain / max(px, 1e-3));
  float near = exp2(floor(level));
  float f = fract(level);
  return mix(vnoise(cell / near), vnoise(cell / (near * 2.0) + 41.3), f);
}

// The light of the hour: colour = colour * mul + add. Night is a deep blue-green, never black.
void lightAt(vec2 cell, out vec3 mul, out vec3 add) {
  float day = uSun.w;
  float low = (1.0 - smoothstep(0.0, 0.3, abs(uSun.z - 0.06))) * step(-0.15, uSun.z);
  mul = mix(NIGHT, vec3(1.0), day) * mix(vec3(1.0), DUSK * 1.15, low * 0.35);
  add = NIGHT_FLOOR * (1.0 - day) * 0.7;
  if (uGlow > 0.0) {
    float glow = weatherAt(cell, 2.5).g * 0.7 + weatherAt(cell, 4.0).g * 1.6;
    float dark = 0.3 + 0.7 * (1.0 - day);
    add += mix(EMBER, FLAME, 0.45) * glow * 0.6 * dark;
    mul = mix(mul, vec3(1.0), clamp(glow * 1.6, 0.0, 1.0) * (1.0 - day));
  }
}
`
