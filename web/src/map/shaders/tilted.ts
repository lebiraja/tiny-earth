// GLSL added to three's standard material for the 3D land and water. The ground textures are blended
// per pixel from the same fields the flat map paints with.
import { COMMON } from './common'

export const LAND_VERTEX_HEAD = /* glsl */ `
varying vec2 vCell;
varying float vHeight;
varying float vUp;
`

export const LAND_VERTEX_BODY = /* glsl */ `
vCell = transformed.xz;
vHeight = transformed.y;
vUp = objectNormal.y;
`

export const LAND_FRAGMENT_HEAD = /* glsl */ `
${COMMON}
varying vec2 vCell;
varying float vHeight;
varying float vUp;
uniform sampler2D uGrass;
uniform sampler2D uDirt;
uniform sampler2D uRock;
uniform sampler2D uSand;
uniform sampler2D uSnow;
uniform sampler2D uMud;
uniform sampler2D uSoftNormal;
uniform sampler2D uRockNormal;
uniform float uMetresPerUnit;

// Six shares of ground, in the order grass, dirt, rock, sand, snow, mud, summing to one.
void groundShares(out float s[6], out vec4 fields, out vec4 weather) {
  vec2 uv = vCell / uSize;
  fields = texture(uGround, uv);
  weather = mix(texture(uWeatherBefore, uv), texture(uWeather, uv), uBlend);
  float metres = vHeight * uMetresPerUnit;
  float h01 = clamp((metres - uRange.x) / max(uRange.y - uRange.x, 1.0), 0.0, 1.0);
  float steep = 1.0 - vUp;
  float wobble = vnoise(vCell * 0.35) - 0.5;
  s[3] = (1.0 - smoothstep(0.4, 1.6, metres + wobble)) * (1.0 - fields.w);
  s[5] = smoothstep(0.55, 0.9, fields.y + wobble * 0.3) * (1.0 - s[3]) * 0.8;
  s[0] = smoothstep(0.05, 0.6, fields.w + wobble * 0.2) * (1.0 - uSeason.w * 0.3);
  s[1] = 0.3 + weather.x;
  s[2] = smoothstep(0.22, 0.45, steep + wobble * 0.1) * 2.0 + smoothstep(0.75, 0.95, h01);
  s[4] = smoothstep(0.15, 0.45, fields.z + wobble * 0.3) * 3.0;
  float sum = 0.0;
  for (int i = 0; i < 6; i++) { s[i] = s[i] * s[i]; sum += s[i]; }
  for (int i = 0; i < 6; i++) s[i] /= sum;
}

vec3 perturbGround(vec3 eye, vec3 surface, vec3 mapN, vec2 uv) {
  vec3 q0 = dFdx(eye);
  vec3 q1 = dFdy(eye);
  vec2 st0 = dFdx(uv);
  vec2 st1 = dFdy(uv);
  vec3 q1perp = cross(q1, surface);
  vec3 q0perp = cross(surface, q0);
  vec3 T = q1perp * st0.x + q0perp * st1.x;
  vec3 B = q1perp * st0.y + q0perp * st1.y;
  float det = max(dot(T, T), dot(B, B));
  float scale = det == 0.0 ? 0.0 : inversesqrt(det);
  return normalize(T * (mapN.x * scale) + B * (mapN.y * scale) + surface * mapN.z);
}
`

// Replaces <map_fragment>: the blended colour, darker when wet, ash where it burnt.
export const LAND_COLOUR = /* glsl */ `
float shares[6];
vec4 fields;
vec4 weather;
groundShares(shares, fields, weather);
vec2 groundUv = vCell * 0.5;
vec2 farUv = vCell * 0.13 + 0.37;
float far = smoothstep(30.0, 90.0, length(vViewPosition));
#define LAYER(map) mix(texture(map, groundUv).rgb, texture(map, farUv).rgb, far * 0.6)
vec3 ground = LAYER(uGrass) * shares[0] + LAYER(uDirt) * shares[1] + LAYER(uRock) * shares[2]
            + LAYER(uSand) * shares[3] + LAYER(uSnow) * shares[4] + LAYER(uMud) * shares[5];
#undef LAYER
ground *= mix(vec3(1.0), uLeafA * 1.6, (uSeason.z + uSeason.w) * 0.25 * shares[0]);
ground *= 0.88 + 0.24 * vnoise(vCell * 0.07);
float wetness = smoothstep(0.5, 1.0, fields.y) + smoothstep(0.02, 0.06, fields.x * 2.0) + weather.w * 0.5;
ground *= mix(1.0, 0.62, clamp(wetness, 0.0, 1.0) * (1.0 - shares[4]));
ground = mix(ground, ground * 0.25, smoothstep(0.05, 0.5, weather.x));
diffuseColor.rgb *= ground;
`

// Replaces <roughnessmap_fragment>.
export const LAND_ROUGHNESS = /* glsl */ `
float roughnessFactor = dot(vec3(shares[0], shares[1], shares[2]), vec3(0.92, 0.95, 0.8))
                      + dot(vec3(shares[3], shares[4], shares[5]), vec3(0.95, 0.5, 0.45));
roughnessFactor = mix(roughnessFactor, 0.3, clamp(wetness, 0.0, 1.0) * 0.6);
`

// Replaces <normal_fragment_maps>: soft ground and rock have their own normal maps, snow is smooth.
export const LAND_NORMAL = /* glsl */ `
vec3 softN = texture(uSoftNormal, groundUv).xyz * 2.0 - 1.0;
vec3 rockN = texture(uRockNormal, groundUv).xyz * 2.0 - 1.0;
vec3 mapN = normalize(mix(softN, rockN, shares[2]) * vec3(1.0, 1.0, 1.0 + shares[4] * 4.0));
normal = perturbGround(-vViewPosition, normal, mapN, groundUv);
`

// Replaces <emissivemap_fragment>: burning ground glows.
export const LAND_EMISSIVE = /* glsl */ `
float burning = smoothstep(0.04, 0.4, weather.y);
totalEmissiveRadiance += mix(EMBER, FLAME, vnoise(vCell * 2.0 + uTime * 3.0 * uMotion)) * burning * 2.5;
`

export const WATER_VERTEX_HEAD = /* glsl */ `
varying vec2 vCell;
`

export const WATER_VERTEX_BODY = /* glsl */ `
vCell = transformed.xz;
`

export const WATER_FRAGMENT_HEAD = /* glsl */ `
uniform sampler2D uGround;
uniform float uSize;
uniform vec3 uShallow;
varying vec2 vCell;
`

// Before <alphatest_fragment>: clear at the shore, deeper water darker and less clear.
export const WATER_ALPHA = /* glsl */ `
float depth = texture(uGround, vCell / uSize).x * 2.0;
float wet = smoothstep(0.05, 0.12, depth);
if (wet < 0.01) discard;
diffuseColor.rgb = mix(uShallow, diffuseColor.rgb, smoothstep(0.1, 1.2, depth));
diffuseColor.a *= wet * mix(0.45, 0.9, smoothstep(0.15, 1.5, depth));
`
