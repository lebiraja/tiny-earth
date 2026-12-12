// The painted ground, as one GLSL function used by the flat map and by the tilted land.
import { COMMON } from './common'

export const GROUND_PAINT = /* glsl */ `
${COMMON}

// A short brush stroke in each unit square, present where hash < density. Angle in radians.
float strokes(vec2 uv, float density, float angle) {
  vec2 i = floor(uv);
  float r = hash(i);
  if (r > density) return 0.0;
  vec2 f = fract(uv) - 0.5 + (vec2(hash(i + 7.1), hash(i + 3.3)) - 0.5) * 0.4;
  float a = angle + (r - 0.5) * 0.5;
  vec2 d = vec2(cos(a), sin(a));
  float along = dot(f, d);
  float across = dot(f, vec2(-d.y, d.x));
  return (1.0 - smoothstep(0.04, 0.09, abs(across))) * (1.0 - smoothstep(0.2, 0.3, abs(along)));
}

// Strokes that stay about 'grain' screen pixels apart at every zoom.
float steadyStrokes(vec2 cell, float px, float grain, float density, float angle) {
  float level = log2(grain / max(px, 1e-3));
  float near = exp2(floor(level));
  float f = fract(level);
  return mix(strokes(cell / near, density, angle), strokes(cell / (near * 2.0) + 19.7, density, angle), f);
}

// Ink where a value crosses a level, about 'width' pixels wide whatever the zoom.
float isoline(float value, float level, float slope, float width) {
  return 1.0 - smoothstep(width * 0.5, width * 0.5 + 0.9, abs(value - level) / max(slope, 1e-5));
}

// cell: position in cells (column, row). px: screen pixels per cell here.
vec3 paintGround(vec2 cell, float px) {
  vec2 wobble = vec2(vnoise(cell * 0.9), vnoise(cell * 0.9 + 31.7)) - 0.5;
  vec2 q = cell + wobble * 0.55;
  vec4 land = cubic(uLand, q);
  vec4 ground = cubic(uGround, q);
  vec4 weather = weatherAt(q, 0.0);
  vec4 plants = texture(uPlants, q / uSize);

  float h = land.x;
  float span = max(uRange.y - uRange.x, 1.0);
  float h01 = clamp((h - uRange.x) / span, 0.0, 1.0);
  float pigment = fbm(cell * 0.11) - 0.5;
  float soil = ground.y;
  float far = 1.0 - smoothstep(7.0, 12.0, px);

  // Bare ground: sand and loam low down, dry or green hillsides, stone and pale peaks.
  vec3 low = mix(SAND, LOAM, smoothstep(0.15, 0.75, soil));
  vec3 hill = mix(HILL_DRY, HILL_WET, smoothstep(0.2, 0.8, soil));
  vec3 colour = mix(low, hill, smoothstep(0.2, 0.5, h01 + pigment * 0.1));
  float steep = length(land.yz);
  colour = mix(colour, STONE, clamp(smoothstep(0.62, 0.86, h01 + pigment * 0.08) * 0.85 + smoothstep(0.6, 1.6, steep) * 0.3, 0.0, 1.0));
  colour = mix(colour, PEAK, smoothstep(0.88, 0.99, h01));
  colour *= 1.0 + pigment * 0.09;

  // Grass as a wash, then brush strokes, dry in autumn and winter, pale with frost.
  float grass = ground.w;
  vec3 grassColour = mix(GRASS_DRY, mix(GRASS_LUSH, GRASS_DEEP, smoothstep(0.55, 1.0, grass)),
                         smoothstep(0.15, 0.7, soil + grass * 0.3));
  grassColour = mix(grassColour, GRASS_DRY, uSeason.z * 0.45 + uSeason.w * 0.7);
  colour = mix(colour, grassColour, smoothstep(0.04, 0.6, grass) * 0.85);
  float tufts = steadyStrokes(cell, px, 7.0, smoothstep(0.1, 0.9, grass) * 0.75, 1.25);
  colour = mix(colour, grassColour * 0.62, tufts * 0.55);

  // Under trees and bushes the ground is darker. Far out, their crowns are painted here instead of drawn.
  float tree = plants.x;
  float bush = plants.y;
  colour = mix(colour, SCRUB * 0.8, smoothstep(0.1, 0.8, tree) * 0.3 + smoothstep(0.2, 0.9, bush) * 0.15);
  float clumps = smoothstep(0.38, 0.62, vnoise(cell * 1.3) * 0.7 + tree * 0.6);
  vec3 crown = mix(uLeafA, uPine, smoothstep(0.55, 0.8, h01)) * (0.8 + 0.4 * vnoise(cell * 2.7));
  crown = mix(crown, WOOD * 1.2, uBare * 0.6);
  colour = mix(colour, crown, far * smoothstep(0.08, 0.4, tree) * clumps * 0.9);
  colour = mix(colour, uBush, far * smoothstep(0.15, 0.6, bush) * 0.55);
  colour = mix(colour, LITTER, plants.w * 0.22);
  colour = mix(colour, FROST, uCold * 0.3);

  // Ash and burnt ground.
  float ash = smoothstep(0.04, 0.45, weather.x);
  colour = mix(colour, mix(ASH, CHAR, step(0.62, vnoise(cell * 3.1))), ash * 0.85);

  // Snow keeps a little of the ground showing through at its edge.
  float snow = smoothstep(0.12, 0.45, ground.z + (vnoise(cell * 0.8) - 0.5) * 0.3);

  // Relief: soft light from the north-west always, the real sun by day.
  vec3 normal = normalize(vec3(-land.y * 1.3, -land.z * 1.3, 1.0));
  vec3 fixedLight = normalize(vec3(-1.0, -1.0, 1.4));
  vec3 toSun = normalize(vec3(uSun.xy, max(uSun.z, 0.05)));
  float level = mix(fixedLight.z, toSun.z, uSun.w * 0.6);
  float lit = mix(max(dot(normal, fixedLight), 0.0), max(dot(normal, toSun), 0.0), uSun.w * 0.6);
  float relief = (lit - level) * 1.3 - max(land.w, 0.0) * 0.08;
  colour = mix(colour, mix(SNOW_SHADE, SNOW, smoothstep(-0.25, 0.15, relief)), snow);
  colour *= 1.0 + max(relief, 0.0) * 0.9;
  colour = mix(colour, colour * SHADE * 1.5, clamp(-relief * 1.6, 0.0, 0.75));

  // Contour lines, every fifth one stronger.
  float slope = length(vec2(dFdx(h), dFdy(h)));
  float lines = h / uRange.z;
  float near = floor(lines + 0.5);
  float contour = isoline(lines, near, slope / uRange.z, 0.7);
  float strong = 1.0 - step(0.5, abs(mod(near, 5.0)));
  contour *= (0.2 + strong * 0.18) * smoothstep(0.004, 0.03, slope * px / uRange.z);

  // Water: depth colour, an inked shore with engraved water lines beside it, slow ripples.
  float depth = ground.x * 2.0;
  float depthSlope = length(vec2(dFdx(depth), dFdy(depth)));
  float shoreReadable = smoothstep(0.008, 0.03, depthSlope * px);
  float wet = smoothstep(0.05, 0.11, depth);
  colour = mix(colour, colour * INK * 3.0, contour * (1.0 - wet * 0.6));
  vec3 water = mix(SHALLOW, WATER, smoothstep(0.1, 0.6, depth));
  water = mix(water, DEEP, smoothstep(0.7, 1.9, depth));
  water *= 1.0 + (fbm(cell * 0.2) - 0.5) * 0.08;
  float waterLines = isoline(depth, 0.22, depthSlope, 0.8) * 0.3 + isoline(depth, 0.45, depthSlope, 0.7) * 0.2
                   + isoline(depth, 0.85, depthSlope, 0.6) * 0.12;
  water = mix(water, DEEP * 0.75, waterLines * shoreReadable);
  vec2 drift = uWind * uTime * 0.25 * uMotion;
  float ripples = steadyStrokes(cell + drift + vec2(0.0, sin(uTime * 0.7 + cell.x * 0.3) * 0.2 * uMotion),
                                px, 11.0, 0.22 * smoothstep(0.25, 0.7, depth), 0.0);
  water = mix(water, mix(SHALLOW * 1.15, SUN, uSun.w * 0.5), ripples * 0.6);
  water = mix(water, ICE, snow * 0.9);
  colour = mix(colour, water, wet);
  colour = mix(colour, INK, isoline(depth, 0.08, depthSlope, 1.3) * 0.75 * shoreReadable);

  // Shadows of clouds drift with the wind.
  float cloud = weather.z;
  float shape = fbm((cell + uDrift) / 14.0);
  float shadow = smoothstep(0.45, 0.75, shape + cloud * 0.6 - 0.3) * smoothstep(0.05, 0.4, cloud);
  colour = mix(colour, colour * SHADE * 1.45, shadow * 0.32 * uSun.w);

  // Paper grain.
  colour *= 1.0 + (steady(cell, px, 2.5) - 0.5) * 0.07;

  vec3 mul;
  vec3 add;
  lightAt(cell, mul, add);
  colour = colour * mul + add;

  // Fire glows above the night.
  float fire = smoothstep(0.04, 0.35, weather.y);
  float flicker = vnoise(cell * 2.2 + uTime * 3.0 * uMotion);
  colour = mix(colour, mix(EMBER, FLAME, flicker * weather.y), fire * (0.65 + 0.35 * flicker));
  return colour;
}
`
